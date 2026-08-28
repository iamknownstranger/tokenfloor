"""A bounded tool loop, deliberately small.

Every capability given to an agent is another axis the sweep could vary and
another reason a result is hard to attribute, so this has six tools and no
memory beyond its own transcript. The interesting question is not what an
elaborate agent can do; it is how few tokens a plain one needs.

Three things here exist purely so the numbers stay honest:

* **Every model call's usage is added the moment it returns**, before the reply
  is parsed and before anything can go wrong with it. A crash after a call must
  not lose the tokens that call cost.
* **A reply that parses to no action still costs a step.** A model that emits
  prose forever would otherwise loop until the wall clock stopped it while
  appearing to make progress.
* **``finish`` without an edit is recorded as ``no_edits``**, not as
  ``finished``. Declaring victory is not free and should not read like success.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any

from .models.base import Message, ModelClient, ModelError
from .prompts import opening_message, system_prompt
from .results import AgentOutcome, Usage
from .sandbox.base import Sandbox, SandboxError
from .spec import Task

#: Tolerant on purpose: a 1.5B model writes ``<action name=read_file>`` about
#: as often as it writes the quoted form, and refusing that would measure its
#: formatting rather than its reasoning.
ACTION = re.compile(
    r"<action\s+name\s*=\s*['\"]?(?P<name>[a-z_]+)['\"]?\s*>(?P<body>.*?)</action\s*>",
    re.IGNORECASE | re.DOTALL,
)
FIELD = re.compile(r"<(?P<key>[a-z_]+)\s*>(?P<value>.*?)</(?P=key)\s*>", re.DOTALL)
#: Greedy, so a file whose contents happen to contain ``</content>`` still
#: round-trips: the last closing tag is the real one.
GREEDY_FIELD = "<{key}\\s*>(?P<value>.*)</{key}\\s*>"

EDIT_ACTIONS = frozenset({"write_file", "replace"})
KNOWN_ACTIONS = frozenset(
    {"list_files", "read_file", "search", "replace", "write_file", "run_tests", "finish"}
)

NO_ACTION = (
    "No action found. Reply with exactly one action block, for example:\n"
    '<action name="read_file"><path>path/to/file.py</path></action>'
)

#: Small models loop. Left alone, one will spend an entire step budget calling
#: `list_files` and reading the same answer each time -- which measures the
#: model's willingness to repeat itself rather than its ability to fix a bug.
#: Repeating an action is not re-executed; the step is spent saying so.
REPEATED = (
    "That is the same action, with the same arguments, as your last one -- the "
    "result would be identical. Do something different: read a file you have not "
    "read, or edit the source."
)


@dataclass(frozen=True)
class AgentConfig:
    """One cell of the grid, as the agent sees it."""

    max_steps: int = 15
    prompt_variant: str = "terse"
    #: Passed to the server as its context window and used to bound the
    #: transcript, so the two can never disagree.
    context_budget: int = 8000
    temperature: float = 0.0
    max_tokens: int = 1024
    #: Tool output is truncated to this many characters. A 4,000-line test
    #: failure would otherwise consume the whole context in one step.
    observation_chars: int = 2000
    test_timeout: float = 300.0
    wall_timeout: float = 1800.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_steps": self.max_steps,
            "prompt_variant": self.prompt_variant,
            "context_budget": self.context_budget,
            "temperature": self.temperature,
        }


@dataclass(frozen=True)
class Action:
    name: str
    args: dict[str, str] = field(default_factory=dict)


def parse_action(text: str) -> Action | None:
    """The first action block in a reply, or ``None``."""
    match = ACTION.search(text)
    if match is None:
        return None
    name = match.group("name").lower()
    body = match.group("body")

    args = {key.lower(): value for key, value in FIELD.findall(body)}
    # `content`, `old` and `new` carry code, which may itself contain markup;
    # re-read those greedily so an inner tag does not truncate them.
    for key in ("content", "old", "new"):
        if key in args:
            greedy = re.search(GREEDY_FIELD.format(key=key), body, re.DOTALL)
            if greedy:
                args[key] = greedy.group("value")
    return Action(name=name, args={key: _unpad(value) for key, value in args.items()})


def _unpad(value: str) -> str:
    """Drop the newline a model puts after an opening tag, keep the indentation."""
    if value.startswith("\n"):
        value = value[1:]
    return value.rstrip("\n") if value.endswith("\n") else value


class ToolAgent:
    """A :class:`~tokenfloor.solvers.Solver` driven by a language model."""

    def __init__(
        self,
        client: ModelClient,
        config: AgentConfig | None = None,
        *,
        name: str = "agent",
    ) -> None:
        self.client = client
        self.config = config or AgentConfig()
        self.name = name
        self.transcript: list[Message] = []

    # -- the loop --------------------------------------------------------

    def solve(self, sandbox: Sandbox, task: Task) -> AgentOutcome:
        started = time.monotonic()
        config = self.config
        usage = Usage()
        tool_calls: dict[str, int] = {}
        edits = 0
        steps = 0
        stop_reason = "step_budget"
        note: str | None = None
        last_action: tuple[str, tuple[tuple[str, str], ...]] | None = None

        self.transcript = [
            Message("system", system_prompt(config.prompt_variant)),
            Message("user", opening_message(task.problem_statement, _listing(sandbox))),
        ]

        while steps < config.max_steps:
            if time.monotonic() - started > config.wall_timeout:
                stop_reason = "timeout"
                break

            try:
                reply = self.client.chat(
                    self._context(),
                    temperature=config.temperature,
                    num_ctx=config.context_budget,
                    max_tokens=config.max_tokens,
                    timeout=min(config.wall_timeout, 600.0),
                )
            except ModelError as exc:
                stop_reason = "error"
                note = str(exc)
                break

            # Before anything else can fail: a call that happened was paid for.
            usage = usage + reply.usage
            steps += 1
            self.transcript.append(Message("assistant", reply.content))

            action = parse_action(reply.content)
            if action is None:
                self.transcript.append(Message("user", NO_ACTION))
                tool_calls["<unparsed>"] = tool_calls.get("<unparsed>", 0) + 1
                continue

            tool_calls[action.name] = tool_calls.get(action.name, 0) + 1
            if action.name == "finish":
                stop_reason = "finished"
                note = action.args.get("note", "")
                break

            signature = (action.name, tuple(sorted(action.args.items())))
            if signature == last_action:
                observation, changed = REPEATED, False
            else:
                observation, changed = self._perform(action, sandbox, task)
            last_action = signature
            edits += int(changed)
            self.transcript.append(Message("user", _clip(observation, config.observation_chars)))

        if stop_reason == "finished" and edits == 0:
            # Distinguishable in the report from a model that ran out of steps
            # while genuinely working, and from one that never called an edit.
            stop_reason = "no_edits"

        return AgentOutcome(
            steps=steps,
            stop_reason=stop_reason,  # type: ignore[arg-type]
            usage=usage,
            duration_s=round(time.monotonic() - started, 3),
            tool_calls=tool_calls,
            note=note,
        )

    # -- context ---------------------------------------------------------

    def _context(self) -> list[Message]:
        """The transcript, trimmed to the configured budget.

        The system prompt and the problem statement are never dropped -- an
        agent that forgets the task is not a cheaper agent, it is a broken one.
        Everything else is dropped oldest-first, which loses early exploration
        and keeps the most recent tool output.
        """
        budget = self.config.context_budget * 4  # characters, roughly
        head, tail = self.transcript[:2], self.transcript[2:]
        kept: list[Message] = []
        spent = sum(len(message.content) for message in head)

        for message in reversed(tail):
            cost = len(message.content)
            if spent + cost > budget and kept:
                break
            kept.append(message)
            spent += cost
        return [*head, *reversed(kept)]

    # -- tools -----------------------------------------------------------

    def _perform(self, action: Action, sandbox: Sandbox, task: Task) -> tuple[str, bool]:
        """Run one action. Returns the observation and whether it edited."""
        args = action.args
        try:
            if action.name == "list_files":
                return _listing(sandbox, args.get("dir", "")), False

            if action.name == "read_file":
                path = args.get("path", "")
                data = sandbox.read_file(path).decode("utf-8", "replace")
                return f"{path}:\n{data}", False

            if action.name == "search":
                return self._search(sandbox, args.get("query", "")), False

            if action.name not in KNOWN_ACTIONS:
                return (
                    f"Unknown action {action.name!r}. Known actions: "
                    f"{', '.join(sorted(KNOWN_ACTIONS))}.",
                    False,
                )

            if action.name == "write_file":
                path = args.get("path", "")
                if "content" not in args:
                    return "write_file needs a <content> block.", False
                data = (args["content"] + "\n").encode()
                before = sandbox.read_file(path) if sandbox.exists(path) else None
                sandbox.write_file(path, data)
                if before == data:
                    # "Wrote path." would read as progress. A model that echoes
                    # a file back unchanged has spent a step and a lot of output
                    # tokens on nothing and needs to be told.
                    return (
                        f"{path} is unchanged -- you wrote back exactly what was already there.",
                        False,
                    )
                return f"Wrote {path}.", True

            if action.name == "replace":
                return self._replace(sandbox, args)

            if action.name == "run_tests":
                return self._run_tests(sandbox, task, args.get("path", "")), False

        except SandboxError as exc:
            return f"That failed: {exc}", False

        return f"Unknown action {action.name!r}.", False

    def _replace(self, sandbox: Sandbox, args: dict[str, str]) -> tuple[str, bool]:
        path = args.get("path", "")
        old = args.get("old", "")
        new = args.get("new", "")
        if not old:
            return "replace needs a non-empty <old> block.", False

        current = sandbox.read_file(path).decode("utf-8", "replace")
        if old not in current:
            return (
                f"<old> was not found verbatim in {path}. Read the file and copy the "
                "text exactly, including indentation.",
                False,
            )
        occurrences = current.count(old)
        if occurrences > 1:
            return (
                f"<old> appears {occurrences} times in {path}; include enough "
                "surrounding lines to make it unique.",
                False,
            )
        sandbox.write_file(path, current.replace(old, new, 1).encode())
        return f"Replaced one occurrence in {path}.", True

    def _search(self, sandbox: Sandbox, query: str) -> str:
        if not query:
            return "search needs a <query>."
        result = sandbox.exec(["grep", "-rn", "--include=*.py", "-F", query, "."], timeout=60)
        if result.timed_out:
            return "The search timed out."
        if result.exit_code == 1:
            return f"No match for {query!r}."
        if not result.ok:
            return f"Search failed: {result.tail(5)}"
        return result.stdout

    def _run_tests(self, sandbox: Sandbox, task: Task, path: str) -> str:
        """Run the visible tests. The graded ones are not in the tree."""
        argv = [*task.test.command, *([path] if path else [])]
        result = sandbox.exec(argv, timeout=self.config.test_timeout)
        if result.timed_out:
            return "The tests timed out."
        return result.tail(40) or "The tests produced no output."


def _listing(sandbox: Sandbox, subdir: str = "", limit: int = 200) -> str:
    try:
        names = sandbox.list_files(subdir)
    except SandboxError as exc:
        return f"That failed: {exc}"
    if not names:
        return "(no files)"
    shown = names[:limit]
    suffix = "" if len(names) <= limit else f"\n... and {len(names) - limit} more"
    return "\n".join(shown) + suffix


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n... [{len(text) - limit} characters omitted] ...\n{text[-half:]}"
