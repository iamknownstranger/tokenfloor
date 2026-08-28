"""The agent loop, against a scripted model.

A real model here would make these tests slow, flaky and dependent on a server
that is not present on most machines -- and would test the model rather than
the loop. What needs proving is that the loop counts every token it spends,
stops when it said it would, and cannot be talked out of either by a badly
formatted reply.
"""

from __future__ import annotations

import pytest

from tokenfloor.agent import AgentConfig, ToolAgent, parse_action
from tokenfloor.models import Message, ModelError, ScriptedClient
from tokenfloor.models.base import ModelClient, Reply
from tokenfloor.phases import prepare, withhold_graded_tests
from tokenfloor.results import Usage
from tokenfloor.runner import run_cell
from tokenfloor.sandbox import open_sandbox
from tokenfloor.spec import load_all

READ = '<action name="read_file"><path>flagparse/__init__.py</path></action>'
FINISH = '<action name="finish"><note>fixed it</note></action>'

FIX = """\
<action name="replace">
<path>flagparse/__init__.py</path>
<old>    return token.startswith("-")</old>
<new>    if not token.startswith("-"):
        return False
    return not token[1:2].isdigit()</new>
</action>"""


@pytest.fixture()
def task(tasks_dir):
    return next(t for t in load_all(tasks_dir) if t.id == "synth-argparse-001")


@pytest.fixture()
def box(task):
    """An open sandbox with the task already materialised in it."""
    with open_sandbox("local") as sandbox:
        prepare(task, sandbox)
        yield sandbox


# -- parsing -------------------------------------------------------------


def test_an_action_is_found_after_prose():
    action = parse_action(f"PLAN: read the parser first.\n{READ}")
    assert action is not None
    assert action.name == "read_file"
    assert action.args == {"path": "flagparse/__init__.py"}


def test_unquoted_and_uppercase_names_are_accepted():
    """A small model is inconsistent about quoting; that is not what we measure."""
    assert parse_action("<ACTION NAME=finish><note>done</note></ACTION>").name == "finish"


def test_prose_alone_parses_to_nothing():
    assert parse_action("I think the bug is in the parser.") is None


def test_code_containing_markup_survives_a_write():
    action = parse_action(
        '<action name="write_file"><path>x.py</path><content>\n'
        'TEMPLATE = "</content> looks like a tag"\n'
        "</content></action>"
    )
    assert action is not None
    assert action.args["content"] == 'TEMPLATE = "</content> looks like a tag"'


def test_indentation_inside_a_block_is_preserved():
    action = parse_action(
        '<action name="replace"><path>x.py</path>'
        "<old>\n    return 1</old><new>\n    return 2</new></action>"
    )
    assert action is not None
    assert action.args["old"] == "    return 1"


# -- accounting ----------------------------------------------------------


def test_every_call_is_counted_even_when_the_reply_is_useless(task, box):
    client = ScriptedClient(["no action here", "still none", FINISH])
    outcome = ToolAgent(client, AgentConfig(max_steps=5)).solve(box, task)

    assert outcome.steps == 3
    assert outcome.usage.calls == 3
    assert outcome.usage.total_tokens > 0
    assert outcome.tool_calls["<unparsed>"] == 2


def test_the_step_budget_is_a_budget(task, box):
    client = ScriptedClient([READ] * 10)
    outcome = ToolAgent(client, AgentConfig(max_steps=3)).solve(box, task)

    assert outcome.steps == 3
    assert outcome.stop_reason == "step_budget"
    assert len(client.calls) == 3


def test_finishing_without_editing_is_not_recorded_as_finished(task, box):
    """Declaring victory is not free and should not read like success."""
    outcome = ToolAgent(ScriptedClient([READ, FINISH])).solve(box, task)
    assert outcome.stop_reason == "no_edits"


def test_a_model_that_fails_stops_the_loop_and_keeps_what_was_spent(task, box):

    class Flaky(ModelClient):
        kind = "flaky"
        model = "flaky"

        def __init__(self):
            self.n = 0

        def chat(self, messages, **kwargs):
            self.n += 1
            if self.n > 1:
                raise ModelError("the server went away")
            return Reply(content=READ, usage=Usage(prompt_tokens=7, completion_tokens=3, calls=1))

    outcome = ToolAgent(Flaky()).solve(box, task)
    assert outcome.stop_reason == "error"
    assert "went away" in (outcome.note or "")
    assert outcome.usage.total_tokens == 10, "tokens already spent must survive the failure"


def test_the_transcript_is_trimmed_but_never_loses_the_task(task, box):
    agent = ToolAgent(ScriptedClient([READ] * 6), AgentConfig(max_steps=6, context_budget=200))
    agent.solve(box, task)

    for sent in agent.client.calls:
        assert sent[0].role == "system"
        assert "Problem:" in sent[1].content


# -- the tools -----------------------------------------------------------


def test_a_replace_that_does_not_match_is_told_so_rather_than_silently_dropped(task, box):
    bad = (
        '<action name="replace"><path>flagparse/__init__.py</path>'
        "<old>this text is not in the file</old><new>x</new></action>"
    )
    agent = ToolAgent(ScriptedClient([bad, FINISH]))
    agent.solve(box, task)

    observation = agent.transcript[3].content
    assert "not found in" in observation


def test_replace_forgives_indentation_on_a_multi_line_block(task, box):
    """A single line already matched as a substring; a block did not.

    A model that reproduces two lines correctly and indents them at column zero
    used to get nothing, because the newline between them carried the original
    indentation and broke the exact match. Real fixes are blocks, so that was
    most of them.
    """
    box.write_file("m.py", b"def f():\n    a = 1\n    b = 2\n    return a + b\n")
    sloppy = (
        '<action name="replace"><path>m.py</path>'
        "<old>\na = 1\nb = 2</old><new>\na = 10\nb = 20</new></action>"
    )
    agent = ToolAgent(ScriptedClient([sloppy, FINISH]))
    outcome = agent.solve(box, task)

    assert "ignoring indentation" in agent.transcript[3].content
    assert outcome.stop_reason == "finished", "that was a real edit"
    assert box.read_file("m.py").decode() == "def f():\n    a = 10\n    b = 20\n    return a + b\n"


def test_a_block_that_matches_two_places_is_refused_rather_than_guessed(task, box):
    """An edit applied to the wrong block is worse than one that did not happen.

    It still grades.
    """
    box.write_file(
        "dup.py",
        b"def a():\n    x = 1\n    y = 2\n\ndef b():\n        x = 1\n        y = 2\n",
    )
    ambiguous = (
        '<action name="replace"><path>dup.py</path>'
        "<old>\nx = 1\ny = 2</old><new>\nx = 9\ny = 9</new></action>"
    )
    before = box.read_file("dup.py")
    agent = ToolAgent(ScriptedClient([ambiguous, FINISH]))
    agent.solve(box, task)

    assert "more than one place" in agent.transcript[3].content
    assert box.read_file("dup.py") == before, "an ambiguous edit must change nothing"


def test_an_exact_single_line_still_matches_directly(task, box):
    """The common case never reaches the tolerant path."""
    agent = ToolAgent(
        ScriptedClient(
            [
                '<action name="replace"><path>flagparse/__init__.py</path>'
                '<old>return token.startswith("-")</old>'
                '<new>return token.startswith("-") and not token[1:2].isdigit()</new>'
                "</action>",
                FINISH,
            ]
        )
    )
    agent.solve(box, task)

    assert "Replaced one occurrence" in agent.transcript[3].content
    source = box.read_file("flagparse/__init__.py").decode()
    assert '    return token.startswith("-") and not token[1:2].isdigit()' in source


def test_a_reply_that_stopped_on_the_closing_tag_still_parses(task, box):
    """A stop sequence is not included in the reply, so the action loses its tag.

    Closing it back up is what makes the stop sequence usable: without it every
    reply the server halted for us would parse to nothing.
    """
    from tokenfloor.models.base import ModelClient, Reply
    from tokenfloor.results import Usage

    class Stopping(ModelClient):
        kind = "stopping"
        model = "stopping"

        def __init__(self):
            self.stops = None

        def chat(self, messages, **kwargs):
            self.stops = kwargs.get("stop")
            return Reply(
                content='<action name="finish"><note>done</note>',
                usage=Usage(prompt_tokens=5, completion_tokens=5, calls=1),
                done_reason="stop",
            )

    client = Stopping()
    outcome = ToolAgent(client, AgentConfig(max_steps=2)).solve(box, task)

    assert client.stops == ["</action>"], "the loop should ask the server to stop there"
    assert outcome.tool_calls == {"finish": 1}


def test_a_truncated_reply_is_never_closed_up_and_acted_on(task, box):
    """Half a write_file is not a write_file.

    Repairing the tag on a reply that ran out of tokens would parse a
    half-written file as though it were complete, and then write it.
    """
    from tokenfloor.models.base import ModelClient, Reply
    from tokenfloor.results import Usage

    class CutOff(ModelClient):
        kind = "cutoff"
        model = "cutoff"

        def chat(self, messages, **kwargs):
            return Reply(
                content=(
                    '<action name="write_file"><path>flagparse/__init__.py</path>'
                    "<content>\ndef parse(argv):\n    ret"
                ),
                usage=Usage(prompt_tokens=5, completion_tokens=1024, calls=1),
                done_reason="length",
            )

    before = box.read_file("flagparse/__init__.py")
    outcome = ToolAgent(CutOff(), AgentConfig(max_steps=2)).solve(box, task)

    assert outcome.tool_calls == {"<truncated>": 2, "<unparsed>": 2}
    assert box.read_file("flagparse/__init__.py") == before


def test_a_reply_cut_off_at_the_token_limit_says_so(task, box):
    """Otherwise a truncated action is indistinguishable from a rambling model."""
    from tokenfloor.models.base import ModelClient, Reply
    from tokenfloor.results import Usage

    class Truncating(ModelClient):
        kind = "truncating"
        model = "truncating"

        def chat(self, messages, **kwargs):
            return Reply(
                content='<action name="write_file"><path>x.py</path><content>',
                usage=Usage(prompt_tokens=5, completion_tokens=1024, calls=1),
                done_reason="length",
            )

    agent = ToolAgent(Truncating(), AgentConfig(max_steps=2))
    outcome = agent.solve(box, task)

    assert outcome.tool_calls["<truncated>"] == 2
    assert outcome.tool_calls["<unparsed>"] == 2
    assert "cut off at the output token limit" in agent.transcript[3].content


def test_an_ambiguous_replace_is_refused(task, box):
    box.write_file("dup.py", b"x = 1\nx = 1\n")
    ambiguous = (
        '<action name="replace"><path>dup.py</path><old>x = 1</old><new>x = 2</new></action>'
    )
    agent = ToolAgent(ScriptedClient([ambiguous, FINISH]))
    agent.solve(box, task)
    assert "appears 2 times" in agent.transcript[3].content


def test_reading_a_missing_file_is_an_observation_not_a_crash(task, box):
    missing = '<action name="read_file"><path>nope.py</path></action>'
    agent = ToolAgent(ScriptedClient([missing, FINISH]))
    outcome = agent.solve(box, task)
    assert outcome.stop_reason == "no_edits"
    assert "That failed" in agent.transcript[3].content


def test_an_unknown_action_is_named_back(task, box):
    agent = ToolAgent(ScriptedClient(['<action name="sudo"><x>y</x></action>', FINISH]))
    agent.solve(box, task)
    assert "Unknown action" in agent.transcript[3].content


def test_the_agent_can_run_the_ungraded_tests(task, box):
    withhold_graded_tests(task, box)
    agent = ToolAgent(ScriptedClient(['<action name="run_tests"></action>', FINISH]))
    agent.solve(box, task)
    assert "passed" in agent.transcript[3].content


def test_repeating_an_action_is_refused_rather_than_re_run(task, box):
    """The failure a real 1.5B model produced: five steps, five identical listings.

    Re-running it would return the same observation, so the model sees no reason
    to stop -- and the cell ends up measuring willingness to repeat rather than
    ability to fix a bug.
    """
    listing = '<action name="list_files"><dir></dir></action>'
    agent = ToolAgent(ScriptedClient([listing, listing, FINISH]), AgentConfig(max_steps=5))
    agent.solve(box, task)

    first, second = agent.transcript[3].content, agent.transcript[5].content
    assert "flagparse" in first
    assert "same action" in second


def test_a_different_argument_is_not_a_repeat(task, box):
    agent = ToolAgent(
        ScriptedClient(
            [
                '<action name="list_files"><dir></dir></action>',
                '<action name="list_files"><dir>tests</dir></action>',
                FINISH,
            ]
        )
    )
    agent.solve(box, task)
    assert "same action" not in agent.transcript[5].content


def test_writing_a_file_back_unchanged_is_not_reported_as_progress(task, box):
    """It costs a step and a lot of output tokens and achieves nothing."""
    current = box.read_file("flagparse/__init__.py").decode()
    echo = (
        '<action name="write_file"><path>flagparse/__init__.py</path>'
        f"<content>\n{current}</content></action>"
    )
    agent = ToolAgent(ScriptedClient([echo, FINISH]))
    outcome = agent.solve(box, task)

    assert "unchanged" in agent.transcript[3].content
    assert outcome.stop_reason == "no_edits", "an echo is not an edit"


# -- end to end ----------------------------------------------------------


def test_a_scripted_agent_can_actually_resolve_a_task(task):
    """The whole pipeline with an agent in it, minus the inference."""
    agent = ToolAgent(ScriptedClient([READ, FIX, FINISH]), name="scripted")
    result = run_cell(
        task, agent, config_name="scripted-fix", config={"model": "scripted", "max_steps": 15}
    )

    assert result.status == "graded"
    assert result.resolved, result.grade and result.grade.tail
    assert result.agent.stop_reason == "finished"
    assert result.agent.steps == 3
    assert result.total_tokens > 0, "a resolved run with no recorded tokens is not measurable"
    assert result.agent.tool_calls == {"read_file": 1, "replace": 1, "finish": 1}


def test_the_scripted_backend_is_labelled_as_synthetic():
    """So a row produced without inference can never be read as a measurement."""
    client = ScriptedClient([FINISH])
    assert client.describe() == {"kind": "scripted", "model": "scripted"}
    with pytest.raises(ModelError, match="the agent asked for"):
        client.chat([Message("user", "a")])
        client.chat([Message("user", "b")])
