"""The system prompts, as a grid axis.

Prompt wording is one of the few agent parameters that costs nothing to change
and can move token spend by a large factor, which makes it exactly the sort of
thing this sweep should measure rather than assume. Both variants describe the
same tools in the same format; they differ only in how much deliberation they
ask for, so a difference in the results is attributable.

The action format is XML-ish rather than JSON on purpose. Small local models
emit malformed JSON often enough that a JSON protocol would measure their
syntax rather than their reasoning, and a run lost to a stray comma is a run
that tells us nothing.
"""

from __future__ import annotations

TOOLS = """\
Available actions, one per reply:

<action name="list_files"><dir>subdirectory or empty for all</dir></action>
<action name="read_file"><path>path/to/file.py</path></action>
<action name="search"><query>text to find</query></action>
<action name="replace">
<path>path/to/file.py</path>
<old>the exact text to replace, including indentation</old>
<new>the replacement text</new>
</action>
<action name="write_file">
<path>path/to/file.py</path>
<content>
the complete new contents of the file
</content>
</action>
<action name="run_tests"><path>optional test path</path></action>
<action name="finish"><note>what you changed</note></action>

Rules:
- Emit exactly one action per reply, and nothing after it.
- Prefer `replace` over `write_file`: it is far shorter and less error-prone.
- `finish` when the bug is fixed. Do not finish before you have edited a file.\
"""

TERSE = """\
You are fixing a bug in a small Python repository. Work in steps: each reply \
performs one action and you are shown the result.

{tools}"""

PLANNED = """\
You are fixing a bug in a small Python repository. Work in steps: each reply \
performs one action and you are shown the result.

Begin each reply with one line of at most fifteen words starting with `PLAN:`, \
then the action block immediately after it. Nothing else -- no explanation, no \
code outside the action. Read before you edit: a change made without seeing the \
surrounding code usually costs more steps than it saves.

A whole reply looks like this:

PLAN: read the parser to find where the leading dash is handled
<action name="read_file"><path>pkg/parser.py</path></action>

{tools}"""

VARIANTS = {"terse": TERSE, "planned": PLANNED}


def system_prompt(variant: str) -> str:
    try:
        template = VARIANTS[variant]
    except KeyError:
        raise ValueError(
            f"unknown prompt variant {variant!r}; known: {', '.join(sorted(VARIANTS))}"
        ) from None
    return template.format(tools=TOOLS)


def opening_message(problem_statement: str, listing: str) -> str:
    return (
        f"Problem:\n{problem_statement.strip()}\n\n"
        f"Files in the repository:\n{listing}\n\n"
        "The tests that grade this fix are not in the repository. Fix the source, "
        "then finish."
    )
