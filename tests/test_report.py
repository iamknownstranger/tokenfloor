"""The analysis, on hand-built results.

The frontier is the output the whole project exists to produce, so it is tested
against results constructed to have a known answer rather than against whatever
a sweep happened to produce. The recurring theme is that cheap is not the same
as good: almost every test here is about refusing to call a configuration
efficient when it simply did not solve anything.
"""

from __future__ import annotations

from tokenfloor.report import (
    axis_effects,
    build,
    cheapest_resolving,
    markdown,
    pareto_frontier,
    summarise,
)
from tokenfloor.results import AgentOutcome, CellResult, Grade, Usage

#: A contained backend by default -- most tests are not about the sandbox
#: axis at all, and should keep testing exactly what they tested before it
#: existed.
CONTAINED = {"kind": "docker", "isolation": "container: seccomp+netns", "network_isolated": True}
#: A backend that runs the agent with the network open -- `local` is the real
#: one, not a hypothetical, which is the point: every result this project has
#: produced on a machine without a daemon came from here.
UNCONTAINED = {"kind": "local", "isolation": "none", "network_isolated": False}


def cell(
    task: str,
    config: str,
    *,
    resolved: bool,
    tokens: int,
    tier: int = 1,
    steps: int = 3,
    calls: int = 3,
    status: str = "graded",
    values: dict | None = None,
    sandbox: dict | None = None,
) -> CellResult:
    return CellResult(
        task_id=task,
        tier=tier,
        config_name=config,
        config=values or {},
        status=status,  # type: ignore[arg-type]
        sandbox=sandbox if sandbox is not None else CONTAINED,
        agent=AgentOutcome(
            steps=steps,
            stop_reason="finished",
            usage=Usage(prompt_tokens=tokens, completion_tokens=0, calls=calls),
        ),
        grade=Grade(
            resolved=resolved,
            fail_to_pass={"t::a": "PASSED" if resolved else "FAILED"},
            pass_to_pass={"t::b": "PASSED"},
        )
        if status == "graded"
        else None,
    )


# -- summarising ---------------------------------------------------------


def test_cells_aggregate_into_one_row_per_configuration():
    rows = summarise(
        [
            cell("t1", "cheap", resolved=True, tokens=100),
            cell("t2", "cheap", resolved=False, tokens=200),
        ]
    )
    assert len(rows) == 1
    row = rows[0]
    assert row.tasks == 2
    assert row.resolved == 1
    assert row.resolve_rate == 0.5
    assert row.total_tokens == 300
    assert row.mean_tokens == 150.0


def test_tiers_are_never_pooled():
    """A zero at tier 3 is expected; a zero at tier 1 is a finding."""
    rows = summarise(
        [
            cell("t1", "c", resolved=True, tokens=100, tier=1),
            cell("p1", "c", resolved=False, tokens=100, tier=3),
        ]
    )
    assert {row.tier for row in rows} == {1, 3}


def test_cells_that_never_produced_a_verdict_are_counted_apart():
    """Blaming a configuration for the harness's mistake would distort the rate."""
    rows = summarise(
        [
            cell("t1", "c", resolved=True, tokens=100),
            cell("t2", "c", resolved=False, tokens=0, status="bad_task"),
        ]
    )
    assert rows[0].tasks == 1
    assert rows[0].resolve_rate == 1.0
    assert rows[0].failures == 1


def test_a_cell_that_never_reached_the_model_is_not_counted_as_a_failed_attempt():
    """It measured the inference server, not the configuration."""
    dead = cell("t2", "c", resolved=False, tokens=0, calls=0, status="agent_error")
    dead.agent.stop_reason = "error"
    rows = summarise([cell("t1", "c", resolved=True, tokens=100), dead])

    assert rows[0].tasks == 1
    assert rows[0].resolve_rate == 1.0
    assert rows[0].failures == 1


def test_a_sweep_where_nothing_ran_says_so_rather_than_reporting_zeros():
    dead = cell("t1", "c", resolved=False, tokens=0, calls=0, status="agent_error")
    dead.agent.stop_reason = "error"
    dead.agent.note = "ollama did not answer"

    text = markdown([dead])
    assert "never reached the model" in text
    assert "ollama did not answer" in text


def test_backends_are_never_pooled_either():
    """A resolve inside a container and a resolve on a bare host answer
    different questions in exactly the way a tier-1 zero and a tier-3 zero do.
    Blending their token counts into one row would produce a number that
    describes neither backend and misattributes the difference to noise."""
    rows = summarise(
        [
            cell("t1", "c", resolved=True, tokens=100, sandbox=CONTAINED),
            cell("t1", "c", resolved=True, tokens=900, sandbox=UNCONTAINED),
        ]
    )
    assert len(rows) == 2
    assert {row.total_tokens for row in rows} == {100, 900}


def test_the_cost_of_a_success_is_none_when_there_were_none():
    """Not zero and not infinity; both would sort as if they meant something."""
    rows = summarise([cell("t1", "c", resolved=False, tokens=5000)])
    assert rows[0].tokens_per_resolved is None


# -- the frontier --------------------------------------------------------


def test_a_configuration_that_costs_more_and_resolves_less_is_dominated():
    rows = summarise(
        [
            cell("t1", "good", resolved=True, tokens=100),
            cell("t1", "bad", resolved=False, tokens=900),
        ]
    )
    frontier = {row.config_name for row in pareto_frontier(rows)}
    assert frontier == {"good"}


def test_resolving_nothing_for_nothing_still_reaches_the_frontier():
    """It is genuinely non-dominated. The report says so *and* prints its zero."""
    rows = summarise(
        [
            cell("t1", "free", resolved=False, tokens=1),
            cell("t1", "works", resolved=True, tokens=5000),
        ]
    )
    frontier = {row.config_name for row in pareto_frontier(rows)}
    assert frontier == {"free", "works"}


def test_ties_are_all_kept():
    rows = summarise(
        [
            cell("t1", "a", resolved=True, tokens=100),
            cell("t1", "b", resolved=True, tokens=100),
        ]
    )
    assert len(pareto_frontier(rows)) == 2


def test_the_frontier_is_ordered_by_cost():
    rows = summarise(
        [
            cell("t1", "dear", resolved=True, tokens=900),
            cell("t1", "cheap", resolved=False, tokens=10),
        ]
    )
    assert [row.config_name for row in pareto_frontier(rows)] == ["cheap", "dear"]


# -- the answer ----------------------------------------------------------


def test_the_answer_is_the_cheapest_configuration_that_resolved_everything():
    rows = summarise(
        [
            cell("t1", "cheap", resolved=True, tokens=100),
            cell("t2", "cheap", resolved=False, tokens=100),
            cell("t1", "solid", resolved=True, tokens=400),
            cell("t2", "solid", resolved=True, tokens=400),
            cell("t1", "lavish", resolved=True, tokens=9000),
            cell("t2", "lavish", resolved=True, tokens=9000),
        ]
    )
    answer = cheapest_resolving(rows)
    assert answer is not None
    assert answer.config_name == "solid"


def test_nothing_qualifying_is_reported_rather_than_relaxed():
    rows = summarise([cell("t1", "c", resolved=False, tokens=50)])
    assert cheapest_resolving(rows) is None


def test_a_solver_that_never_called_a_model_cannot_be_the_answer():
    """The golden patch resolves everything for free by construction."""
    rows = summarise(
        [
            cell("t1", "golden", resolved=True, tokens=0, calls=0),
            cell("t1", "agent", resolved=True, tokens=4000),
        ]
    )
    assert cheapest_resolving(rows).config_name == "agent"
    assert [row.config_name for row in rows if row.model_free] == ["golden"]


def test_an_uncontained_resolve_cannot_be_the_answer():
    """This repository is public, so its fixtures and their golden patches are
    on the internet: a resolve obtained with egress open cannot be told apart
    from one obtained by fetching the answer, no matter how good the row looks
    otherwise. The contained twin, identical in every other respect, must still
    be allowed to answer."""
    rows = summarise(
        [
            cell("t1", "open", resolved=True, tokens=100, sandbox=UNCONTAINED),
            cell("t1", "sealed", resolved=True, tokens=100, sandbox=CONTAINED),
        ]
    )
    answer = cheapest_resolving(rows)
    assert answer is not None
    assert answer.config_name == "sealed"


# -- axis effects --------------------------------------------------------


def test_each_axis_value_gets_its_own_mean():
    rows = summarise(
        [
            cell("t1", "s5", resolved=False, tokens=100, values={"max_steps": 5}),
            cell("t1", "s30", resolved=True, tokens=900, values={"max_steps": 30}),
        ]
    )
    effects = axis_effects(rows)
    assert effects["max_steps"]["5"]["resolve_rate"] == 0.0
    assert effects["max_steps"]["30"]["resolve_rate"] == 1.0
    assert effects["max_steps"]["30"]["mean_tokens"] == 900.0


def test_a_setting_that_never_varied_is_not_reported_as_an_axis():
    rows = summarise(
        [
            cell("t1", "a", resolved=True, tokens=100, values={"temperature": 0.0}),
            cell("t2", "b", resolved=True, tokens=200, values={"temperature": 0.0}),
        ]
    )
    assert "temperature" not in axis_effects(rows)


# -- rendering -----------------------------------------------------------


def test_the_report_states_the_answer_and_the_caveats():
    rows = [
        cell("t1", "solid", resolved=True, tokens=400, values={"max_steps": 15}),
        cell("t2", "solid", resolved=True, tokens=400, values={"max_steps": 15}),
        cell("t1", "cheap", resolved=False, tokens=20, values={"max_steps": 5}),
        cell("t2", "cheap", resolved=False, tokens=20, values={"max_steps": 5}),
    ]
    text = markdown(rows)

    assert "Cheapest configuration that resolved every task: `solid`" in text
    assert "tier 1 (synthetic)" in text
    assert "Pareto frontier" in text
    assert "Marginal value of each axis" in text
    assert "0%" in text, "a resolve rate must appear next to every token count"


def test_the_report_names_tasks_that_failed_their_gate():
    """A silently missing task is a hole in the report that nothing else shows."""
    rows = [cell("broken", "c", resolved=False, tokens=0, status="bad_task")]
    assert "failed their baseline gate" in markdown(rows)
    assert "broken" in markdown(rows)


def test_every_table_row_has_as_many_cells_as_the_header():
    """Markdown silently drops the extra cells in an over-long row.

    Two columns were added to the rows and the header edit quietly did not
    apply, so the two most diagnostic numbers in the report -- how often a
    configuration was cut off, and how often it emitted no action -- rendered as
    nothing at all. Counting pipes is cheap and catches the whole class.
    """
    rows = [cell("t1", "c", resolved=True, tokens=100)]
    tables = [
        block for block in markdown(rows).split("\n\n") if block.lstrip().startswith("| config |")
    ]
    assert tables, "the report should contain at least one configuration table"

    for table in tables:
        lines = [line for line in table.splitlines() if line.startswith("|")]
        widths = {line.count("|") for line in lines}
        assert len(widths) == 1, f"ragged table: {lines}"


def test_the_cut_off_rate_reaches_the_rendered_report():
    """The number that turned a guess into a diagnosis."""
    starved = cell("t1", "c", resolved=False, tokens=4000, calls=15)
    starved.agent.tool_calls = {"<truncated>": 15, "<unparsed>": 15}

    text = markdown([starved])
    assert "cut off" in text
    assert "100%" in text


def test_the_analysis_is_available_as_data_not_only_as_text():
    rows = [cell("t1", "c", resolved=True, tokens=100)]
    data = build(rows)
    assert data["cells"] == 1
    assert data["total_tokens"] == 100
    assert data["tiers"]["1/docker"]["cheapest_full_resolve"]["config"] == "c"


def test_an_uncontained_section_carries_the_egress_caveat():
    """A reader skimming straight to the headline number must be stopped and
    told that this particular section cannot supply it -- the sentence is the
    only thing standing between a resolve here and a resolve mistaken for the
    answer."""
    rows = [cell("t1", "c", resolved=True, tokens=100, sandbox=UNCONTAINED)]
    text = markdown(rows)
    assert "cannot be told apart from a fetched answer" in text


def test_a_contained_section_does_not_carry_the_egress_caveat():
    """A caveat printed next to every section trains readers to skip past it;
    it has to be absent exactly where the backend actually could stop the
    agent reaching the network, or it stops meaning anything."""
    rows = [cell("t1", "c", resolved=True, tokens=100, sandbox=CONTAINED)]
    text = markdown(rows)
    assert "cannot be told apart from a fetched answer" not in text


def test_section_headings_name_the_backend():
    """The same tier run on two backends produces two sections; a heading that
    doesn't say which backend it is would make them look like duplicates or,
    worse, like one section that silently changed its numbers."""
    rows = [
        cell("t1", "c", resolved=True, tokens=100, sandbox=CONTAINED),
        cell("t2", "c", resolved=True, tokens=100, sandbox=UNCONTAINED),
    ]
    text = markdown(rows)
    assert f"on `{CONTAINED['kind']}`" in text
    assert f"on `{UNCONTAINED['kind']}`" in text


def test_a_report_over_no_results_does_not_crash():
    assert "# Token frontier" in markdown([])
