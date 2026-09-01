"""From result files to the one claim the sweep exists to make.

That claim is: *this task is solvable at N tokens with configuration X.* Getting
there is mostly arithmetic, with two rules that stop the arithmetic from lying.

**Resolve rate travels with every token count.** A configuration that resolves
nothing costs almost nothing, and on a plot of tokens alone it wins. So the
frontier is computed over two objectives -- fewer tokens *and* more resolved --
and the headline answer is drawn only from configurations that resolved
something.

**Every number is reported per tier.** A local 1.5B model resolving nothing at
tier 3 is the expected result and says nothing about the configuration;
resolving nothing at tier 1 says a great deal. Pooling them would average a
measurement with a foregone conclusion.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

from .results import CellResult


@dataclass(frozen=True)
class ConfigSummary:
    """One configuration's behaviour across the tasks of one tier, on one backend."""

    tier: int
    config_name: str
    #: Which sandbox produced these numbers, and whether it could actually stop
    #: the agent reaching the network. Part of the row's identity rather than a
    #: label on it: a run in a container and a run on a bare host answer
    #: different questions, and averaging them answers neither.
    sandbox_kind: str = "unknown"
    contained: bool = False
    values: dict[str, Any] = field(default_factory=dict)
    tasks: int = 0
    resolved: int = 0
    total_tokens: int = 0
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    steps: int = 0
    partial: float = 0.0
    duration_s: float = 0.0
    stop_reasons: dict[str, int] = field(default_factory=dict)
    failures: int = 0
    #: Replies that hit the output token limit before finishing an action, and
    #: replies that parsed to no action at all. A configuration that truncates
    #: every reply is not a configuration that failed to solve the task -- it is
    #: one whose output budget cannot hold an action -- and without this column
    #: the two are the same row.
    truncated: int = 0
    unparsed: int = 0

    @property
    def resolve_rate(self) -> float:
        return round(self.resolved / self.tasks, 4) if self.tasks else 0.0

    @property
    def mean_tokens(self) -> float:
        return round(self.total_tokens / self.tasks, 1) if self.tasks else 0.0

    @property
    def tokens_per_resolved(self) -> float | None:
        """Cost of a success. ``None`` when there were none -- not infinity and
        certainly not zero, both of which would sort as if they meant something."""
        if not self.resolved:
            return None
        return round(self.total_tokens / self.resolved, 1)

    @property
    def model_free(self) -> bool:
        """True for a row produced without ever calling a model.

        The golden and no-op solvers are run to prove the harness, and they cost
        nothing -- so on a plot of tokens they sit at the origin and win. Naming
        them keeps them out of the answer while leaving them visible in the
        table, where they are the sanity check they were meant to be.
        """
        return self.calls == 0

    @property
    def mean_steps(self) -> float:
        return round(self.steps / self.tasks, 2) if self.tasks else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "tier": self.tier,
            "config": self.config_name,
            "sandbox": self.sandbox_kind,
            "contained": self.contained,
            "values": self.values,
            "tasks": self.tasks,
            "resolved": self.resolved,
            "resolve_rate": self.resolve_rate,
            "total_tokens": self.total_tokens,
            "mean_tokens": self.mean_tokens,
            "tokens_per_resolved": self.tokens_per_resolved,
            "mean_steps": self.mean_steps,
            "mean_partial": round(self.partial / self.tasks, 4) if self.tasks else 0.0,
            "calls": self.calls,
            "truncated": self.truncated,
            "unparsed": self.unparsed,
            "truncation_rate": round(self.truncated / self.calls, 3) if self.calls else 0.0,
            "model_free": self.model_free,
            "stop_reasons": self.stop_reasons,
            "failures": self.failures,
        }


def _kind(result: CellResult) -> str:
    return str(result.sandbox.get("kind", "unknown"))


def summarise(results: list[CellResult]) -> list[ConfigSummary]:
    """Aggregate cells into one row per (tier, sandbox, configuration).

    The sandbox is part of the key, not a column. We already refuse to pool
    tiers, because a zero on SWE-bench Pro and a zero on a synthetic task mean
    different things; a number from a backend that could not stop the agent
    reaching the network differs from a contained one in exactly the same way,
    and averaging the two produces a figure that describes neither run.

    Cells that never produced a verdict -- a broken task, a harness fault --
    are counted in ``failures`` and excluded from the rates. Letting them count
    as unresolved would blame a configuration for the harness's mistake; hiding
    them entirely would let a config that crashed on the hard tasks look strong
    on the easy ones.
    """

    def counts(cell: CellResult) -> bool:
        """Whether this cell says anything about the configuration.

        A cell whose agent never managed a single model call did not measure the
        configuration; it measured the inference server being down. Counting it
        as an unresolved attempt would report a whole sweep of real-looking
        zeros when the truth is that nothing ran.
        """
        if cell.grade is None:
            return False
        return not (cell.agent.stop_reason == "error" and cell.agent.usage.calls == 0)

    grouped: dict[tuple[int, str, str], list[CellResult]] = defaultdict(list)
    for result in results:
        grouped[(result.tier, _kind(result), result.config_name)].append(result)

    summaries: list[ConfigSummary] = []
    for (tier, sandbox_kind, config_name), cells in sorted(grouped.items()):
        graded = [cell for cell in cells if counts(cell)]
        summaries.append(
            ConfigSummary(
                tier=tier,
                config_name=config_name,
                sandbox_kind=sandbox_kind,
                contained=bool(cells[0].sandbox.get("network_isolated")),
                values=cells[0].config,
                tasks=len(graded),
                resolved=sum(1 for cell in graded if cell.resolved),
                total_tokens=sum(cell.total_tokens for cell in graded),
                calls=sum(cell.agent.usage.calls for cell in graded),
                prompt_tokens=sum(cell.agent.usage.prompt_tokens for cell in graded),
                completion_tokens=sum(cell.agent.usage.completion_tokens for cell in graded),
                steps=sum(cell.agent.steps for cell in graded),
                partial=sum(cell.grade.partial for cell in graded if cell.grade),
                duration_s=round(sum(cell.duration_s for cell in graded), 2),
                stop_reasons=dict(Counter(cell.agent.stop_reason for cell in cells)),
                truncated=sum(cell.agent.tool_calls.get("<truncated>", 0) for cell in graded),
                unparsed=sum(cell.agent.tool_calls.get("<unparsed>", 0) for cell in graded),
                failures=len(cells) - len(graded),
            )
        )
    return summaries


def pareto_frontier(summaries: list[ConfigSummary]) -> list[ConfigSummary]:
    """The non-dominated configurations: nothing resolves more for less.

    A configuration is dominated when another resolves at least as often for no
    more tokens, and is strictly better on one of the two. Ties on both are all
    kept -- two configurations that perform identically are genuinely both
    answers, and picking one arbitrarily would hide that.
    """
    frontier: list[ConfigSummary] = []
    for candidate in summaries:
        dominated = any(
            other is not candidate
            and other.resolve_rate >= candidate.resolve_rate
            and other.mean_tokens <= candidate.mean_tokens
            and (
                other.resolve_rate > candidate.resolve_rate
                or other.mean_tokens < candidate.mean_tokens
            )
            for other in summaries
        )
        if not dominated:
            frontier.append(candidate)
    return sorted(frontier, key=lambda s: (s.mean_tokens, -s.resolve_rate))


def cheapest_resolving(summaries: list[ConfigSummary], *, minimum_rate: float = 1.0):
    """The answer to the question, or ``None`` if nothing earned one.

    ``minimum_rate`` defaults to 1.0: the cheapest configuration that solved
    *every* task in the tier. Nothing meeting that bar is itself a result and is
    reported as such, rather than quietly relaxed until something qualifies.

    Rows that never called a model are excluded. The golden solver resolves
    everything for zero tokens by construction, and letting it answer the
    question would make the report a tautology.

    So are rows from a backend that could not stop the agent reaching the
    network. This repository is public, so its fixtures and their golden patches
    are on the internet: a resolve obtained with egress open cannot be told apart
    from one obtained by fetching the answer. Those rows stay in the tables,
    where they are still informative -- they just cannot be the claim the report
    makes.
    """
    qualifying = [
        s
        for s in summaries
        if s.resolve_rate >= minimum_rate and s.tasks and not s.model_free and s.contained
    ]
    if not qualifying:
        return None
    return min(qualifying, key=lambda s: (s.mean_tokens, -s.resolve_rate))


def axis_effects(summaries: list[ConfigSummary]) -> dict[str, dict[str, dict[str, float]]]:
    """Mean resolve rate and mean tokens for each value of each axis.

    Crude -- it averages over everything else rather than holding it fixed --
    but it answers the question a grid is usually run to answer: does raising
    this knob ever buy anything?
    """
    buckets: dict[str, dict[str, list[ConfigSummary]]] = defaultdict(lambda: defaultdict(list))
    for summary in summaries:
        for axis, value in summary.values.items():
            buckets[axis][str(value)].append(summary)

    effects: dict[str, dict[str, dict[str, float]]] = {}
    for axis, values in buckets.items():
        if len(values) < 2:
            continue  # A constant is not an axis and has no effect to report.
        effects[axis] = {
            value: {
                "resolve_rate": round(sum(s.resolve_rate for s in rows) / len(rows), 4),
                "mean_tokens": round(sum(s.mean_tokens for s in rows) / len(rows), 1),
                "configs": len(rows),
            }
            for value, rows in sorted(values.items())
        }
    return effects


# -- rendering -----------------------------------------------------------


def build(results: list[CellResult]) -> dict[str, Any]:
    """The whole analysis, as data. The Markdown is a view of this."""
    summaries = summarise(results)
    # One section per (tier, backend). Splitting here rather than filtering
    # afterwards means the frontier, the axis effects and the answer are each
    # computed over rows that are actually comparable.
    sections: dict[tuple[int, str], list[ConfigSummary]] = defaultdict(list)
    for summary in summaries:
        sections[(summary.tier, summary.sandbox_kind)].append(summary)

    tiers = {}
    for (tier, kind), rows in sorted(sections.items()):
        answer = cheapest_resolving(rows)
        tiers[f"{tier}/{kind}"] = {
            "tier": tier,
            "sandbox": kind,
            "contained": rows[0].contained,
            "configs": [row.to_dict() for row in sorted(rows, key=lambda r: r.mean_tokens)],
            "frontier": [row.to_dict() for row in pareto_frontier(rows)],
            "cheapest_full_resolve": answer.to_dict() if answer else None,
            "model_free": [row.config_name for row in rows if row.model_free],
            "axis_effects": axis_effects(rows),
            "tasks": sorted(
                {
                    r.task_id
                    for r in results
                    if r.tier == tier and str(r.sandbox.get("kind", "unknown")) == kind
                }
            ),
        }

    return {
        "cells": len(results),
        "graded": sum(1 for r in results if r.status == "graded"),
        "bad_tasks": sorted({r.task_id for r in results if r.status == "bad_task"}),
        "harness_errors": sum(1 for r in results if r.status == "harness_error"),
        "never_ran": sum(
            1 for r in results if r.agent.stop_reason == "error" and r.agent.usage.calls == 0
        ),
        "first_agent_error": next(
            (r.agent.note for r in results if r.agent.stop_reason == "error" and r.agent.note),
            None,
        ),
        "total_tokens": sum(r.total_tokens for r in results),
        "tiers": tiers,
    }


TIER_NAMES = {1: "tier 1 (synthetic)", 2: "tier 2 (easy real)", 3: "tier 3 (SWE-bench Pro)"}


def markdown(results: list[CellResult]) -> str:
    """A report for the Actions job summary."""
    data = build(results)
    out: list[str] = ["# Token frontier", ""]
    out.append(
        f"{data['cells']} cells, {data['graded']} graded, "
        f"{data['total_tokens']:,} tokens spent in total."
    )
    if data["bad_tasks"]:
        out.append("")
        out.append(
            f"**{len(data['bad_tasks'])} task(s) failed their baseline gate and were not "
            f"graded:** {', '.join(data['bad_tasks'])}"
        )
    if data["harness_errors"]:
        out.append(f"\n**{data['harness_errors']} cell(s) failed inside the harness.**")
    if data["never_ran"]:
        out.append(
            f"\n**{data['never_ran']} cell(s) never reached the model at all** -- those are "
            "excluded from every rate below, because they measure the inference server "
            "rather than the configuration. First error: "
            f"`{data['first_agent_error']}`"
        )

    for section in data["tiers"].values():
        tier, kind = section["tier"], section["sandbox"]
        out += ["", f"## {TIER_NAMES.get(tier, f'tier {tier}')} on `{kind}`", ""]
        if not section["contained"]:
            out.append(
                f"_The `{kind}` backend cannot stop a command reaching the network, and "
                "this repository is public, so a resolve here cannot be told apart from a "
                "fetched answer. These rows are reported but cannot be the answer._"
            )
            out.append("")
        answer = section["cheapest_full_resolve"]
        if answer:
            out.append(
                f"**Cheapest configuration that resolved every task: `{answer['config']}` "
                f"at {answer['mean_tokens']:,.0f} tokens per task.**"
            )
        else:
            out.append(
                "**No configuration resolved every task here.** The frontier below is "
                "still informative, but nothing here is an answer yet."
            )

        if section["model_free"]:
            out.append(
                f"\n_Excluded from the answer: {', '.join(section['model_free'])} -- "
                "no model calls, so zero tokens is a definition rather than a result._"
            )

        out += ["", "### Pareto frontier", "", _table(section["frontier"])]
        out += ["", "<details><summary>All configurations</summary>", ""]
        out += [_table(section["configs"]), "", "</details>"]

        if section["axis_effects"]:
            out += ["", "### Marginal value of each axis", ""]
            for axis, values in section["axis_effects"].items():
                out.append(f"**{axis}**")
                out.append("")
                out.append("| value | resolve rate | mean tokens |")
                out.append("| --- | ---: | ---: |")
                for value, stats in values.items():
                    out.append(
                        f"| {value} | {stats['resolve_rate']:.0%} | {stats['mean_tokens']:,.0f} |"
                    )
                out.append("")
    return "\n".join(out) + "\n"


def _table(rows: list[dict[str, Any]]) -> str:
    header = (
        "| config | resolved | rate | mean tokens | tokens per resolve | mean steps "
        "| cut off | no action | stop |"
    )
    lines = [header, "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for row in rows:
        per_resolve = row["tokens_per_resolved"]
        stops = ", ".join(f"{k}x{v}" for k, v in sorted(row["stop_reasons"].items()))
        lines.append(
            f"| `{row['config']}` | {row['resolved']}/{row['tasks']} | "
            f"{row['resolve_rate']:.0%} | {row['mean_tokens']:,.0f} | "
            f"{per_resolve if per_resolve is not None else '--'} | "
            f"{row['mean_steps']} | {row['truncation_rate']:.0%} | "
            f"{row['unparsed']} | {stops} |"
        )
    return "\n".join(lines)
