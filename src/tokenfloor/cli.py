"""The command line: one cell, one matrix, one report.

Four verbs, matching the four things a sweep does. ``run`` is the one a
GitHub Actions job invokes -- everything it needs arrives as arguments and it
writes exactly one result file, so a job that dies takes nothing else with it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.table import Table

from .agent import AgentConfig, ToolAgent
from .grid import Grid, GridError, config_name
from .models import DEFAULT_HOST, OllamaClient
from .phases import BadTask, baseline_gate, open_prepared
from .report import build, markdown
from .results import load_results
from .runner import run_cell
from .solvers import GoldenSolver, NoopSolver
from .spec import SpecError, Task, Tier, load_all

app = typer.Typer(
    add_completion=False,
    help="Find the minimum-token agent configuration that still solves a coding task.",
)
console = Console()
errors = Console(stderr=True)

TASKS = Path("tasks")
GRID = Path("configs/grid.yaml")
RESULTS = Path("results/raw")


@app.command()
def validate(
    tasks: Path = typer.Option(TASKS, help="Directory of task files."),
    tier: int | None = typer.Option(None, help="Only this tier."),
    gate: bool = typer.Option(
        False, help="Also run each task's baseline gate. Slower, and the real check."
    ),
    sandbox: str = typer.Option(
        "local", help="local | docker | solari. Backend to run the gate in."
    ),
    ids: bool = typer.Option(False, help="Print matching task ids, one per line, and stop."),
) -> None:
    """Check the task files load, and optionally that they are solvable as specified."""
    selected = _load_tasks(tasks, tier)
    if ids:
        for task in selected:
            print(task.id)
        return

    table = Table("task", "tier", "f2p", "p2p", "patch", "gate")
    failures = 0
    for task in selected:
        verdict = "-"
        if gate:
            verdict, ok = _gate(task, sandbox)
            failures += 0 if ok else 1
        table.add_row(
            task.id,
            str(int(task.tier)),
            str(len(task.test.fail_to_pass)),
            str(len(task.test.pass_to_pass)),
            "yes" if task.golden_patch_text() else "no",
            verdict,
        )
    console.print(table)

    if failures:
        errors.print(f"[red]{failures} task(s) failed their baseline gate[/red]")
        raise typer.Exit(1)


def _gate(task: Task, sandbox_kind: str) -> tuple[str, bool]:
    box = None
    try:
        # Through open_prepared, so setup runs where it can reach the network,
        # exactly as it does in a real cell.
        _, box = open_prepared(task, sandbox_kind)
        baseline_gate(task, box)
    except BadTask as exc:
        errors.print(f"[red]{task.id}[/red]: {exc}")
        return "[red]failed[/red]", False
    except Exception as exc:  # noqa: BLE001 - reported, not raised, so one bad task
        errors.print(f"[red]{task.id}[/red]: {type(exc).__name__}: {exc}")
        return "[red]error[/red]", False
    finally:
        if box is not None:
            box.close()
    return "[green]ok[/green]", True


@app.command()
def grid(
    grid_file: Path = typer.Option(GRID, "--grid", help="Grid definition."),
    tasks: Path = typer.Option(TASKS, help="Directory of task files."),
    tier: int | None = typer.Option(None, help="Only this tier."),
    out: Path | None = typer.Option(None, help="Write the matrix JSON here."),
    sample: int | None = typer.Option(
        None,
        help="Keep only the first N cells. For a dry run -- the report will be partial.",
    ),
) -> None:
    """Expand the grid into a GitHub Actions matrix, or explain why it is too big."""
    selected = _load_tasks(tasks, tier)
    try:
        matrix = Grid.load(grid_file).matrix(selected)
    except GridError as exc:
        errors.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc

    if sample is not None and sample < len(matrix["include"]):
        # Truncation is fine when it is asked for by name and announced; what
        # the expander refuses to do is truncate on its own.
        errors.print(
            f"[yellow]sampling {sample} of {len(matrix['include'])} cells; "
            "this report will be partial[/yellow]"
        )
        matrix = {"include": matrix["include"][:sample]}

    payload = json.dumps(matrix)
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(payload)
        console.print(f"{len(matrix['include'])} cells -> {out}")
    else:
        print(payload)


@app.command()
def models(
    grid_file: Path = typer.Option(GRID, "--grid", help="Grid definition."),
) -> None:
    """List the models a grid needs, one per line, for a cache warm-up step."""
    definition = Grid.load(grid_file)
    for model in sorted({str(value) for value in definition.axes.get("model", [])}):
        print(model)


@app.command()
def run(
    task_id: str = typer.Option(..., "--task", help="Task id."),
    tasks: Path = typer.Option(TASKS, help="Directory of task files."),
    values: str | None = typer.Option(None, help="Axis values as JSON. Overrides --config."),
    config: str | None = typer.Option(
        None, help="Configuration name from the grid, if --values is not given."
    ),
    grid_file: Path = typer.Option(GRID, "--grid", help="Grid definition."),
    solver: str = typer.Option(
        "agent", help="agent | golden | noop. The last two involve no model."
    ),
    sandbox: str = typer.Option("local", help="local | docker | solari."),
    ollama_host: str = typer.Option(DEFAULT_HOST, help="Where Ollama is listening."),
    out: Path = typer.Option(RESULTS, help="Directory to write the result JSON into."),
) -> None:
    """Run one (task, configuration) cell and write its result."""
    task = _one_task(tasks, task_id)
    chosen = _values(values, config, grid_file)
    name = config or config_name({k: v for k, v in chosen.items() if k != "temperature"})

    if solver == "golden":
        attempt, name = GoldenSolver(), config or "golden"
    elif solver == "noop":
        attempt, name = NoopSolver(), config or "noop"
    elif solver == "agent":
        model = chosen.get("model")
        if not model:
            errors.print("[red]the agent solver needs a 'model' value[/red]")
            raise typer.Exit(2)
        attempt = ToolAgent(OllamaClient(str(model), host=ollama_host), _agent_config(chosen))
    else:
        errors.print(f"[red]unknown solver {solver!r}[/red]")
        raise typer.Exit(2)

    result = run_cell(task, attempt, sandbox_kind=sandbox, config_name=name, config=chosen)
    path = result.write(out)

    verdict = "[green]resolved[/green]" if result.resolved else "[yellow]not resolved[/yellow]"
    console.print(
        f"{task.id} / {name}: {verdict} "
        f"status={result.status} tokens={result.total_tokens:,} "
        f"steps={result.agent.steps} stop={result.agent.stop_reason} -> {path}"
    )
    if result.error:
        errors.print(f"[red]{result.error}[/red]")
    # A cell that did not resolve is data, not a build failure; only a harness
    # fault or a broken task is worth a non-zero exit.
    if result.status in ("bad_task", "harness_error"):
        raise typer.Exit(1)


@app.command()
def report(
    results: Path = typer.Argument(RESULTS, help="Directory of result JSON files."),
    markdown_out: Path | None = typer.Option(None, "--markdown", help="Write Markdown here."),
    json_out: Path | None = typer.Option(None, "--json", help="Write the analysis JSON here."),
) -> None:
    """Merge results, compute the frontier per tier, and render the report."""
    rows = load_results(results)
    if not rows:
        errors.print(f"[red]no result files under {results}[/red]")
        raise typer.Exit(1)

    text = markdown(rows)
    if markdown_out:
        markdown_out.parent.mkdir(parents=True, exist_ok=True)
        markdown_out.write_text(text)
    if json_out:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(build(rows), indent=2, sort_keys=True))
    if not markdown_out and not json_out:
        sys.stdout.write(text)
    else:
        console.print(f"{len(rows)} results analysed")


# -- helpers -------------------------------------------------------------


def _load_tasks(tasks: Path, tier: int | None) -> list[Task]:
    try:
        selected = load_all(tasks, Tier(tier) if tier else None)
    except (SpecError, ValueError) as exc:
        errors.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc
    if not selected:
        errors.print(f"[red]no tasks under {tasks}[/red]")
        raise typer.Exit(1)
    return selected


def _one_task(tasks: Path, task_id: str) -> Task:
    for task in _load_tasks(tasks, None):
        if task.id == task_id:
            return task
    errors.print(f"[red]no task {task_id!r} under {tasks}[/red]")
    raise typer.Exit(1)


def _values(values: str | None, config: str | None, grid_file: Path) -> dict[str, Any]:
    if values:
        parsed = json.loads(values)
        if not isinstance(parsed, dict):
            errors.print("[red]--values must be a JSON object[/red]")
            raise typer.Exit(2)
        return parsed
    if config:
        for candidate in Grid.load(grid_file).configs():
            if candidate.name == config:
                return dict(candidate.values)
        errors.print(f"[red]no configuration {config!r} in {grid_file}[/red]")
        raise typer.Exit(1)
    return {}


def _agent_config(values: dict[str, Any]) -> AgentConfig:
    defaults = AgentConfig()
    return AgentConfig(
        max_steps=int(values.get("max_steps", defaults.max_steps)),
        prompt_variant=str(values.get("prompt_variant", defaults.prompt_variant)),
        context_budget=int(values.get("context_budget", defaults.context_budget)),
        temperature=float(values.get("temperature", defaults.temperature)),
        max_tokens=int(values.get("max_tokens", defaults.max_tokens)),
    )


if __name__ == "__main__":
    app()
