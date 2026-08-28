"""Grid expansion, and the cap that must never be silently exceeded."""

from __future__ import annotations

import json

import pytest

from tokenfloor.grid import Grid, GridError, config_name
from tokenfloor.spec import Tier, load_all

AXES = {
    "model": ["qwen2.5-coder:1.5b", "deepseek-coder:1.3b"],
    "max_steps": [5, 15],
    "prompt_variant": ["terse"],
}


@pytest.fixture()
def tasks(tasks_dir):
    return load_all(tasks_dir)


def test_the_product_of_the_axes_is_the_number_of_configurations():
    assert Grid(axes=AXES).size == 4
    assert len(Grid(axes=AXES).configs()) == 4


def test_fixed_values_reach_every_configuration_without_naming_it():
    """A constant is not a variable, so it should not clutter the name."""
    grid = Grid(axes={"max_steps": [5, 15]}, fixed={"temperature": 0.0})
    configs = grid.configs()
    assert all(config.get("temperature") == 0.0 for config in configs)
    assert all("temperature" not in config.name for config in configs)


def test_a_grid_with_no_axes_is_refused():
    with pytest.raises(GridError, match="at least one axis"):
        Grid(axes={})


def test_an_empty_axis_is_refused_rather_than_ignored():
    """It would silently collapse the grid to nothing."""
    with pytest.raises(GridError, match="no values produce no cells"):
        Grid(axes={"model": []})


def test_a_setting_cannot_be_both_varied_and_fixed():
    with pytest.raises(GridError, match="varied and held constant"):
        Grid(axes={"max_steps": [5]}, fixed={"max_steps": 15})


# -- names ---------------------------------------------------------------


def test_names_are_stable_and_derived_from_the_values():
    """So two sweeps can be compared without the grid that produced them."""
    first = config_name({"model": "qwen2.5-coder:1.5b", "max_steps": 15})
    second = config_name({"max_steps": 15, "model": "qwen2.5-coder:1.5b"})
    assert first == second == "ms15-mqwen25coder15b"


def test_names_are_filesystem_safe():
    name = config_name({"model": "org/model:7b-q4_K_M", "prompt_variant": "terse"})
    assert set(name) <= set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-")


def test_values_that_slugify_to_the_same_name_are_refused():
    """Otherwise two configurations would write over each other's results."""
    grid = Grid(axes={"model": ["a-b", "a.b"]})
    with pytest.raises(GridError, match="both name themselves"):
        grid.configs()


def test_every_configuration_in_the_shipped_grid_has_a_distinct_name():
    grid = Grid.load("configs/grid.yaml")
    names = [config.name for config in grid.configs()]
    assert len(names) == len(set(names)) == grid.size


# -- expansion -----------------------------------------------------------


def test_cells_are_the_product_of_tasks_and_configurations(tasks):
    cells = Grid(axes=AXES).expand(tasks)
    assert len(cells) == len(tasks) * 4
    assert len({cell.cell_id for cell in cells}) == len(cells)


def test_a_grid_over_the_job_limit_is_an_error_that_says_what_to_cut(tasks):
    """Truncating would leave a hole in the report that nothing in it reveals."""
    huge = Grid(axes={"max_steps": list(range(200))})
    with pytest.raises(GridError, match="over the 256-job matrix limit"):
        huge.expand(tasks)


def test_the_limit_is_a_parameter_so_a_dry_run_can_be_smaller(tasks):
    with pytest.raises(GridError, match="over the 4-job matrix limit"):
        Grid(axes=AXES).expand(tasks, limit=4)


def test_the_shipped_grid_fits_the_shipped_tasks(tasks):
    """The check that stops a sweep failing after the models have been pulled."""
    cells = Grid.load("configs/grid.yaml").expand(tasks)
    assert len(cells) <= 256


# -- the matrix ----------------------------------------------------------


def test_the_matrix_is_json_serialisable_and_shaped_for_actions(tasks):
    matrix = Grid(axes=AXES).matrix(tasks)
    payload = json.loads(json.dumps(matrix))

    assert set(payload) == {"include"}
    entry = payload["include"][0]
    assert entry["task"] in {task.id for task in tasks}
    assert entry["config"]
    assert entry["tier"] == 1
    assert json.loads(entry["values"])["model"]


def test_scalar_axis_values_are_flattened_so_job_names_are_readable(tasks):
    entry = Grid(axes=AXES).matrix(tasks)["include"][0]
    assert entry["max_steps"] in (5, 15)
    assert entry["prompt_variant"] == "terse"


def test_a_tier_filter_narrows_the_matrix(tasks_dir):
    tier_one = load_all(tasks_dir, Tier.SYNTHETIC)
    tier_three = load_all(tasks_dir, Tier.BENCHMARK)
    assert tier_one
    assert Grid(axes=AXES).expand(tier_three) == []


def test_a_missing_grid_file_says_so(tmp_path):
    with pytest.raises(GridError, match="no grid at"):
        Grid.load(tmp_path / "absent.yaml")


def test_a_grid_that_is_not_a_mapping_is_refused(tmp_path):
    path = tmp_path / "grid.yaml"
    path.write_text("- not\n- a mapping\n")
    with pytest.raises(GridError, match="must be a YAML mapping"):
        Grid.load(path)
