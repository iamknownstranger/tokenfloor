"""The task schema.

The validators here are the cheapest place to catch a broken task, and a broken
task is expensive: it burns a whole sweep before anyone notices the numbers are
meaningless. So each rule that guards the grading contract gets a test.
"""

from __future__ import annotations

import textwrap

import pytest

from tokenfloor.spec import (
    BenchmarkSource,
    GitSource,
    LocalSource,
    SpecError,
    Task,
    TestPlan,
    Tier,
    load_all,
)

MINIMAL = textwrap.dedent(
    """
    id: t-001
    tier: 1
    problem_statement: something is wrong
    source:
      kind: local
      path: ../fixtures/whatever
    test:
      fail_to_pass: ["tests/test_a.py::test_x"]
      pass_to_pass: ["tests/test_a.py::test_y"]
    """
)


def task_yaml(**overrides: str) -> str:
    text = MINIMAL
    for key, value in overrides.items():
        text += f"\n{key}: {value}\n"
    return text


# -- the test plan -------------------------------------------------------


def test_a_task_without_fail_to_pass_is_refused():
    """No f2p means no evidence the agent did anything that mattered."""
    with pytest.raises(SpecError, match="at least one fail_to_pass"):
        TestPlan(fail_to_pass=[], pass_to_pass=["tests/test_a.py::test_y"])


def test_a_selector_cannot_be_in_both_sets():
    with pytest.raises(SpecError, match="cannot be in both sets"):
        TestPlan(
            fail_to_pass=["tests/test_a.py::test_x"],
            pass_to_pass=["tests/test_a.py::test_x", "tests/test_a.py::test_y"],
        )


def test_pass_to_pass_may_be_empty():
    """Undesirable, but it is a weaker task rather than a broken one."""
    plan = TestPlan(fail_to_pass=["tests/test_a.py::test_x"])
    assert plan.selectors == ["tests/test_a.py::test_x"]


def test_selector_files_are_what_gets_withheld():
    """Everything before the first '::' is the file; parametrisation is not."""
    plan = TestPlan(
        fail_to_pass=["pkg/tests/test_a.py::test_x[1-2::3]"],
        pass_to_pass=["pkg/tests/test_a.py::TestB::test_y", "other/test_c.py::test_z"],
    )
    assert plan.selector_files == {"pkg/tests/test_a.py", "other/test_c.py"}


def test_a_bare_file_selector_is_its_own_file():
    plan = TestPlan(fail_to_pass=["tests/test_a.py"])
    assert plan.selector_files == {"tests/test_a.py"}


# -- sources -------------------------------------------------------------


def test_the_source_kind_selects_the_shape():
    task = Task.from_yaml(MINIMAL)
    assert isinstance(task.source, LocalSource)
    assert task.tier is Tier.SYNTHETIC


def test_a_short_commit_is_refused():
    """A short sha is ambiguous and drifts as the remote gains objects."""
    with pytest.raises(SpecError, match="40-character"):
        GitSource(repo="https://example.invalid/x.git", commit="abc1234")


def test_a_full_commit_is_accepted():
    source = GitSource(repo="https://example.invalid/x.git", commit="a" * 40)
    assert source.kind == "git"


def test_the_benchmark_source_defaults_to_the_public_dataset():
    source = BenchmarkSource(instance_id="org__repo-1234")
    assert source.dataset == "ScaleAI/SWE-bench_Pro"
    assert source.split == "test"


def test_an_unknown_source_kind_is_refused():
    with pytest.raises(SpecError):
        Task.from_yaml(MINIMAL.replace("kind: local", "kind: subversion"))


# -- the task ------------------------------------------------------------


def test_an_unknown_field_is_refused_rather_than_ignored():
    """A typo that is silently dropped is a task that does not do what it says."""
    with pytest.raises(SpecError):
        Task.from_yaml(MINIMAL + "\nfail_to_pass: [oops]\n")


@pytest.mark.parametrize("bad", ["", "has space", "has/slash", "semi;colon"])
def test_a_task_id_must_be_a_slug(bad):
    with pytest.raises(SpecError):
        Task.from_yaml(MINIMAL.replace("id: t-001", f"id: {bad!r}"))


def test_two_golden_patches_are_refused():
    with pytest.raises(SpecError, match="not both"):
        Task.from_yaml(
            MINIMAL + '\ngolden_patch: "diff"\ngolden_patch_file: "x.patch"\n'
        )


def test_a_task_that_is_not_a_mapping_is_refused():
    with pytest.raises(SpecError, match="mapping"):
        Task.from_yaml("- just\n- a list\n")


def test_a_missing_task_file_says_so(tmp_path):
    with pytest.raises(SpecError, match="no task at"):
        Task.load(tmp_path / "absent.yaml")


# -- loading from disk ---------------------------------------------------


def test_relative_paths_resolve_against_the_task_file(tmp_path):
    (tmp_path / "fixtures" / "whatever").mkdir(parents=True)
    (tmp_path / "tasks").mkdir()
    path = tmp_path / "tasks" / "t.yaml"
    path.write_text(MINIMAL)

    task = Task.load(path)
    assert task.source_path == (tmp_path / "fixtures" / "whatever").resolve()


def test_a_source_path_that_is_not_a_directory_says_so(tmp_path):
    path = tmp_path / "t.yaml"
    path.write_text(MINIMAL)
    with pytest.raises(SpecError, match="not a directory"):
        _ = task_source_path(path)


def task_source_path(path):
    return Task.load(path).source_path


def test_the_golden_patch_is_read_from_its_file(tmp_path):
    (tmp_path / "fixtures" / "whatever").mkdir(parents=True)
    (tmp_path / "fix.patch").write_text("--- a/x\n+++ b/x\n")
    path = tmp_path / "t.yaml"
    path.write_text(MINIMAL + "\ngolden_patch_file: fix.patch\n")

    assert Task.load(path).golden_patch_text() == "--- a/x\n+++ b/x\n"


def test_a_missing_golden_patch_file_says_so(tmp_path):
    path = tmp_path / "t.yaml"
    path.write_text(MINIMAL + "\ngolden_patch_file: absent.patch\n")
    with pytest.raises(SpecError, match="missing"):
        Task.load(path).golden_patch_text()


def test_no_golden_patch_is_allowed():
    assert Task.from_yaml(MINIMAL).golden_patch_text() is None


def test_duplicate_ids_are_refused(tmp_path):
    """Ids name result rows; two tasks sharing one would silently merge."""
    (tmp_path / "fixtures" / "whatever").mkdir(parents=True)
    for name in ("a.yaml", "b.yaml"):
        (tmp_path / name).write_text(MINIMAL)
    with pytest.raises(SpecError, match="duplicate task id"):
        load_all(tmp_path)


def test_loading_filters_by_tier(tmp_path):
    (tmp_path / "fixtures" / "whatever").mkdir(parents=True)
    (tmp_path / "a.yaml").write_text(MINIMAL)
    (tmp_path / "b.yaml").write_text(
        MINIMAL.replace("id: t-001", "id: t-002").replace("tier: 1", "tier: 2")
    )
    assert [t.id for t in load_all(tmp_path, Tier.SYNTHETIC)] == ["t-001"]
    assert [t.id for t in load_all(tmp_path, Tier.EASY_REAL)] == ["t-002"]
    assert len(load_all(tmp_path)) == 2


# -- the tasks actually shipped in this repository -----------------------


def test_every_shipped_task_loads(tasks_dir):
    tasks = load_all(tasks_dir)
    assert tasks, "the repository should ship at least one task"
    for task in tasks:
        assert task.problem_statement.strip(), f"{task.id} has no problem statement"


def test_every_tier_one_task_has_a_local_fixture_and_a_golden_patch(tasks_dir):
    """Tier 1 is the tier that must be solvable, so it must be checkable."""
    for task in load_all(tasks_dir, Tier.SYNTHETIC):
        assert isinstance(task.source, LocalSource)
        assert task.source_path.is_dir()
        patch = task.golden_patch_text()
        assert patch and patch.startswith("---"), f"{task.id} needs a unified diff"


def test_shipped_selector_files_exist_in_their_fixture(tasks_dir):
    """A selector naming a file that is not there grades nothing, quietly."""
    for task in load_all(tasks_dir, Tier.SYNTHETIC):
        for relative in task.test.selector_files:
            assert (task.source_path / relative).is_file(), f"{task.id}: {relative}"
