"""Changesets: the authoritative record of what an agent did."""

from __future__ import annotations

import pytest

from tokenfloor.changes import Changeset, PatchError, apply_unified_diff

BEFORE = {"a.py": b"one\n", "b.py": b"two\n", "keep.py": b"same\n"}


def test_between_records_writes_and_deletes():
    after = {"a.py": b"ONE\n", "keep.py": b"same\n", "new.py": b"new\n"}
    change = Changeset.between(BEFORE, after)
    assert change.written == {"a.py": b"ONE\n", "new.py": b"new\n"}
    assert change.deleted == ("b.py",)
    assert change.files == ["a.py", "b.py", "new.py"]


def test_an_untouched_tree_produces_nothing():
    assert Changeset.between(BEFORE, dict(BEFORE)).is_empty


def test_applying_replays_exactly():
    after = {"a.py": b"ONE\n", "keep.py": b"same\n", "new.py": b"new\n"}
    change = Changeset.between(BEFORE, after)
    assert change.apply(BEFORE) == after


def test_dropping_paths_leaves_the_rest():
    change = Changeset(written={"a.py": b"x", "tests/t.py": b"y"}, deleted=("b.py", "tests/u.py"))
    trimmed = change.without({"tests/t.py", "tests/u.py"})
    assert trimmed.written == {"a.py": b"x"}
    assert trimmed.deleted == ("b.py",)


def test_the_diff_is_readable_and_derived_from_the_changeset():
    change = Changeset.between(BEFORE, {**BEFORE, "a.py": b"ONE\n"})
    diff = change.unified_diff(BEFORE)
    assert "--- a/a.py" in diff
    assert "-one" in diff and "+ONE" in diff


def test_binary_files_are_named_rather_than_dumped():
    before = {"blob.bin": b"\x00\x01"}
    change = Changeset.between(before, {"blob.bin": b"\x00\x02"})
    assert "Binary files differ" in change.unified_diff(before)


def test_stats_summarise_the_size_of_the_attempt():
    change = Changeset.between(BEFORE, {"a.py": b"ONE\n", "keep.py": b"same\n"})
    stats = change.stats()
    assert stats["files_changed"] == 2
    assert stats["files_deleted"] == 1


# -- unified diffs -------------------------------------------------------

PATCH = """--- a/a.py
+++ b/a.py
@@ -1 +1 @@
-one
+ONE
"""


def test_a_unified_diff_becomes_a_changeset():
    change = apply_unified_diff(BEFORE, PATCH)
    assert change.written == {"a.py": b"ONE\n"}
    assert change.deleted == ()


def test_an_empty_patch_changes_nothing():
    assert apply_unified_diff(BEFORE, "   \n").is_empty


def test_a_patch_that_does_not_apply_is_an_error_not_a_silent_no_op():
    """A silently-skipped golden patch would mark a broken task as solvable."""
    with pytest.raises(PatchError, match="did not apply"):
        apply_unified_diff({"a.py": b"something else\n"}, PATCH)


def test_the_round_trip_is_stable():
    """diff(changeset) applied back must reproduce the same changeset."""
    after = {**BEFORE, "a.py": b"ONE\ntwo\n"}
    change = Changeset.between(BEFORE, after)
    assert apply_unified_diff(BEFORE, change.unified_diff(BEFORE)).written == change.written
