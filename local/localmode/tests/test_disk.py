"""Disk accounting for setup's report."""

import os

from localmode.disk import human
from localmode.disk import tree_size


def test_tree_size_counts_files_once_and_ignores_symlink_targets(tmp_path):
    (tmp_path / "a").write_bytes(b"x" * 100_000)
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b").write_bytes(b"y" * 50_000)
    os.link(tmp_path / "a", tmp_path / "sub" / "a-hardlink")
    outside = tmp_path.parent / f"{tmp_path.name}-outside"
    outside.write_bytes(b"z" * 1_000_000)
    os.symlink(outside, tmp_path / "link")
    size = tree_size(tmp_path)
    assert 150_000 <= size < 200_000


def test_missing_tree_is_zero(tmp_path):
    assert tree_size(tmp_path / "nope") == 0


def test_human():
    assert human(0) == "0 B"
    assert human(1536) == "1.5 KB"
    assert human(4_683_087_332) == "4.4 GB"
