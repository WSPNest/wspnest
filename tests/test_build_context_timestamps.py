"""Regression checks for artifact metadata collisions in Docker build inputs."""

import importlib.util
import os
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / ".github/scripts/refresh_build_context_timestamps.py"
spec = importlib.util.spec_from_file_location("context_timestamps", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_equal_metadata_different_bytes_get_distinct_timestamps(tmp_path):
    paths = []
    for case, content in [("07", b"12345678"), ("08", b"87654321")]:
        path = tmp_path / case / "environment/public/checkpoint.json"
        path.parent.mkdir(parents=True)
        path.write_bytes(content)
        path.chmod(0o444)
        os.utime(path, ns=(1700000000000000000, 1700000000000000000))
        paths.append(path)
    before = [(p.read_bytes(), p.stat().st_mode) for p in paths]
    assert paths[0].stat().st_size == paths[1].stat().st_size
    assert paths[0].stat().st_mtime_ns == paths[1].stat().st_mtime_ns
    assert module.refresh_context_metadata(tmp_path) == 2
    assert paths[0].stat().st_mtime_ns != paths[1].stat().st_mtime_ns
    assert [(p.read_bytes(), p.stat().st_mode) for p in paths] == before
    timestamps = [p.stat().st_mtime_ns for p in paths]
    module.refresh_context_metadata(tmp_path)
    assert [p.stat().st_mtime_ns for p in paths] == timestamps


def test_equal_contents_keep_equal_timestamps_and_symlinks_are_skipped(tmp_path):
    outside = tmp_path / "outside"
    outside.write_bytes(b"external")
    before = outside.stat().st_mtime_ns
    root = tmp_path / "tasks"
    root.mkdir()
    (root / "one").write_bytes(b"same")
    (root / "two").write_bytes(b"same")
    (root / "link").symlink_to(outside)
    (root / "directory-link").symlink_to(tmp_path, target_is_directory=True)
    assert module.refresh_context_metadata(root) == 2
    assert (root / "one").stat().st_mtime_ns == (root / "two").stat().st_mtime_ns
    assert outside.stat().st_mtime_ns == before


def test_missing_input_directory_fails(tmp_path):
    with pytest.raises(ValueError, match="does not exist"):
        module.refresh_context_metadata(tmp_path / "missing")
