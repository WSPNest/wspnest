"""Detect WSPNest task IDs touched in a git diff or list of file paths.

Usage:
    python .github/scripts/detect_changed_tasks.py --base origin/main --head HEAD
    python .github/scripts/detect_changed_tasks.py --files tasks/foo/task.yaml tasks/bar/generate.py
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def extract_task_ids(paths: list[str], *, root: Path | None = None) -> list[str]:
    found: set[str] = set()
    for raw in paths:
        norm = raw.strip().replace("\\", "/")
        parts = [p for p in norm.split("/") if p]
        if len(parts) >= 2 and parts[0] == "tasks":
            tid = parts[1]
            if tid.startswith(("_", ".")):
                continue
            if root is not None and not (root / "tasks" / tid / "task.yaml").is_file():
                continue
            found.add(tid)
    return sorted(found)


def git_changed_files(base: str, head: str, cwd: Path | None = None) -> list[str]:
    proc = subprocess.run(
        ["git", "diff", "--name-only", f"{base}...{head}"],
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        proc = subprocess.run(
            ["git", "diff", "--name-only", base, head],
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            check=True,
        )
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Detect changed WSPNest task IDs.")
    ap.add_argument("--base", default="origin/main")
    ap.add_argument("--head", default="HEAD")
    ap.add_argument("--files", nargs="*", help="Explicit file paths instead of running git diff.")
    ap.add_argument("--root", type=Path, default=None, help="Optional repo root to verify tasks/<id>/task.yaml exists.")
    ap.add_argument("--format", choices=("lines", "json"), default="lines")
    args = ap.parse_args(argv)

    paths = args.files if args.files is not None else git_changed_files(args.base, args.head)
    task_ids = extract_task_ids(paths, root=args.root)
    if args.format == "json":
        print(json.dumps(task_ids))
    else:
        for tid in task_ids:
            print(tid)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
