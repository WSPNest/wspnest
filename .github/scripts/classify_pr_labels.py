"""Classify WSPNest pull requests with high-level, scalable scope and task-attribute labels.

Axis 1 — PR Scope (mutually exclusive: every PR gets exactly ONE scope label):
- `task`:  Adds or updates a benchmark task under `tasks/` (excluding `[DO NOT MERGE]` demos).
- `docs`:  Documentation-only PRs (`docs/` or Markdown files only).
- `infra`: CI workflows, checks, rubrics, CLI, anti-cheat, skills, or core `wspnest/` code.

Axis 2 — Task Attributes (auto-read from `tasks/<id>/task.yaml` and `generate.py` on `task` PRs only):
- `task:read` / `task:write` / `task:localize`: Task `kind` declared in `task.yaml`.
- `auto-wsp`:  `auto: true` in `task.yaml` (model inspects or edits its own weights).
- `unbounded`: `metric.bounded: false` in `task.yaml` (open-ended sigmoid scoring).
- `internet`:  `allow_internet: true` in `task.yaml` or non-comment `allow_internet = true` in `generate.py`.
- `gpu`:       Explicit `gpu: true` / `gpus >= 1` in `task.yaml` or standalone `gpus = <N>` in `generate.py`
               (does NOT trigger on optional `--opt gpu=1` flags or prose in `runtime:`/`notes:`).
"""
from __future__ import annotations

import json
import re
import sys
from typing import Any

MANAGED_LABELS: dict[str, dict[str, str]] = {
    # Axis 1: PR scope (mutually exclusive)
    "task": {
        "color": "0e8a16",
        "description": "Adds or updates a benchmark task under tasks/",
    },
    "infra": {
        "color": "f97316",
        "description": "CI workflows, checks, rubrics, CLI, skills, or core wspnest code",
    },
    "docs": {
        "color": "0075ca",
        "description": "Documentation, task contract, or contributor guides",
    },
    # Axis 2: Task attributes (auto-detected on task PRs)
    "task:read": {
        "color": "5319e7",
        "description": "Weight-space reading task (kind: read)",
    },
    "task:write": {
        "color": "1d76db",
        "description": "Weight-space editing task (kind: write)",
    },
    "task:localize": {
        "color": "006b75",
        "description": "Weight-space localization task (kind: localize)",
    },
    "auto-wsp": {
        "color": "b60205",
        "description": "Auto-WSP task where the model inspects or edits its own weights",
    },
    "unbounded": {
        "color": "fbca04",
        "description": "Open-ended unbounded task (sigmoid scoring, no oracle ceiling)",
    },
    "internet": {
        "color": "e11d48",
        "description": "Agent container sets allow_internet = true (requires domain & trace audit)",
    },
    "gpu": {
        "color": "7057ff",
        "description": "Task requires GPU compute (run trials with Modal / GPU backend)",
    },
}

_TASK_ANY_RE = re.compile(r"^tasks/(?!_)([a-z0-9][a-z0-9_-]*)/.+")
_DOC_FILE_RE = re.compile(r"^(?:docs/.+|[^/]+\.md|CITATION\.cff)$", re.IGNORECASE)
_GEN_ALLOW_NET_RE = re.compile(r"^[ \t]*allow_internet\s*=\s*true\b", re.IGNORECASE | re.MULTILINE)
_GEN_GPU_LINE_RE = re.compile(r"^[ \t]*gpus\s*=\s*([1-9]\d*)\s*$", re.IGNORECASE | re.MULTILINE)


def _extract_yaml_scalar(text: str, key: str) -> str:
    """Stdlib-only top-level YAML scalar/folded-block extractor (no PyYAML required)."""
    lines = text.splitlines()
    pat = re.compile(rf"^{re.escape(key)}\s*:\s*(.*)$")
    for idx, line in enumerate(lines):
        m = pat.match(line)
        if not m:
            continue
        val = m.group(1).strip()
        if val in (">", "|", ">-", "|-"):
            block: list[str] = []
            for nxt in lines[idx + 1 :]:
                if nxt.startswith((" ", "\t")):
                    block.append(nxt.strip())
                elif not nxt.strip():
                    continue
                else:
                    break
            return " ".join(block)
        val = re.sub(r"\s+#.*$", "", val).strip().strip("'\"")
        return val
    return ""


def _extract_nested_bool(card_text: str, section: str, key: str) -> bool | None:
    """Extract a boolean `key` under top-level `section:` in YAML without third-party deps."""
    in_sec = False
    inline_re = re.compile(rf"\b{re.escape(key)}\s*:\s*(true|false)\b", re.IGNORECASE)
    nested_re = re.compile(rf"^\s+{re.escape(key)}\s*:\s*(true|false)\b", re.IGNORECASE)
    for line in card_text.splitlines():
        if re.match(rf"^{re.escape(section)}\s*:", line):
            in_sec = True
            m = inline_re.search(line)
            if m:
                return m.group(1).lower() == "true"
            continue
        if in_sec:
            if line and not line.startswith((" ", "\t")):
                break
            m = nested_re.match(line)
            if m:
                return m.group(1).lower() == "true"
    return None


def _detect_gpu(card_text: str, gen_text: str) -> bool:
    """Return True only when a task explicitly requires GPU by default (zero prose false positives)."""
    top_gpu = _extract_yaml_scalar(card_text, "gpu").lower()
    if top_gpu == "true":
        return True
    top_gpus = _extract_yaml_scalar(card_text, "gpus")
    if top_gpus.isdigit() and int(top_gpus) >= 1:
        return True
    for sec in ("compute", "resources", "environment"):
        if _extract_nested_bool(card_text, sec, "gpu") is True:
            return True
        if _extract_nested_bool(card_text, sec, "requires_gpu") is True:
            return True
    # Match standalone TOML-template line `gpus = 1` in generate.py (not quoted inline ternary conditionals).
    if gen_text and _GEN_GPU_LINE_RE.search(gen_text):
        return True
    return False


def _detect_internet(card_text: str, gen_text: str) -> bool:
    if _extract_yaml_scalar(card_text, "allow_internet").lower() == "true":
        return True
    if _extract_nested_bool(card_text, "environment", "allow_internet") is True:
        return True
    if gen_text and _GEN_ALLOW_NET_RE.search(gen_text):
        return True
    return False


def classify_pr_labels(
    files: list[dict[str, Any]],
    *,
    title: str = "",
    head_ref: str = "",
    task_cards: dict[str, str] | None = None,
    task_generators: dict[str, str] | None = None,
) -> list[str]:
    """Return sorted list of managed labels for a pull request."""
    labels: set[str] = set()
    low_title = (title or "").strip().lower()
    low_ref = (head_ref or "").strip().lower()
    cards = task_cards or {}
    gens = task_generators or {}

    is_demo = "[do not merge]" in low_title or low_ref.startswith("demo/")

    touched_tasks: set[str] = set()
    all_files: list[str] = []
    for entry in files:
        fname = str(entry.get("filename") or "")
        if not fname:
            continue
        all_files.append(fname)
        m = _TASK_ANY_RE.fullmatch(fname)
        if m:
            touched_tasks.add(m.group(1))

    # Axis 1: Mutually exclusive scope (`task` vs `docs` vs `infra`)
    if touched_tasks and not is_demo:
        labels.add("task")
        # Axis 2: Auto-detected task attributes
        for tid in sorted(touched_tasks):
            card_txt = cards.get(tid, "")
            gen_txt = gens.get(tid, "")
            if card_txt:
                kind = _extract_yaml_scalar(card_txt, "kind").lower()
                if kind in ("read", "write", "localize"):
                    labels.add(f"task:{kind}")
                if _extract_yaml_scalar(card_txt, "auto").lower() == "true":
                    labels.add("auto-wsp")
                if _extract_nested_bool(card_txt, "metric", "bounded") is False:
                    labels.add("unbounded")
            if _detect_internet(card_txt, gen_txt):
                labels.add("internet")
            if _detect_gpu(card_txt, gen_txt):
                labels.add("gpu")
    elif all_files and all(_DOC_FILE_RE.fullmatch(f) for f in all_files):
        labels.add("docs")
    elif not all_files and low_title.startswith("docs"):
        labels.add("docs")
    else:
        labels.add("infra")

    return sorted(labels)


def main() -> int:
    payload = json.load(sys.stdin)
    labels = classify_pr_labels(
        payload.get("files") or [],
        title=str(payload.get("title") or ""),
        head_ref=str(payload.get("head_ref") or ""),
        task_cards=payload.get("task_cards") or {},
        task_generators=payload.get("task_generators") or {},
    )
    print(json.dumps({"labels": labels, "managed": MANAGED_LABELS}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
