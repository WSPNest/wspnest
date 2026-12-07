"""Unit tests for .github/scripts CI helpers and workflow YAML syntax/security."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent


def _load_script(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


detect_mod = _load_script("detect_changed_tasks", ".github/scripts/detect_changed_tasks.py")
render_mod = _load_script("render_trial_summary", ".github/scripts/render_trial_summary.py")


def test_detect_changed_tasks_extracts_unique_sorted_ids():
    files = [
        "tasks/lora-merge-wsp/task.yaml",
        "tasks/lora-merge-wsp/lib/merging.py",
        "tasks/jepa-physics-wsp/generate.py",
        "tasks/_template/task.yaml",
        "README.md",
        "wspnest/__main__.py",
    ]
    assert detect_mod.extract_task_ids(files) == ["jepa-physics-wsp", "lora-merge-wsp"]


def test_detect_changed_tasks_filters_nonexistent_when_root_given():
    files = [
        "tasks/logit-lens-4way/task.yaml",
        "tasks/deleted-task/task.yaml",
    ]
    assert detect_mod.extract_task_ids(files, root=ROOT) == ["logit-lens-4way"]


def test_mls_bench_score_anchoring():
    # floor=0.1 -> 0.0, ref=0.5 -> 0.5, ceiling=1.0 -> 1.0
    assert render_mod.compute_anchored_score(0.0, floor=0.1, ref=0.5) == pytest.approx(0.0)
    assert render_mod.compute_anchored_score(0.1, floor=0.1, ref=0.5) == pytest.approx(0.0)
    assert render_mod.compute_anchored_score(0.3, floor=0.1, ref=0.5) == pytest.approx(0.25)
    assert render_mod.compute_anchored_score(0.5, floor=0.1, ref=0.5) == pytest.approx(0.5)
    assert render_mod.compute_anchored_score(0.75, floor=0.1, ref=0.5) == pytest.approx(0.75)
    assert render_mod.compute_anchored_score(1.0, floor=0.1, ref=0.5) == pytest.approx(1.0)


def test_render_trial_summary_reads_rewards_anchors_details_and_audit(tmp_path: Path):
    jobs = tmp_path / "jobs"
    t1 = jobs / "2026-11-30__01" / "demo-ep01__abc"
    t2 = jobs / "2026-11-30__01" / "demo-ep02__def"
    (t1 / "verifier").mkdir(parents=True)
    (t2 / "verifier").mkdir(parents=True)

    (t1 / "verifier" / "reward.txt").write_text("0.750\n", encoding="utf-8")
    (t1 / "verifier" / "details.json").write_text(json.dumps({"raw_score": 0.75, "gates_passed": True}), encoding="utf-8")

    (t2 / "verifier" / "reward.txt").write_text("0.000\n", encoding="utf-8")
    (t2 / "verifier" / "details.json").write_text(json.dumps({"raw_score": 0.62, "gates_passed": False}), encoding="utf-8")

    card = tmp_path / "task.yaml"
    card.write_text(
        yaml.safe_dump({
            "id": "demo",
            "metric": {"name": "recovery", "chance": 0.0},
            "baselines": [
                {"name": "no-op", "score": 0.0},
                {"name": "strong-classical", "score": 0.5},
                {"name": "reference solver", "score": 0.96},
            ],
        }),
        encoding="utf-8",
    )

    audit_path = tmp_path / "audit.json"
    audit_path.write_text(
        json.dumps({
            "clean": False,
            "trials": {
                "demo-ep01__abc": {"clean": True, "flags": []},
                "demo-ep02__def": {"clean": False, "flags": [{"flag": "GRADIENT_USE"}]},
            },
        }),
        encoding="utf-8",
    )

    anchors = render_mod.load_task_anchors(card)
    assert anchors is not None
    assert anchors["floor"] == pytest.approx(0.0)
    assert anchors["ref"] == pytest.approx(0.5)
    assert anchors["ref_name"] == "strong-classical"

    rows = render_mod.collect_trials(jobs, audit_report=audit_path, anchors=anchors)
    assert len(rows) == 2
    assert rows[0]["anchored"] == pytest.approx(0.75)
    assert rows[1]["anchored"] == pytest.approx(0.0)

    md = render_mod.render_markdown(
        rows, mode="eval", task_id="demo", agent="claude-code", model="test-model", anchors=anchors
    )
    assert "Mean reward:** **0.375**" in md
    assert "Mean MLS-Bench anchored:** **0.375**" in md
    assert "Anchored (MLS-Bench)" in md
    assert "`demo-ep01`" in md and "PASS" in md and "CLEAN" in md
    assert "`demo-ep02`" in md and "FAIL" in md and "FLAGGED (1)" in md


def test_render_trial_summary_flags_out_of_range_reward(tmp_path: Path):
    jobs = tmp_path / "jobs"
    t1 = jobs / "2026-11-30__01" / "bad-ep01__abc"
    (t1 / "verifier").mkdir(parents=True)
    (t1 / "verifier" / "reward.txt").write_text("1.500\n", encoding="utf-8")

    rows = render_mod.collect_trials(jobs)
    assert rows[0]["out_of_range"] is True
    md = render_mod.render_markdown(rows, mode="eval", task_id="bad")
    assert "Reward contract warning" in md


def test_all_ci_workflows_parse_and_satisfy_security_invariants():
    wf_dir = ROOT / ".github" / "workflows"
    workflows = sorted(wf_dir.glob("*.yml"))
    assert len(workflows) >= 3
    for wf in workflows:
        parsed = yaml.safe_load(wf.read_text(encoding="utf-8"))
        assert isinstance(parsed, dict) and "jobs" in parsed and len(parsed["jobs"]) >= 1

    # Guard against unsafe direct ${{ github.event.inputs.* }} interpolation inside scripts
    for name in ("harbor-trials.yml", "task-quality-judge.yml", "checks-passed.yml"):
        text = (wf_dir / name).read_text(encoding="utf-8")
        assert "'${{ github.event.inputs." not in text
        assert '"${{ github.event.inputs.' not in text

    trials_text = (wf_dir / "harbor-trials.yml").read_text(encoding="utf-8")
    assert "head_repo" in trials_text and "head_sha" in trials_text and "is_fork" in trials_text

    judge_text = (wf_dir / "task-quality-judge.yml").read_text(encoding="utf-8")
    assert "QUALITY.md" in judge_text and "CONTRIBUTING.md" in judge_text and "head_sha" in judge_text
