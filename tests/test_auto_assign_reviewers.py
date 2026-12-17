"""Unit tests for .github/reviewers.yml and .github/workflows/auto-assign-reviewers.yml."""
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent.parent


def test_reviewers_config_valid():
    cfg = yaml.safe_load((ROOT / ".github" / "reviewers.yml").read_text(encoding="utf-8"))
    assert isinstance(cfg, dict) and isinstance(cfg.get("reviewers"), list)
    assert isinstance(cfg.get("max_reviewers"), int) and cfg["max_reviewers"] >= 1
    assert isinstance(cfg.get("required_approvals"), int) and cfg["required_approvals"] >= 2
    reviewers = cfg["reviewers"]
    assert len(reviewers) >= cfg["required_approvals"] + 1
    assert all(isinstance(r, str) and r.strip() and " " not in r for r in reviewers)
    assert len(reviewers) == len({r.lower() for r in reviewers})


def test_review_approval_gate_workflow_valid():
    wf = yaml.safe_load((ROOT / ".github" / "workflows" / "review-approval-gate.yml").read_text(encoding="utf-8"))
    on_block = wf.get("on") or wf.get(True)
    assert {"opened", "ready_for_review", "reopened", "synchronize"} <= set(on_block["pull_request"]["types"])
    assert {"submitted", "edited", "dismissed"} <= set(on_block["pull_request_review"]["types"])
    job = wf["jobs"]["require-approvals"]
    assert job["name"] == "Require 2 Non-Author Approvals"
    checkout_step = job["steps"][0]
    assert "default_branch" in str(checkout_step.get("with", {}).get("ref", ""))
    assert checkout_step.get("with", {}).get("persist-credentials") is False
    script_text = str(job["steps"][1].get("with", {}).get("script", ""))
    assert "required_approvals" in script_text and "APPROVED" in script_text
    assert "commit_id" in script_text and "paginate" in script_text


def test_auto_assign_workflow_valid():
    wf = yaml.safe_load((ROOT / ".github" / "workflows" / "auto-assign-reviewers.yml").read_text(encoding="utf-8"))
    on_block = wf.get("on") or wf.get(True)
    # Uses pull_request (with same-repo guard) to avoid public-repo pull_request_target startup_failure
    pr_types = set(on_block["pull_request"]["types"])
    assert "pull_request_target" not in on_block
    assert {"opened", "ready_for_review", "reopened"} <= pr_types
    assert "workflow_dispatch" in on_block
    job = wf["jobs"]["assign-reviewers"]
    assert "draft == false" in str(job["if"])
    assert wf["permissions"]["pull-requests"] == "write"
    # Must only check out the trusted default branch, never PR head code
    checkout_step = job["steps"][0]
    assert "default_branch" in str(checkout_step.get("with", {}).get("ref", ""))
    assert checkout_step.get("with", {}).get("persist-credentials") is False
    # Must enforce max_reviewers cap, paginate, and not filter via repos.listCollaborators
    script_text = str(job["steps"][1].get("with", {}).get("script", ""))
    assert "listCollaborators" not in script_text
    assert "max_reviewers" in script_text and "maxReviewers" in script_text and "paginate" in script_text


def test_auto_label_workflow_and_classifier():
    import importlib.util

    wf = yaml.safe_load((ROOT / ".github" / "workflows" / "auto-label-prs.yml").read_text(encoding="utf-8"))
    on_block = wf.get("on") or wf.get(True)
    assert {"opened", "synchronize", "reopened", "edited"} <= set(on_block["pull_request"]["types"])
    assert "workflow_dispatch" in on_block

    spec = importlib.util.spec_from_file_location(
        "classify_pr_labels", ROOT / ".github" / "scripts" / "classify_pr_labels.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    # Standard CPU write task with optional `--opt gpu=1` mention in runtime/generate.py must NOT trigger `gpu`
    assert mod.classify_pr_labels(
        [
            {"filename": "tasks/lora-merge-wsp/task.yaml", "status": "added"},
            {"filename": "tasks/lora-merge-wsp/generate.py", "status": "added"},
            {"filename": "tasks/lora-merge-wsp/README.md", "status": "added"},
            {"filename": "QUALITY.md", "status": "modified"},
            {"filename": "wspnest/__main__.py", "status": "modified"},
        ],
        title="task(lora-merge-wsp): closed-form LoRA merging",
        head_ref="task/lora-merge-wsp",
        task_cards={
            "lora-merge-wsp": (
                "id: lora-merge-wsp\nkind: write\nauto: false\n"
                "runtime: >\n  Harbor, CPU only by default (or --opt gpu=1 for CUDA GPU evals), internet off.\n"
                "metric:\n  bounded: true\n"
            )
        },
        task_generators={
            "lora-merge-wsp": (
                "# Never set allow_internet = true\n"
                "allow_internet = false\n"
                "gpu_block = 'gpus = 1\\n' if use_gpu else ''\n"
            )
        },
    ) == ["task", "task:write"]

    # Unbounded + internet-enabled + explicit GPU + auto-WSP read task
    assert mod.classify_pr_labels(
        [
            {"filename": "tasks/open-rl-wsp/task.yaml", "status": "added"},
            {"filename": "tasks/open-rl-wsp/generate.py", "status": "added"},
        ],
        title="task(open-rl-wsp): open-ended auto-WSP reading",
        head_ref="task/open-rl-wsp",
        task_cards={
            "open-rl-wsp": (
                "id: open-rl-wsp\nkind: read\nauto: true\nallow_internet: true\ngpu: true\n"
                "metric:\n  name: return\n  bounded: false\n"
            )
        },
        task_generators={"open-rl-wsp": "gpus = 1\nallow_internet = true\n"},
    ) == ["auto-wsp", "gpu", "internet", "task", "task:read", "unbounded"]

    # Localize CPU-only task (no false GPU tag)
    assert mod.classify_pr_labels(
        [{"filename": "tasks/ocr-ctc-wsp/task.yaml", "status": "added"}],
        title="task(ocr-ctc-wsp): filter localization (CPU-only)",
        head_ref="task/ocr-ctc-wsp",
        task_cards={"ocr-ctc-wsp": "id: ocr-ctc-wsp\nkind: localize\nauto: false\nruntime: CPU-only container\n"},
    ) == ["task", "task:localize"]

    # Infra PR that also updates docs -> single `infra` tag (no duplicate `docs` noise)
    assert mod.classify_pr_labels(
        [
            {"filename": ".github/workflows/static-checks.yml", "status": "modified"},
            {"filename": "wspnest/__main__.py", "status": "modified"},
            {"filename": "README.md", "status": "modified"},
        ],
        title="ci(static-checks): speed up deps",
        head_ref="ci/static-checks",
    ) == ["infra"]

    # Temporary [DO NOT MERGE] demo PR -> infra only (never pollutes `task`)
    assert mod.classify_pr_labels(
        [
            {"filename": "tasks/ci-demo-wsp/task.yaml", "status": "added"},
            {"filename": ".github/workflows/demo-e2e-simulation.yml", "status": "added"},
        ],
        title="[DO NOT MERGE] ci(demo): end-to-end verification",
        head_ref="demo/ci-e2e-walkthrough",
    ) == ["infra"]

    # Pure docs PR -> docs
    assert mod.classify_pr_labels(
        [{"filename": "docs/TASK_CONTRACT.md", "status": "added"}],
        title="docs: draft task contract",
        head_ref="docs/task-contract",
    ) == ["docs"]

