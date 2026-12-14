"""Unit tests for .github/reviewers.yml and .github/workflows/auto-assign-reviewers.yml."""
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent.parent


def test_reviewers_config_valid():
    cfg = yaml.safe_load((ROOT / ".github" / "reviewers.yml").read_text(encoding="utf-8"))
    assert isinstance(cfg, dict) and isinstance(cfg.get("reviewers"), list)
    assert cfg.get("max_reviewers") == 3
    assert cfg.get("required_approvals") == 2
    reviewers = cfg["reviewers"]
    assert set(reviewers) == {"atharva-naik", "deadsmash07", "vgtomahawk", "nightingal3"}
    assert len(reviewers) == len(set(reviewers))


def test_review_approval_gate_workflow_valid():
    wf = yaml.safe_load((ROOT / ".github" / "workflows" / "review-approval-gate.yml").read_text(encoding="utf-8"))
    on_block = wf.get("on") or wf.get(True)
    assert {"opened", "ready_for_review", "reopened", "synchronize"} <= set(on_block["pull_request_target"]["types"])
    assert {"submitted", "edited", "dismissed"} <= set(on_block["pull_request_review"]["types"])
    job = wf["jobs"]["require-approvals"]
    checkout_step = job["steps"][0]
    assert "base.ref" in str(checkout_step.get("with", {}).get("ref", ""))
    script_text = str(job["steps"][1].get("with", {}).get("script", ""))
    assert "required_approvals" in script_text and "APPROVED" in script_text


def test_auto_assign_workflow_valid():
    wf = yaml.safe_load((ROOT / ".github" / "workflows" / "auto-assign-reviewers.yml").read_text(encoding="utf-8"))
    on_block = wf.get("on") or wf.get(True)
    # Must use pull_request_target so external fork PRs get write permissions and run without approval
    pr_types = set(on_block["pull_request_target"]["types"])
    assert {"opened", "ready_for_review", "reopened"} <= pr_types
    assert "workflow_dispatch" in on_block
    job = wf["jobs"]["assign-reviewers"]
    assert "draft == false" in str(job["if"])
    assert wf["permissions"]["pull-requests"] == "write"
    # Must only check out the trusted base ref, never PR head code
    checkout_step = job["steps"][0]
    assert "base.ref" in str(checkout_step.get("with", {}).get("ref", ""))
    # Must enforce max_reviewers cap and not filter via repos.listCollaborators
    script_text = str(job["steps"][1].get("with", {}).get("script", ""))
    assert "listCollaborators" not in script_text
    assert "max_reviewers" in script_text and "maxReviewers" in script_text
