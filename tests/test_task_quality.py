"""Unit tests for the advisory pre-trial task quality review workflow."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest
from unittest import mock

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ci_checks"))
import task_quality as tq  # noqa: E402


class TaskQualityTests(unittest.TestCase):
    def test_rubrics_load_with_expected_criteria(self):
        pre = tq.load_rubric(tq.PRE_TRIAL_RUBRIC)
        expected = [
            "wsp_scope",
            "distinctness",
            "spec_and_verifier_alignment",
            "prompt_hygiene",
            "anti_cheat_and_isolation",
            "holdout_and_transfer",
            "baselines_and_headroom",
            "side_effects_and_shortcuts",
            "feasibility_and_reproducibility",
        ]
        self.assertEqual(list(pre.keys()), expected)

        reeval = tq.load_rubric(tq.REEVAL_RUBRIC)
        self.assertEqual(list(reeval.keys()), ["replay", "integrity", "headroom", "disposition"])

    def test_workflow_skips_drafts_and_never_checks_out_pr_code(self):
        wf_path = ROOT / ".github" / "workflows" / "task-quality.yml"
        text = wf_path.read_text(encoding="utf-8")
        wf = yaml.safe_load(text)
        self.assertIn("pull_request_target", wf[True])
        self.assertIn("workflow_dispatch", wf[True])
        self.assertIn("schedule", wf[True])
        self.assertIn("github.event.pull_request.draft == false", text)
        self.assertIn("ref: ${{ github.event.repository.default_branch }}", text)
        self.assertNotIn("github.event.pull_request.head", text)
        self.assertFalse((ROOT / ".github" / "workflows" / "rubric-pilot.yml").exists())

    def test_parse_and_verify_handles_fences_and_unverified_quotes_gracefully(self):
        rubric = tq.load_rubric(tq.PRE_TRIAL_RUBRIC)
        evidence = "task.yaml: id: demo-task\ninstruction.md: Edit row 0 in closed form without gradients.\n"
        fenced = "```json\n" + json.dumps([
            {
                "id": "wsp_scope",
                "verdict": "PASS",
                "reason": "Requires closed-form weight editing.",
                "quote": "Edit row 0 in closed form",
            },
            {
                "id": "prompt_hygiene",
                "verdict": "FAIL",
                "reason": "Fabricated quote should downgrade cleanly to WARN.",
                "quote": "this quote does not exist anywhere in evidence",
            },
        ]) + "\n```"

        parsed = tq.parse_and_verify_rows(fenced, rubric, evidence)
        self.assertEqual(parsed["wsp_scope"][0], "PASS")
        self.assertEqual(parsed["prompt_hygiene"][0], "WARN")
        self.assertIn("[unverified citation]", parsed["prompt_hygiene"][1])
        # Omitted criteria become WARN rather than crashing the workflow.
        self.assertEqual(parsed["distinctness"][0], "WARN")

    def test_detect_changed_tasks_ignores_templates_and_non_tasks(self):
        files = [
            {"filename": "README.md"},
            {"filename": "tasks/_template/task.yaml"},
            {"filename": "tasks/lora-merge-wsp/generate.py"},
            {"filename": "tasks/lora-merge-wsp/verifier/score.py"},
            {"filename": "tasks/jepa-physics-wsp/task.yaml"},
        ]
        self.assertEqual(tq.detect_changed_tasks(files), ["jepa-physics-wsp", "lora-merge-wsp"])

    def test_parse_review_command_and_model_resolution(self):
        self.assertEqual(tq.parse_review_command("/review"), (True, None))
        self.assertEqual(tq.parse_review_command("/review opus"), (True, "opus"))
        self.assertEqual(tq.parse_review_command("looks good"), (False, None))
        self.assertEqual(tq.resolve_judge_model("sonnet"), "claude-sonnet-5-5")
        self.assertEqual(tq.resolve_judge_model("opus"), "claude-opus-5-5")
        self.assertEqual(tq.resolve_judge_model("anthropic/claude-sonnet-5-5"), "claude-sonnet-5-5")

    def test_render_review_comment_is_advisory_and_sanitizes_markdown(self):
        reports = [{
            "task": "demo-task",
            "files": ["task.yaml", "generate.py"],
            "results": {
                "wsp_scope": ("PASS", "Solid weight-space problem."),
                "prompt_hygiene": ("WARN", "Mentions @author | `score`."),
                "baselines_and_headroom": ("FAIL", "Missing random-edit control."),
            },
        }]
        md, totals = tq.render_review_comment(reports, sha="abcdef1234567", model="claude-sonnet-5-5")
        self.assertEqual(totals, {"PASS": 1, "WARN": 1, "FAIL": 1})
        self.assertIn(tq.COMMENT_MARKER, md)
        self.assertIn("<!-- wspnest-sha:abcdef1 -->", md)
        self.assertIn("(Advisory)", md)
        self.assertIn("(at)author / 'score'", md)

    def test_main_skips_draft_pr_without_calling_judge(self):
        event = {
            "pull_request": {"number": 42},
            "repository": {"default_branch": "main"},
        }
        tmp = ROOT / ".tmp_test_event.json"
        tmp.write_text(json.dumps(event), encoding="utf-8")
        try:
            with mock.patch.dict(tq.ENV, {
                "GITHUB_EVENT_NAME": "pull_request_target",
                "GITHUB_EVENT_PATH": str(tmp),
                "GITHUB_REPOSITORY": "WSPNest/wspnest",
                "GH_TOKEN": "tok",
                "ANTHROPIC_API_KEY": "key",
            }, clear=False), \
            mock.patch.object(tq, "gh_api", return_value={"state": "open", "draft": True, "base": {"ref": "main"}, "head": {"sha": "abc1234"}}), \
            mock.patch.object(tq, "call_judge") as m_judge:
                rc = tq.main()
                self.assertEqual(rc, 0)
                m_judge.assert_not_called()
        finally:
            tmp.unlink(missing_ok=True)

    def test_upsert_sticky_comment_updates_same_sha_and_minimizes_old(self):
        comments = [
            {"id": 10, "node_id": "NODE_OLD", "body": f"{tq.COMMENT_MARKER}\n<!-- wspnest-sha:1111111 -->\nold"},
            {"id": 20, "node_id": "NODE_CUR", "body": f"{tq.COMMENT_MARKER}\n<!-- wspnest-sha:2222222 -->\ncur"},
        ]
        with mock.patch.object(tq, "gh_pages", return_value=comments), \
             mock.patch.object(tq, "gh_graphql") as m_gql, \
             mock.patch.object(tq, "gh_api") as m_api:
            tq.upsert_sticky_comment(99, "2222222abcdef", f"{tq.COMMENT_MARKER}\n<!-- wspnest-sha:2222222 -->\nnew")
            m_gql.assert_called_once()
            self.assertEqual(m_gql.call_args[0][1], {"id": "NODE_OLD"})
            m_api.assert_called_once_with(
                "issues/comments/20",
                payload={"body": f"{tq.COMMENT_MARKER}\n<!-- wspnest-sha:2222222 -->\nnew"},
                method="PATCH",
            )

    def test_existing_tasks_catalog_and_local_snapshot_include_other_tasks_and_open_prs(self):
        with mock.patch.dict(tq.ENV, {"GH_TOKEN": "tok", "GITHUB_REPOSITORY": "WSPNest/wspnest"}, clear=False), \
             mock.patch.object(tq, "gh_pages", return_value=[
                 {"number": 10, "title": "task(hopper-sensor-dropout): port Hopper", "head": {"ref": "task/hopper"}},
                 {"number": 99, "title": "task(self-pr): current PR", "head": {"ref": "task/self"}},
                 {"number": 25, "title": "ci(reviewers): assign 3 reviewers", "head": {"ref": "fix/rev"}},
             ]):
            cat = tq.build_existing_tasks_catalog(
                exclude_task="wsp-gym",
                current_pr_number=99,
                include_open_prs=True,
            )
        self.assertIn("`logit-lens-4way`", cat)
        self.assertNotIn("`wsp-gym`", cat)
        self.assertIn("PR #10: task(hopper-sensor-dropout)", cat)
        self.assertNotIn("PR #99", cat)
        self.assertNotIn("PR #25", cat)

        snap = tq.build_local_snapshot("logit-lens-4way")
        self.assertIn("task.yaml", snap["files"])
        self.assertIn("Existing WSPNest Tasks & Open Task PRs", snap["evidence"])
        self.assertIn("`wsp-gym`", snap["evidence"])
        self.assertEqual(tq.main(["--local", "logit-lens-4way", "--dry-run"]), 0)

    def test_same_repo_author_can_run_review_on_draft_pr_with_default_model(self):
        event = {
            "issue": {"number": 55, "pull_request": {}},
            "comment": {"body": "/review opus", "user": {"login": "taskauthor"}},
            "repository": {"default_branch": "main"},
        }
        pr_data = {
            "number": 55,
            "state": "open",
            "draft": True,
            "user": {"login": "taskauthor"},
            "base": {"ref": "main", "repo": {"full_name": "WSPNest/wspnest"}},
            "head": {"sha": "abc1234567", "repo": {"full_name": "WSPNest/wspnest"}},
            "body": "## Summary\nTest task",
        }
        tmp = ROOT / ".tmp_test_author_event.json"
        tmp.write_text(json.dumps(event), encoding="utf-8")
        try:
            with mock.patch.dict(tq.ENV, {
                "GITHUB_EVENT_NAME": "issue_comment",
                "GITHUB_EVENT_PATH": str(tmp),
                "GITHUB_REPOSITORY": "WSPNest/wspnest",
                "GH_TOKEN": "tok",
                "ANTHROPIC_API_KEY": "key",
                "JUDGE_MODEL": "claude-sonnet-5-5",
            }, clear=False), \
            mock.patch.object(tq, "load_reviewers", return_value={"atharva-naik"}), \
            mock.patch.object(tq, "gh_api", return_value=pr_data), \
            mock.patch.object(tq, "gh_pages", return_value=[{"filename": "tasks/demo/task.yaml"}]), \
            mock.patch.object(tq, "build_snapshot", return_value={"task": "demo", "files": ["task.yaml"], "evidence": "ev"}), \
            mock.patch.object(tq, "call_judge", return_value={"wsp_scope": ("PASS", "ok")}) as m_judge, \
            mock.patch.object(tq, "upsert_sticky_comment") as m_post, \
            mock.patch.object(tq, "post_status"):
                rc = tq.main()
                self.assertEqual(rc, 0)
                # Non-maintainer author is clamped to default Sonnet even if they wrote `/review opus`
                self.assertEqual(m_judge.call_args[0][2], "claude-sonnet-5-5")
                m_post.assert_called_once()

            # Fork author cannot trigger repo-secret /review comment (must use --local or Ready PR)
            fork_pr = {**pr_data, "head": {"sha": "abc1234567", "repo": {"full_name": "external/wspnest"}}}
            with mock.patch.dict(tq.ENV, {
                "GITHUB_EVENT_NAME": "issue_comment",
                "GITHUB_EVENT_PATH": str(tmp),
                "GITHUB_REPOSITORY": "WSPNest/wspnest",
                "GH_TOKEN": "tok",
                "ANTHROPIC_API_KEY": "key",
            }, clear=False), \
            mock.patch.object(tq, "load_reviewers", return_value={"atharva-naik"}), \
            mock.patch.object(tq, "gh_api", return_value=fork_pr), \
            mock.patch.object(tq, "call_judge") as m_judge_fork:
                rc = tq.main()
                self.assertEqual(rc, 0)
                m_judge_fork.assert_not_called()
        finally:
            tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
