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
        self.assertIn("pull_request", wf[True])
        self.assertNotIn("pull_request_target", wf[True])
        self.assertIn("workflow_dispatch", wf[True])
        self.assertIn("schedule", wf[True])
        self.assertEqual(wf["jobs"]["review"]["permissions"]["pull-requests"], "write")
        self.assertIn("github.event.pull_request.draft == false", text)
        self.assertIn("startsWith(github.event.comment.body, '/appeal')", text)
        self.assertIn("startsWith(github.event.comment.body, '/waive')", text)
        self.assertIn("startsWith(github.event.comment.body, '/unwaive')", text)
        self.assertIn("WSPNEST_QUALITY_ENFORCE", text)
        self.assertIn("ref: ${{ github.event.repository.default_branch }}", text)
        self.assertNotIn("ref: ${{ github.event.pull_request.head", text)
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

    def test_render_review_comment_is_blocking_by_default_and_sanitizes_markdown(self):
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
        self.assertEqual(totals, {"PASS": 1, "WAIVED": 0, "WARN": 1, "FAIL": 1})
        self.assertIn(tq.COMMENT_MARKER, md)
        self.assertIn("<!-- wspnest-sha:abcdef1 -->", md)
        self.assertIn("### `/review` Task Quality Check", md)
        self.assertNotIn("·", md)
        self.assertNotIn("(Advisory)", md)
        self.assertIn("(at)author / 'score'", md)
        # Advisory mode opt-in still renders cleanly
        md_adv, _ = tq.render_review_comment(reports, sha="abcdef1234567", model="claude-sonnet-5-5", enforce_mode="advisory")
        self.assertIn("### `/review` Task Quality Check (Advisory)", md_adv)
        # Default compute_status is blocking (failure on unwaived FAIL)
        state, _ = tq.compute_status(totals)
        self.assertEqual(state, "failure")
        # Word-boundary truncation avoids mid-word chops
        long_txt = "word " * 80
        san = tq.sanitize_cell_text(long_txt, max_len=40)
        self.assertTrue(san.endswith("..."))
        self.assertLessEqual(len(san), 40)
        # Bot-embedded state decodes cleanly for matching SHA and rejects mismatched SHA.
        state_obj = tq.decode_review_state(md, "abcdef1234567")
        self.assertIsNotNone(state_obj)
        self.assertIsNone(tq.decode_review_state(md, "9999999abcdef"))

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
        bot_user = {"login": "github-actions[bot]"}
        comments = [
            {"id": 9, "node_id": "NODE_LEGACY", "user": bot_user, "body": "<!-- wspnest-rubric-pilot -->\nold pilot"},
            {"id": 10, "node_id": "NODE_OLD", "user": bot_user, "body": f"{tq.COMMENT_MARKER}\n<!-- wspnest-sha:1111111 -->\nold"},
            {"id": 15, "node_id": "NODE_SPOOF", "user": {"login": "randomuser"}, "body": f"{tq.COMMENT_MARKER}\n<!-- wspnest-sha:2222222 -->\nspoof"},
            {"id": 20, "node_id": "NODE_CUR", "user": bot_user, "body": f"{tq.COMMENT_MARKER}\n<!-- wspnest-sha:2222222 -->\ncur"},
        ]
        with mock.patch.object(tq, "gh_pages", return_value=comments), \
             mock.patch.object(tq, "gh_graphql") as m_gql, \
             mock.patch.object(tq, "gh_api") as m_api:
            tq.upsert_sticky_comment(99, "2222222abcdef", f"{tq.COMMENT_MARKER}\n<!-- wspnest-sha:2222222 -->\nnew")
            self.assertEqual(m_gql.call_count, 2)
            self.assertEqual([c[0][1] for c in m_gql.call_args_list], [{"id": "NODE_LEGACY"}, {"id": "NODE_OLD"}])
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
        self.assertIn("Computed Task Contract & Anchor Metrics", snap["evidence"])
        self.assertIn("x_floor=", snap["evidence"])
        self.assertIn("anchor_gap(x_ref-x_floor)=", snap["evidence"])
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
            mock.patch.object(tq, "gh_pages", side_effect=[[{"filename": "tasks/demo/task.yaml"}], [], []]), \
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

    def test_parse_appeal_waive_unwaive_and_url_defanging(self):
        self.assertEqual(
            tq.parse_quality_command("/appeal baselines_and_headroom No literature baseline exists."),
            ("appeal", {"task": None, "criterion": "baselines_and_headroom", "reason": "No literature baseline exists."}),
        )
        self.assertEqual(
            tq.parse_quality_command("/waive task=my-task prompt_hygiene False positive on path requirement"),
            ("waive", {"task": "my-task", "criterion": "prompt_hygiene", "reason": "False positive on path requirement"}),
        )
        self.assertEqual(
            tq.parse_quality_command("/waive prompt_hygiene task=my-task Confirmed task-shaped constraint"),
            ("waive", {"task": "my-task", "criterion": "prompt_hygiene", "reason": "Confirmed task-shaped constraint"}),
        )
        self.assertEqual(
            tq.parse_quality_command("/unwaive prompt_hygiene"),
            ("unwaive", {"task": None, "criterion": "prompt_hygiene", "reason": ""}),
        )
        self.assertIn("https[:]//evil.example/x", tq.sanitize_cell_text("Click https://evil.example/x now"))

    def test_appeal_waive_unwaive_end_to_end_and_blocking_toggle(self):
        sha = "abcdef1234567890"
        rubric = tq.load_rubric(tq.PRE_TRIAL_RUBRIC)
        reports = [{
            "task": "demo-task",
            "files": ["task.yaml", "verifier/score.py"],
            "results": {
                "wsp_scope": ("PASS", "Solid weight-space task."),
                "baselines_and_headroom": ("FAIL", "Missing classical literature baseline."),
            },
        }]
        initial_md, init_totals = tq.render_review_comment(
            reports, sha=sha, model="claude-sonnet-5-5", enforce_mode="blocking"
        )
        self.assertEqual(tq.compute_status(init_totals, "blocking")[0], "failure")
        self.assertEqual(tq.compute_status(init_totals, "advisory")[0], "success")

        # Anti-spoofing: a non-bot user comment with forged state must be ignored.
        spoof_only = [{"id": 1, "user": {"login": "attacker"}, "body": initial_md}]
        self.assertIsNone(tq.load_cached_review_state(spoof_only, sha))

        bot_comments = [{"id": 50, "node_id": "N50", "user": {"login": "github-actions[bot]"}, "body": initial_md}]
        pr = {"number": 77, "state": "open", "user": {"login": "taskauthor"}, "head": {"sha": sha}}
        reviewers = {"atharva-naik", "vgtomahawk", "taskauthor"}

        # 1. Author can /appeal (even without API key): updates sticky table + pings non-author reviewers, zero LLM calls.
        with mock.patch.object(tq, "gh_pages", return_value=bot_comments), \
             mock.patch.object(tq, "gh_api") as m_api, \
             mock.patch.object(tq, "call_judge") as m_judge:
            rc = tq.handle_appeal_or_waiver(
                "appeal",
                {"task": None, "criterion": "baselines_and_headroom", "reason": "Novel setting; heuristic control is strongest known."},
                pr_number=77, pr=pr, sha=sha, task_ids=["demo-task"],
                actor="taskauthor", reviewers=reviewers, rubric=rubric, enforce_mode="blocking",
            )
            self.assertEqual(rc, 0)
            m_judge.assert_not_called()
            # One PATCH to update sticky table with appeal marker + one POST to ping non-author reviewers
            self.assertEqual(m_api.call_count, 2)
            patched_body = m_api.call_args_list[0].kwargs["payload"]["body"]
            ping_body = m_api.call_args_list[1].kwargs["payload"]["body"]
            self.assertIn("(Appealed)", patched_body)
            self.assertIn(f"<!-- wspnest-sha:{sha[:7]} -->", ping_body)
            self.assertIn("@atharva-naik", ping_body)
            self.assertIn("@vgtomahawk", ping_body)
            self.assertNotIn("@taskauthor", ping_body)

        # 2. Author CANNOT self-waive even if listed in reviewers.yml.
        with mock.patch.object(tq, "gh_api") as m_self:
            tq.handle_appeal_or_waiver(
                "waive",
                {"task": None, "criterion": "baselines_and_headroom", "reason": "self approve"},
                pr_number=77, pr=pr, sha=sha, task_ids=["demo-task"],
                actor="taskauthor", reviewers=reviewers, rubric=rubric, enforce_mode="blocking",
            )
            self.assertIn("non-author reviewer", m_self.call_args.kwargs["payload"]["body"])

        # 3. Non-author reviewer /waive flips blocking status from failure -> success with zero LLM calls!
        with mock.patch.object(tq, "gh_pages", return_value=bot_comments), \
             mock.patch.object(tq, "gh_api") as m_waive_api, \
             mock.patch.object(tq, "post_status") as m_status, \
             mock.patch.object(tq, "call_judge") as m_judge:
            tq.handle_appeal_or_waiver(
                "waive",
                {"task": None, "criterion": "baselines_and_headroom", "reason": "Heuristic control verified fair."},
                pr_number=77, pr=pr, sha=sha, task_ids=["demo-task"],
                actor="atharva-naik", reviewers=reviewers, rubric=rubric, enforce_mode="blocking",
            )
            m_judge.assert_not_called()
            waived_body = m_waive_api.call_args.kwargs["payload"]["body"]
            self.assertIn("✅ Waived", waived_body)
            self.assertIn("Waived by `atharva-naik`", waived_body)
            m_status.assert_called_once()
            self.assertEqual(m_status.call_args[0][1], "success")

        # 4. Non-author reviewer /unwaive immediately restores failure in blocking mode!
        waived_comments = [{"id": 50, "node_id": "N50", "user": {"login": "github-actions[bot]"}, "body": waived_body}]
        with mock.patch.object(tq, "gh_pages", return_value=waived_comments), \
             mock.patch.object(tq, "gh_api") as m_unwaive_api, \
             mock.patch.object(tq, "post_status") as m_status2:
            tq.handle_appeal_or_waiver(
                "unwaive",
                {"task": None, "criterion": "baselines_and_headroom", "reason": ""},
                pr_number=77, pr=pr, sha=sha, task_ids=["demo-task"],
                actor="vgtomahawk", reviewers=reviewers, rubric=rubric, enforce_mode="blocking",
            )
            restored_body = m_unwaive_api.call_args.kwargs["payload"]["body"]
            self.assertNotIn("✅ Waived", restored_body)
            m_status2.assert_called_once()
            self.assertEqual(m_status2.call_args[0][1], "failure")

    def test_synchronize_skips_when_push_does_not_touch_tasks(self):
        event = {
            "action": "synchronize",
            "before": "1111111",
            "after": "2222222",
            "pull_request": {"number": 88},
            "repository": {"default_branch": "main"},
        }
        pr_data = {"number": 88, "state": "open", "draft": False, "base": {"ref": "main"}, "head": {"sha": "2222222"}}
        tmp = ROOT / ".tmp_test_sync_event.json"
        tmp.write_text(json.dumps(event), encoding="utf-8")
        try:
            with mock.patch.dict(tq.ENV, {
                "GITHUB_EVENT_NAME": "pull_request",
                "GITHUB_EVENT_PATH": str(tmp),
                "GITHUB_REPOSITORY": "WSPNest/wspnest",
                "GH_TOKEN": "tok",
                "ANTHROPIC_API_KEY": "key",
            }, clear=False), \
            mock.patch.object(tq, "gh_api", side_effect=[pr_data, {"files": [{"filename": "README.md"}]}]), \
            mock.patch.object(tq, "gh_pages", side_effect=[[{"filename": "tasks/demo/task.yaml"}], []]), \
            mock.patch.object(tq, "call_judge") as m_judge:
                rc = tq.main()
                self.assertEqual(rc, 0)
                m_judge.assert_not_called()

            # Carry-forward on non-task synchronize re-posts the review comment on the new SHA and preserves status
            prev_md, _ = tq.render_review_comment(
                [{"task": "demo", "files": ["task.yaml"], "results": {"wsp_scope": ("PASS", "ok")}}],
                sha="1111111",
                model="claude-sonnet-5-5",
            )
            prev_comments = [{"id": 5, "node_id": "NODE_PREV", "user": {"login": "github-actions[bot]"}, "body": prev_md}]
            with mock.patch.dict(tq.ENV, {
                "GITHUB_EVENT_NAME": "pull_request",
                "GITHUB_EVENT_PATH": str(tmp),
                "GITHUB_REPOSITORY": "WSPNest/wspnest",
                "GH_TOKEN": "tok",
                "ANTHROPIC_API_KEY": "key",
            }, clear=False), \
            mock.patch.object(tq, "gh_api", side_effect=[pr_data, {"files": [{"filename": "README.md"}]}]), \
            mock.patch.object(tq, "gh_pages", side_effect=[[{"filename": "tasks/demo/task.yaml"}], prev_comments]), \
            mock.patch.object(tq, "upsert_sticky_comment") as m_upsert, \
            mock.patch.object(tq, "post_status") as m_carry_status, \
            mock.patch.object(tq, "call_judge") as m_judge_carry:
                rc = tq.main()
                self.assertEqual(rc, 0)
                m_judge_carry.assert_not_called()
                m_upsert.assert_called_once()
                self.assertIn("<!-- wspnest-sha:2222222 -->", m_upsert.call_args[0][2])
                m_carry_status.assert_called_once()

            # Non-task PR marks WSPNest / task quality as success (skipped) so branch protection never deadlocks
            with mock.patch.dict(tq.ENV, {
                "GITHUB_EVENT_NAME": "pull_request",
                "GITHUB_EVENT_PATH": str(tmp),
                "GITHUB_REPOSITORY": "WSPNest/wspnest",
                "GH_TOKEN": "tok",
                "ANTHROPIC_API_KEY": "key",
            }, clear=False), \
            mock.patch.object(tq, "gh_api", return_value=pr_data), \
            mock.patch.object(tq, "gh_pages", return_value=[{"filename": "README.md"}]), \
            mock.patch.object(tq, "post_status") as m_status, \
            mock.patch.object(tq, "call_judge") as m_judge2:
                rc = tq.main()
                self.assertEqual(rc, 0)
                m_judge2.assert_not_called()
                m_status.assert_called_once_with("2222222", "success", "skipped (non-task PR)")
        finally:
            tmp.unlink(missing_ok=True)

    def test_call_judge_supports_structured_tool_use_response(self):
        rubric = tq.load_rubric(tq.PRE_TRIAL_RUBRIC)
        evidence = "task.yaml: id: demo-task\ninstruction.md: Edit row 0 without gradients.\n"
        fake_resp = {
            "stop_reason": "tool_use",
            "content": [{
                "type": "tool_use",
                "name": "submit_review",
                "input": {
                    "verdicts": [{
                        "id": "wsp_scope",
                        "verdict": "PASS",
                        "reason": "Requires direct weight edit.",
                        "quote": "Edit row 0 without gradients",
                    }],
                },
            }],
        }
        with mock.patch.dict(tq.ENV, {"ANTHROPIC_API_KEY": "key"}, clear=False), \
             mock.patch.object(tq, "_http_json", return_value=fake_resp) as m_http:
            res = tq.call_judge(rubric, evidence, "claude-sonnet-5-5")
            self.assertEqual(res["wsp_scope"][0], "PASS")
            sent_payload = m_http.call_args.kwargs["payload"]
            self.assertEqual(sent_payload["tool_choice"], {"type": "tool", "name": "submit_review"})


if __name__ == "__main__":
    unittest.main()
