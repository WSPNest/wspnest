<!-- Open new pull requests as drafts first. See CONTRIBUTING.md for title conventions and workflow steps. -->

## Summary

<!-- Describe what this pull request changes and why. Link any related issue, PR, or task README. -->

## Task design & source of inspiration (task PRs only)

<!-- Delete all task-only sections below for non-task PRs.
- Source of inspiration: Link the paper, post, or benchmark that inspired this task, or write N/A if original.
- Weight-space angle: Explain why solving this task requires reading or editing raw weights rather than ordinary prompting.
- Distinctness: Explain how this task differs from existing tasks in tasks/ and open task PRs. -->

## Reward & side-effect design (task PRs only)

<!-- State the exact metric, normalization anchors (bounded Eq. 1 or unbounded sigmoid), and side-effect retention check (or explain why side_effects: none applies). Link tasks/<id>/verifier/score.py. -->

## Scores & validation (task PRs only)

<!-- Replace the example rows with your real measurements. You can adjust the table columns to fit your task. Separate local checks, /nop, /oracle, /baselines, and any frontier pilot runs, and mark unrun checks explicitly (for example, "pending /eval"). -->

| Method | Role | Uses gradients | Score | Retention | Notes |
|---|---|---|---:|---:|---|
| No-op or random (`x_floor`) | Weak baseline | No | | | |
| Strong baseline (`x_ref`) | Literature or classical | Yes or No | | | |
| Oracle (`solution/`) | Reference (if bounded) | No | | | |
| Frontier pilot (optional) | Agent trial | No | | | |

<!-- List the commands and checks run on this revision (for example, `uv run wspnest lint`, `/nop`, `/oracle`, `/baselines`, `python3 ci_checks/task_quality.py --local <task>`). -->

## Known shortcuts & appeals (optional)

<!-- Note any potential shortcuts or hackability checks you ran. If you disagree with a Task Quality Check WARN or FAIL, write your rebuttal here and comment `/review`, or comment `/appeal <criterion_id> <reason>` on the PR for a non-author maintainer waiver. -->
