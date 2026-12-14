<!-- Open every new PR as a **Draft PR** first (`Create draft pull request`). Keep it in Draft until `Static Checks & Tests` passes and local checks are complete, then click **Ready for review** to auto-assign 3 reviewers and enable the 2-approval gate. -->
<!-- Write a short imperative first sentence describing what this PR does and why. -->

## Summary

<!-- Explain in 2–4 plain sentences what changed and why. -->

## What changed

- <!-- Key file or behavior change -->

## Measurements (task PRs only)

<!-- Include sample size, weak baseline (x_floor), strong classical baseline (x_ref, note uses_gradients), and any pilot results. Delete this section for non-task PRs. -->

| Method | Role | Score | Notes |
|---|---|---:|---|
| | | | |

## Verification

<!-- Exact local commands run and observed results (e.g. `uv run wspnest lint`, `uv run wspnest nop <task>`, `uv run wspnest oracle <task>`, `uv run wspnest baselines <task> --run`, `pytest -q tests/`). -->

- [ ] `uv run wspnest lint` (or `python ci_checks/run_static_checks.py`) passes
- [ ] `pytest -q tests/` passes
- [ ] Task PRs only: `quality.json` and `REVIEW.md` are up to date, prompts state rules neutrally (no CoT/transcript monitoring warnings), and weights use safe formats (`safetensors`, `.npz`, `.json`; no `.pkl`/pickle)
