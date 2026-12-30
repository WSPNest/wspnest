# CLAUDE.md

See [AGENTS.md](AGENTS.md) for WSPNest repository conventions, task directory layout, canary rules, and agent skills under `skills/`.

Before you open or update a pull request:

1. Run `uv run wspnest lint` (or `python -m wspnest validate`) and confirm all checks pass.
2. Run `pytest -q tests/` and confirm all unit tests pass.
3. Run `python scripts/validate_skills.py` if you changed any file under `skills/`.
4. Open new pull requests as drafts first and keep each pull request focused on one task or infrastructure change.
