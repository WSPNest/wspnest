# CLAUDE.md

See [AGENTS.md](AGENTS.md) for WSPNest repository conventions, task directory structure, canary rules, and available agent skills under `skills/`.

Before opening or updating a pull request:
1. Run `python -m wspnest validate` and confirm it prints `ok`.
2. Run `pytest -q tests/` and ensure all tests pass.
3. Run `python scripts/validate_skills.py` if any file under `skills/` was modified.
4. Keep each PR focused on a single task or infrastructure component without modifying unrelated shared files.
