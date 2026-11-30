# WSPNest Task Review Checklist

## 1. Card, Pinning & Attribution
- [ ] `task.yaml` passes `schemas/task.schema.json` via `python -m wspnest validate`.
- [ ] `test.pinned` includes a full 40-character model/dataset/upstream commit hash.
- [ ] `credit.authors`, `credit.adapted_by`, and `license` fields are accurate; non-redistributable weights are downloaded at image build time (`license.redistributed: false`).
- [ ] `quality.json` is committed and has `"pass": true`.

## 2. Harbor Output Hygiene
- [ ] `generate(out, **opts)` writes valid Harbor episode folders (`task.toml`, `instruction.md`, `environment/Dockerfile`, `tests/test.sh`, `tests/score.py`, `solution/solve.sh`).
- [ ] `task.toml` sets `allow_internet = false` for agent tasks and reasonable timeouts/resources.
- [ ] `environment/Dockerfile` uses a pinned base image tag (never `:latest`) and pinned HF revisions.
- [ ] `tests/test.sh` creates `/logs/verifier` and writes `reward.txt` even on verifier error (`|| echo 0 > /logs/verifier/reward.txt`).

## 3. Canary & Held-Out Disjointness
- [ ] Suite canary from `CANARY` is present in `task.yaml` and every generated test-split `instruction.md` and `tests/` file.
- [ ] `generate_train` outputs contain **zero** occurrences of the canary and **no** `solution/` directory.
- [ ] Unit tests assert disjointness between train, calibration, hidden test, and collateral guard sets.
- [ ] Zero answer keys or hidden test items appear in `instruction.md` or `environment/`.

## 4. Difficulty, Headroom & Measurement
- [ ] Write and localize tasks include a random-edit baseline and a no-op baseline.
- [ ] No non-oracle baseline reaches `>= 0.9` of max score (non-saturated frontier headroom).
- [ ] Write tasks gate collateral damage (e.g., neutral-text KL, GK retention, or unchanged-regime rollout MSE) and report behavioral metrics.
- [ ] Unit tests run fast on CPU without requiring multi-GB weight downloads.
