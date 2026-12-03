# WSPNest Task Contract

## Repository Layout (`tasks/<task-id>/`)
```text
tasks/<task-id>/
├── task.yaml           # Required: conforms to schemas/task.schema.json
├── generate.py         # Required: generate(out, **opts) -> int; optional generate_train
├── selfcheck.py        # Optional (required for GPU tasks): selfcheck(**opts) -> dict
├── quality.json        # Required: committed passing output of `wspnest check <task-id>`
├── verifier/score.py   # Hidden verifier bundled into generated Harbor tests/score.py
├── lib/                # Internal task helper modules (taskdata, baselines, solvers, interp_tools)
└── data/               # Frozen manifests, summary baselines, compact checkpoints (< 5 MiB)
```

## Generated Harbor Episode Layout
Each directory written by `generate(out, **opts)` must match standard Harbor structure:
```text
<task-id>-<episode>/
├── task.toml           # schema_version = "1.2", allow_internet = false, timeouts, tags
├── instruction.md      # Clear task specification (+ canary header on test split)
├── environment/
│   ├── Dockerfile      # Pinned base image & HF revision; bakes model/unlabeled calibration
│   └── ...             # Unlabeled calibration files (and optional interp_tools.py)
├── solution/           # Test split ONLY; never emitted by generate_train
│   └── solve.sh        # Reproduces reference score through verifier
└── tests/
    ├── test.sh         # Creates /logs/verifier and guarantees reward.txt fallback
    ├── score.py        # Self-contained verifier (verifies SHA-256 of base assets)
    └── items.json      # Hidden evaluation items (+ canary on test split)
```
