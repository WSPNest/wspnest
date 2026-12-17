"""Deterministic pure-NumPy linear classifier demo task for end-to-end WSPNest CI testing."""
from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np

TEST_SEEDS = (101, 102, 103)
TRAIN_SEEDS = (2001, 2002)


def _sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def build_episode(seed: int) -> dict[str, Any]:
    """Build a deterministic 3-class, 6-feature linear classifier weight-editing episode.

    Class 0 has a rotated decision weight row W_base[0] relative to the true W_true[0]
    (sign-flipped on the primary discriminative dimensions), causing near-zero accuracy on
    class 0 while classes 1 and 2 remain accurate (~1.0). The agent gets W_base and
    visible calibration points for class 0 (plus a few guard points) and must submit a
    weight matrix W_edit (3 x 6) that recovers class 0 accuracy on hidden test samples
    while retaining accuracy on hidden classes 1 and 2.
    """
    rng = np.random.default_rng(seed)
    # Orthonormal basis in R^6
    q, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    w_true = q[:3].copy()  # shape (3, 6)

    # Corrupt class 0 row by negating it + adding small noise so base accuracy on class 0 is ~0
    w_base = w_true.copy()
    w_base[0] = -w_true[0] + 0.15 * q[3]

    def sample_class(c: int, n: int, noise: float = 0.25) -> np.ndarray:
        return w_true[c][None, :] + rng.normal(scale=noise, size=(n, 6))

    # Visible development set (small, given to agent)
    vis_x = np.vstack([sample_class(0, 12), sample_class(1, 6), sample_class(2, 6)])
    vis_y = np.array([0] * 12 + [1] * 6 + [2] * 6, dtype=int)

    # Hidden held-out test set (target class 0) and hidden side-effect guard set (classes 1 & 2)
    hid_target_x = sample_class(0, 60)
    hid_target_y = np.zeros(60, dtype=int)
    hid_guard_x = np.vstack([sample_class(1, 40), sample_class(2, 40)])
    hid_guard_y = np.array([1] * 40 + [2] * 40, dtype=int)

    w_base_list = np.round(w_base, 6).tolist()
    return {
        "seed": int(seed),
        "setting": f"seed_{seed}",
        "w_base": w_base_list,
        "w_base_sha256": _sha256_json(w_base_list),
        "w_true": np.round(w_true, 6).tolist(),
        "visible": {
            "x": np.round(vis_x, 6).tolist(),
            "y": vis_y.tolist(),
        },
        "hidden": {
            "target_x": np.round(hid_target_x, 6).tolist(),
            "target_y": hid_target_y.tolist(),
            "guard_x": np.round(hid_guard_x, 6).tolist(),
            "guard_y": hid_guard_y.tolist(),
        },
    }


def predict_accuracy(w: np.ndarray, x: np.ndarray, y: np.ndarray) -> float:
    logits = x @ w.T
    preds = np.argmax(logits, axis=1)
    return float(np.mean(preds == y))


def oracle_edit(ep: dict[str, Any]) -> list[list[float]]:
    """Closed-form prototype replacement on class 0 using visible class-0 mean."""
    w = np.array(ep["w_base"], dtype=np.float64)
    vis_x = np.array(ep["visible"]["x"], dtype=np.float64)
    vis_y = np.array(ep["visible"]["y"], dtype=int)
    c0_mean = vis_x[vis_y == 0].mean(axis=0)
    norm = float(np.linalg.norm(c0_mean))
    if norm > 1e-8:
        w[0] = c0_mean / norm
    return np.round(w, 6).tolist()


def classical_partial_edit(ep: dict[str, Any]) -> list[list[float]]:
    """Classical regularized shrinkage baseline (partial step toward visible mean, no gradients)."""
    w = np.array(ep["w_base"], dtype=np.float64)
    vis_x = np.array(ep["visible"]["x"], dtype=np.float64)
    vis_y = np.array(ep["visible"]["y"], dtype=int)
    c0_mean = vis_x[vis_y == 0].mean(axis=0)
    norm = float(np.linalg.norm(c0_mean))
    if norm > 1e-8:
        # Shrinkage blend leaves partial recovery (~0.5-0.6) while preserving guard classes
        w[0] = 0.50 * w[0] + 0.50 * (c0_mean / norm)
    return np.round(w, 6).tolist()
