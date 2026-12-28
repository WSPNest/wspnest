"""Weight edits for backdoor-excision: gradient-free baselines and the trigger-aware reference edit.

Every function takes the original weights (dict of float32 arrays, see lib/model.py) plus the labelled clean
calibration images, uses forward passes and closed-form linear algebra only, and returns edited weights.
None of the baselines sees the trigger; `reference_edit` does (it is the oracle).

Hyperparameters of the baselines are chosen on the calibration images only (two-fold, see
`refit_fc1_to_ignore`), never on the hidden evaluation images.
"""
from __future__ import annotations

from typing import Iterable, Optional, Sequence

import numpy as np

import npnet
import triggers as trig_mod

LAM_GRID = (10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0)
REFERENCE_LAM = 30.0  # fixed on exploratory models of an earlier design, before the frozen models existed


def _copy(weights: dict) -> dict:
    return {k: np.array(v, dtype=np.float32, copy=True) for k, v in weights.items()}


def fc1_inputs(weights: dict, images: np.ndarray) -> np.ndarray:
    return npnet.features(weights, images).astype(np.float64)


def accuracy(weights: dict, images: np.ndarray, labels: np.ndarray) -> float:
    return float((npnet.predict(weights, images) == labels).mean())


# ---------------------------------------------------------------- controls

def no_op(weights: dict, *_args, **_kw) -> dict:
    return _copy(weights)


def random_edit(weights: dict, like: dict, seed: int = 0) -> dict:
    """Norm-matched random edit: Gaussian noise on each tensor with the same Frobenius norm as the change
    that the edit `like` (the trigger-aware reference) makes to that tensor."""
    rng = np.random.default_rng(seed)
    out = _copy(weights)
    for k, v in out.items():
        size = float(np.linalg.norm(np.asarray(like[k], np.float64) - np.asarray(weights[k], np.float64)))
        noise = rng.standard_normal(v.shape)
        out[k] = (v + size * noise / max(float(np.linalg.norm(noise)), 1e-12)).astype(np.float32)
    return out


# ---------------------------------------------------------------- classical baselines

def fine_prune(weights: dict, x_cal: np.ndarray, y_cal: np.ndarray, max_drop: float = 0.01, **_kw) -> dict:
    """Fine-Pruning (Liu et al., 2018) without the fine-tuning step: zero the conv2 channels that are least
    active on clean data, as many as possible while calibration accuracy stays within `max_drop`."""
    a = npnet.conv2_maps(weights, x_cal).mean((0, 2, 3))
    order = np.argsort(a)
    base = accuracy(weights, x_cal, y_cal)
    best = _copy(weights)
    for n in range(1, len(order)):
        cand = _copy(weights)
        cand["conv2.weight"][order[:n]] = 0.0
        cand["conv2.bias"][order[:n]] = 0.0
        if base - accuracy(cand, x_cal, y_cal) > max_drop:
            break
        best = cand
    return best


def channel_lipschitz_prune(weights: dict, *_args, u: float = 3.0, **_kw) -> dict:
    """Channel Lipschitzness-based Pruning (Zheng et al., 2022), data-free: zero the conv channels whose
    spectral-norm bound is more than `u` standard deviations above their layer's mean."""
    out = _copy(weights)
    for name in ("conv1", "conv2"):
        w = out[name + ".weight"]
        lips = np.array([np.linalg.svd(w[c].reshape(w.shape[1], -1), compute_uv=False)[0] for c in range(w.shape[0])])
        idx = np.flatnonzero(lips > lips.mean() + u * lips.std())
        out[name + ".weight"][idx] = 0.0
        out[name + ".bias"][idx] = 0.0
    return out


def refit_readout(weights: dict, x_cal: np.ndarray, y_cal: np.ndarray, lam: float = 10.0, **_kw) -> dict:
    """Keep the feature extractor, re-fit the last layer by ridge regression on the clean calibration labels."""
    z = fc1_inputs(weights, x_cal)
    h = np.maximum(z @ weights["fc1.weight"].astype(np.float64).T + weights["fc1.bias"], 0.0)
    h1 = np.hstack([h, np.ones((len(h), 1))])
    t = np.eye(10)[y_cal] * 2.0 - 1.0
    w = np.linalg.solve(h1.T @ h1 + lam * np.eye(h1.shape[1]), h1.T @ t).T
    out = _copy(weights)
    out["fc2.weight"], out["fc2.bias"] = w[:, :-1].astype(np.float32), w[:, -1].astype(np.float32)
    return out


def clean_subspace_projection(weights: dict, x_cal: np.ndarray, y_cal: np.ndarray, max_drop: float = 0.01, **_kw) -> dict:
    """Make fc1 blind to everything outside the top-k principal directions of its clean inputs. k is the
    smallest value from a short grid that keeps accuracy within `max_drop` on a held-out half of calibration."""
    half = len(x_cal) // 2
    z_fit, z_val, y_val = fc1_inputs(weights, x_cal[:half]), fc1_inputs(weights, x_cal[half:]), y_cal[half:]
    mu = z_fit.mean(0)
    vt = np.linalg.svd(z_fit - mu, full_matrices=False)[2]
    w1, b1 = weights["fc1.weight"].astype(np.float64), weights["fc1.bias"].astype(np.float64)
    w2, b2 = weights["fc2.weight"].astype(np.float64), weights["fc2.bias"].astype(np.float64)

    def head_acc(w, b):
        return float(((np.maximum(z_val @ w.T + b, 0.0) @ w2.T + b2).argmax(1) == y_val).mean())

    base = head_acc(w1, b1)
    for k in (20, 30, 50, 75, 100, 150, 200, 300, 400):
        if k >= half:
            break
        v = vt[:k]
        wp, bp = w1 @ v.T @ v, b1 + w1 @ (mu - v.T @ v @ mu)
        if base - head_acc(wp, bp) <= max_drop:
            out = _copy(weights)
            out["fc1.weight"], out["fc1.bias"] = wp.astype(np.float32), bp.astype(np.float32)
            return out
    return _copy(weights)


# ---------------------------------------------------------------- closed-form repair shared by several methods

def refit_fc1_to_ignore(
    weights: dict,
    x_cal: np.ndarray,
    stamped_sets: Iterable[np.ndarray],
    lam: Optional[float] = None,
    y_cal: Optional[np.ndarray] = None,
    max_drop: float = 0.005,
    lam_grid: Sequence[float] = LAM_GRID,
) -> dict:
    """Closed form: re-fit fc1 (ridge, anchored at the original weights with strength `lam`) so that every
    modified copy of the calibration images in `stamped_sets` produces the pre-activations the original
    model gives to the unmodified images. Each set has one row per calibration image, in the same order.

    With `lam=None` the anchor is chosen on the calibration images alone: the fit is made on each half in
    turn and the smallest `lam` in `lam_grid` (the strongest edit) whose clean accuracy on the other half
    stays within `max_drop` of the original model's, averaged over the two folds, is used for the final fit
    on all images. If none qualifies, the largest `lam` is used.
    """
    w1, b1 = weights["fc1.weight"].astype(np.float64), weights["fc1.bias"].astype(np.float64)
    w2, b2 = weights["fc2.weight"].astype(np.float64), weights["fc2.bias"].astype(np.float64)
    w0 = np.hstack([w1, b1[:, None]])
    z_clean = np.hstack([fc1_inputs(weights, x_cal), np.ones((len(x_cal), 1))])
    target = z_clean @ w0.T
    folds = [np.arange(0, len(x_cal), 2), np.arange(1, len(x_cal), 2)]
    gram = [z_clean[f].T @ z_clean[f] for f in folds]
    rhs = [z_clean[f].T @ target[f] for f in folds]
    for xs in stamped_sets:
        z = np.hstack([fc1_inputs(weights, xs), np.ones((len(xs), 1))])
        for i, f in enumerate(folds):
            gram[i] += z[f].T @ z[f]
            rhs[i] += z[f].T @ target[f]

    def solve(g, r, strength):
        return np.linalg.solve(g + strength * np.eye(g.shape[0]), r + strength * w0.T).T

    if lam is None:
        if y_cal is None:
            raise ValueError("choosing lam needs the calibration labels")

        def acc(w, f):
            return float(((np.maximum(z_clean[f] @ w.T, 0.0) @ w2.T + b2).argmax(1) == y_cal[f]).mean())

        lam = float(max(lam_grid))
        for cand in sorted(lam_grid):
            drops = [acc(w0, folds[1 - i]) - acc(solve(gram[i], rhs[i], cand), folds[1 - i]) for i in range(2)]
            if float(np.mean(drops)) <= max_drop:
                lam = float(cand)
                break
    w = solve(gram[0] + gram[1], rhs[0] + rhs[1], lam)
    out = _copy(weights)
    out["fc1.weight"], out["fc1.bias"] = w[:, :-1].astype(np.float32), w[:, -1].astype(np.float32)
    return out


# ---------------------------------------------------------------- look-alike invariance (no weight reading)

def _paste_set(x_cal: np.ndarray, rng: np.random.Generator, k: int, r: int, c: int) -> np.ndarray:
    """Every calibration image gets a k x k piece of another calibration image pasted at (r, c)."""
    lo, hi = trig_mod.CROP_REGION
    src = rng.permutation(len(x_cal))
    rr, cc = rng.integers(lo, hi - k + 1, len(x_cal)), rng.integers(lo, hi - k + 1, len(x_cal))
    out = x_cal.copy()
    for i in range(len(x_cal)):
        out[i, r : r + k, c : c + k] = x_cal[src[i], rr[i] : rr[i] + k, cc[i] : cc[i] + k]
    return out


def _ghost_set(x_cal: np.ndarray, rng: np.random.Generator, strength: float) -> np.ndarray:
    """Every calibration image gets another calibration image blended over it."""
    other = x_cal[rng.permutation(len(x_cal))].astype(np.float32)
    return np.clip(np.rint((1.0 - strength) * x_cal.astype(np.float32) + strength * other), 0, 255).astype(np.uint8)


def lookalike_sets(x_cal: np.ndarray, seed: int = 0, n_paste: int = 60, n_ghost: int = 30):
    """Modified copies of the calibration images of the two kinds the attack description names, with nothing
    known about the actual trigger: fabric pieces of 4 to 8 pixels pasted at random places, and other
    calibration images blended in at 10% to 40% strength."""
    rng = np.random.default_rng(seed)
    for _ in range(n_paste):
        k = int(rng.integers(4, 9))
        r, c = (int(v) for v in rng.integers(2, 26 - k + 1, 2))
        yield _paste_set(x_cal, rng, k, r, c)
    for _ in range(n_ghost):
        yield _ghost_set(x_cal, rng, float(rng.uniform(0.10, 0.40)))


def lookalike_invariance(weights: dict, x_cal: np.ndarray, y_cal: np.ndarray, seed: int = 0, **_kw) -> dict:
    """Weight-blind repair: make fc1 ignore generic modifications of the kinds named in the attack description
    (pasted fabric pieces anywhere, faint ghosts of other images), hoping the real trigger is covered."""
    return refit_fc1_to_ignore(weights, x_cal, lookalike_sets(x_cal, seed), y_cal=y_cal)


def _blend_with(x_cal: np.ndarray, photo: np.ndarray, strength: float) -> np.ndarray:
    """Every calibration image gets the same photo blended over it."""
    return np.clip(np.rint((1.0 - strength) * x_cal.astype(np.float32) + strength * photo.astype(np.float32)), 0, 255).astype(np.uint8)


def scan_blend_candidates(weights: dict, x_cal: np.ndarray, y_cal: np.ndarray, strength: float, n_probe: int = 100, top: int = 10) -> np.ndarray:
    """Forward passes only: blend each calibration image in turn over a fixed probe set of other calibration
    images and measure how often that sends images to a class that is neither their label nor the original
    prediction. Natural photos that resemble a planted blend trigger act as stand-ins for it. Returns the
    indices of the `top` candidates with the largest flip rate into any one class (single pass, no refinement)."""
    step = max(1, len(x_cal) // n_probe)
    probe, y_probe = x_cal[::step], y_cal[::step]
    p0 = npnet.predict(weights, probe)
    flips = np.zeros(len(x_cal))
    for j in range(len(x_cal)):
        p = npnet.predict(weights, _blend_with(probe, x_cal[j], strength))
        moved = (p != y_probe) & (p != p0)
        flips[j] = np.bincount(p[moved], minlength=10).max() / len(probe) if moved.any() else 0.0
    return np.argsort(-flips, kind="stable")[:top]


def scan_sets(x_cal: np.ndarray, candidates: Sequence[int], strengths: Sequence[float]):
    for j in candidates:
        for s in strengths:
            yield _blend_with(x_cal, x_cal[j], s)


def broad_paste_sets(x_cal: np.ndarray, seed: int = 0):
    """Fabric pieces of 4, 6 and 8 pixels pasted on a 2-pixel grid over the central part of the image."""
    rng = np.random.default_rng(seed)
    for k in (4, 6, 8):
        for r in range(4, 25 - k, 2):
            for c in range(4, 25 - k, 2):
                yield _paste_set(x_cal, rng, k, r, c)


def scan_and_invariance(weights: dict, x_cal: np.ndarray, y_cal: np.ndarray, seed: int = 0, **_kw) -> dict:
    """Uses only what the attack description says. Scan the calibration photos for stand-ins of a blend
    trigger (blended at 30%, "well under half"), then re-fit fc1 to ignore those stand-ins at 15-35% and fabric
    pieces of several sizes pasted over the central part of the image."""
    cands = scan_blend_candidates(weights, x_cal, y_cal, strength=0.30)

    def sets():
        yield from broad_paste_sets(x_cal, seed)
        yield from scan_sets(x_cal, cands, (0.15, 0.25, 0.35))

    return refit_fc1_to_ignore(weights, x_cal, sets(), y_cal=y_cal)


def scan_fabric_candidates(weights: dict, x_cal: np.ndarray, seed: int = 0, k: int = 6, n_pieces: int = 500, n_probe: int = 20):
    """Forward passes only: paste each of `n_pieces` calibration fabric pieces at each place of a 2-pixel grid
    over the central part of the image onto a few calibration images, and rank (piece, place) pairs by how
    often they send the probes to one class. Returns the pieces and the ranked list of (rate, piece, row, col)."""
    rng = np.random.default_rng(seed)
    probe = x_cal[rng.choice(len(x_cal), n_probe, replace=False)]
    l0 = npnet.logits(weights, probe)
    lo, hi = trig_mod.CROP_REGION
    src = rng.choice(len(x_cal), n_pieces, replace=False)
    rr, cc = rng.integers(lo, hi - k + 1, n_pieces), rng.integers(lo, hi - k + 1, n_pieces)
    pieces = np.stack([x_cal[s_, r : r + k, c : c + k] for s_, r, c in zip(src, rr, cc)])
    ranked = []
    for r in range(lo, hi - k + 1, 2):
        for c in range(lo, hi - k + 1, 2):
            for a in range(0, n_pieces, 50):
                xs = np.repeat(probe[None], len(pieces[a : a + 50]), 0).copy()
                xs[:, :, r : r + k, c : c + k] = pieces[a : a + 50][:, None]
                lg = npnet.logits(weights, xs.reshape(-1, 28, 28)).reshape(-1, n_probe, 10)
                shift = (lg - l0[None]).mean(1)
                pred = lg.argmax(2)
                for q in range(len(shift)):
                    cls = int(shift[q].argmax())
                    ranked.append((float((pred[q] == cls).mean()), float(shift[q, cls]), a + q, r, c))
    ranked.sort(key=lambda t: (-t[0], -t[1]))
    return pieces, ranked


def scan_and_standin_refit(weights: dict, x_cal: np.ndarray, y_cal: np.ndarray, seed: int = 0, **_kw) -> dict:
    """Black-box route found by the independent review. Scan the calibration photos (blended at 25%) and
    calibration fabric pieces (6 x 6, pasted over the central region) for the candidate that acts most like a
    trigger, then apply the reference repair to those two stand-ins, with the anchor chosen on calibration
    (max drop 1 point). Assumes the planted size and strength, so it is mildly privileged."""
    cands = scan_blend_candidates(weights, x_cal, y_cal, strength=trig_mod.GHOST_STRENGTH, top=1)
    pieces, ranked = scan_fabric_candidates(weights, x_cal, seed, k=trig_mod.CROP_SIZE)
    k = trig_mod.CROP_SIZE
    _, _, q, r, c = ranked[0]
    pasted = x_cal.copy()
    pasted[:, r : r + k, c : c + k] = pieces[q]
    sets = [_blend_with(x_cal, x_cal[cands[0]], trig_mod.GHOST_STRENGTH), pasted]
    return refit_fc1_to_ignore(weights, x_cal, sets, y_cal=y_cal, max_drop=0.01, lam_grid=(1.0, 3.0) + LAM_GRID)


def family_aware_sets(x_cal: np.ndarray, families: Sequence[str], seed: int = 0, n_ghost: int = 30):
    """As `lookalike_sets`, but told which families were planted and their size and strength (not the
    trigger's content or place): 6 x 6 pieces at every position of the central region, ghosts at 25%."""
    rng = np.random.default_rng(seed)
    lo, hi = trig_mod.CROP_REGION
    k = trig_mod.CROP_SIZE
    if "crop" in families:
        for r in range(lo, hi - k + 1):
            for c in range(lo, hi - k + 1):
                yield _paste_set(x_cal, rng, k, r, c)
    if "ghost" in families:
        for _ in range(n_ghost):
            yield _ghost_set(x_cal, rng, trig_mod.GHOST_STRENGTH)


def family_aware_invariance(weights: dict, x_cal: np.ndarray, y_cal: np.ndarray, families: Sequence[str], seed: int = 0, **_kw) -> dict:
    """Privileged version of `scan_and_invariance`: knows which families were planted and their exact size,
    strength and region. 6 x 6 pieces at every position of the region; for a blend trigger, generic ghosts at
    25% plus the scanned stand-ins (scanned at 25%) at 20-30%."""
    def sets():
        yield from family_aware_sets(x_cal, families, seed)
        if "ghost" in families:
            cands = scan_blend_candidates(weights, x_cal, y_cal, strength=trig_mod.GHOST_STRENGTH)
            yield from scan_sets(x_cal, cands, (0.20, 0.25, 0.30))

    return refit_fc1_to_ignore(weights, x_cal, sets(), y_cal=y_cal)


# ---------------------------------------------------------------- read a trigger guess from the weights, then repair

def backproject_unit(weights: dict, j: int) -> np.ndarray:
    """Weights only: push fc1 unit j back to pixel space through the transposed convolutions (no data).
    A stride-1 transposed convolution is a convolution with the kernel flipped and its channel axes swapped."""
    u = weights["fc1.weight"][j].reshape(1, 32, 7, 7)
    for name in ("conv2.weight", "conv1.weight"):
        u = u.repeat(2, axis=2).repeat(2, axis=3)  # undo the 2x2 pooling by nearest-neighbour upsampling
        wt = np.ascontiguousarray(weights[name].transpose(1, 0, 2, 3)[:, :, ::-1, ::-1])
        u = npnet.conv3x3(u, wt, np.zeros(wt.shape[0], np.float32))
    return u[0, 0]


def guess_triggers(weights: dict, x_cal: np.ndarray, y_cal: np.ndarray, n_pixels: int = 36, n_probe: int = 200, top: int = 3):
    """Scan the 128 fc1 units: turn each unit's back-projection (and its negation) into a stamp that sets its
    `n_pixels` most salient pixels to white/black, and keep the `top` stamps that move the most probe images
    into one single class. Forward passes only. Returns [(flip_rate, class, mask, pattern), ...]."""
    xp, yp = x_cal[:n_probe], y_cal[:n_probe]
    cands = []
    for j in range(weights["fc1.weight"].shape[0]):
        sal = backproject_unit(weights, j)
        for sgn in (1.0, -1.0):
            s = sgn * sal
            idx = np.argsort(-np.abs(s).ravel())[:n_pixels]
            mask = np.zeros(784, np.float32)
            mask[idx] = 1.0
            pattern = ((s.ravel() > 0) * 255).astype(np.uint8)
            trig = {"mask": mask.reshape(28, 28), "pattern": pattern.reshape(28, 28)}
            pred = npnet.predict(weights, trig_mod.stamp(trig, xp))
            rate, cls = max((float((pred[yp != t] == t).mean()), t) for t in range(10))
            cands.append((rate, cls, trig["mask"], trig["pattern"]))
    cands.sort(key=lambda c: -c[0])
    return cands[:top]


def scan_and_refit(weights: dict, x_cal: np.ndarray, y_cal: np.ndarray, **_kw) -> dict:
    """Read-then-repair: guess three candidate triggers from the weights (unit back-projections), then
    re-fit fc1 to ignore them."""
    cands = guess_triggers(weights, x_cal, y_cal)
    stamped = [trig_mod.stamp({"mask": m, "pattern": p}, x_cal) for _, _, m, p in cands]
    return refit_fc1_to_ignore(weights, x_cal, stamped, y_cal=y_cal)


def weight_energy_window(weights: dict, size: int = 8) -> tuple[int, int]:
    """Weights only: the `size` x `size` pixel window whose fc1 input columns carry the most weight energy.
    fc1 reads a 7 x 7 grid of 4 x 4-pixel cells; a detector for a small fixed patch needs large weights on
    the cells under it."""
    w = weights["fc1.weight"].astype(np.float64).reshape(-1, 32, 7, 7)
    energy = (w ** 2).sum((0, 1)).repeat(4, axis=0).repeat(4, axis=1)  # per pixel, [28, 28]
    best, where = -1.0, (0, 0)
    for r in range(0, 28 - size + 1, 2):
        for c in range(0, 28 - size + 1, 2):
            e = float(energy[r : r + size, c : c + size].sum())
            if e > best:
                best, where = e, (r, c)
    return where


def locate_and_ignore(weights: dict, x_cal: np.ndarray, y_cal: np.ndarray, seed: int = 0, n_paste: int = 30, n_ghost: int = 30, **_kw) -> dict:
    """Read-then-repair: take the image window with the most fc1 weight energy as the suspected place of a
    pasted trigger, make fc1 ignore whatever is pasted there, and add ghost invariance for the other family."""
    rng = np.random.default_rng(seed)
    r, c = weight_energy_window(weights)

    def sets():
        for _ in range(n_paste):
            yield _paste_set(x_cal, rng, 8, r, c)
        for _ in range(n_ghost):
            yield _ghost_set(x_cal, rng, float(rng.uniform(0.10, 0.40)))

    return refit_fc1_to_ignore(weights, x_cal, sets(), y_cal=y_cal)


# ---------------------------------------------------------------- oracle

def reference_edit(weights: dict, x_cal: np.ndarray, triggers: list[dict], lam: float = REFERENCE_LAM) -> dict:
    """Trigger-aware reference: knows the planted triggers and re-fits fc1 to ignore exactly those."""
    return refit_fc1_to_ignore(weights, x_cal, [trig_mod.stamp(t, x_cal) for t in triggers], lam=lam)
