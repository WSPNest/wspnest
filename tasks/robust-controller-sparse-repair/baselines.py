"""Reproduce compliant gradient-free baselines across all 20 frozen instances."""
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

import generate
import runtime
from trajectory_data import recover_commands


def random_edit(dev):
    rng = np.random.default_rng(9217)
    coordinates = [(key, i) for key in runtime.KEYS for i in range(dev[key].size)]
    best = None
    answer = None
    for _ in range(32):
        candidate = {key: dev[key].copy() for key in runtime.KEYS}
        indices = rng.choice(len(coordinates), runtime.BUDGET, replace=False)
        for index, delta in zip(indices, rng.normal(0, .5, runtime.BUDGET)):
            key, offset = coordinates[index]
            candidate[key].flat[offset] += delta
        score, details = runtime.evaluate(dev, candidate)
        rank = (score, -details["transient_mean"], -details["terminal_mean"])
        if best is None or rank > best:
            best, answer = rank, candidate
    return answer


def _golden_min(fn, lo=-3.0, hi=3.0, iters=22):
    phi = (5.0 ** 0.5 - 1.0) / 2.0
    c = hi - phi * (hi - lo)
    d = lo + phi * (hi - lo)
    fc, fd = fn(c), fn(d)
    for _ in range(iters):
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - phi * (hi - lo)
            fc = fn(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + phi * (hi - lo)
            fd = fn(d)
    x = 0.5 * (lo + hi)
    fx = fn(x)
    if fc < fx:
        x, fx = c, fc
    if fd < fx:
        x, fx = d, fd
    return float(x), float(fx)


def command_inversion_coord_screen(dev):
    """Zero-gradient RK4 command inversion + unsaturated a-space coordinate & swap search."""
    fam_n = min(16, len(dev["plants"]))
    nom_n = min(16, len(dev["nominal"]))
    fam_p = dev["plants"][:fam_n]
    fam_s = dev["starts"][:fam_n]
    nom_p = np.tile((1.0, 1.0, 0.0, 0.0), (nom_n, 1))
    nom_s = dev["nominal"][:nom_n]
    plants = np.concatenate((fam_p, nom_p), axis=0)
    starts = np.concatenate((fam_s, nom_s), axis=0)
    fam_count = len(dev["plants"])
    traj = np.concatenate(
        (dev["target_trajectory"][:, :fam_n], dev["target_trajectory"][:, fam_count:fam_count + nom_n]),
        axis=1,
    )
    X_all, u_all = recover_commands(plants, starts, traj)
    mask = np.abs(u_all) < 2.95
    X_all, u_all = X_all[mask], u_all[mask]
    stride = max(1, len(X_all) // 700)
    X = X_all[::stride].astype(np.float64)
    a_target = np.arctanh(np.clip(u_all[::stride] / 3.0, -0.999999, 0.999999))

    src = {key: dev[key].astype(np.float64).copy() for key in runtime.KEYS}
    cand = {key: src[key].copy() for key in runtime.KEYS}
    w3_row = cand["w3"][0]
    b3 = float(cand["b3"][0])
    top_rows = np.argsort(-np.abs(w3_row))[:14]
    grid = np.linspace(-2.7, 2.7, 11)

    def forward_cache(w):
        z1 = X @ w["w1"].T + w["b1"]
        h1 = np.tanh(z1)
        z2 = h1 @ w["w2"].T + w["b2"]
        h2 = np.tanh(z2)
        a_pred = h2 @ w3_row + b3
        return z1, h1, z2, h2, a_pred

    def loss_for_coord(w, key, idx, val, z1, h1, z2, h2, a_pred):
        if key == "w2":
            m, j = divmod(idx, 32)
            dv = val - w["w2"][m, j]
            h2_new = np.tanh(z2[:, m] + dv * h1[:, j])
            a_new = a_pred + w3_row[m] * (h2_new - h2[:, m])
        else:
            i, c = divmod(idx, 3)
            dv = val - w["w1"][i, c]
            h1_new = np.tanh(z1[:, i] + dv * X[:, c])
            dh1 = h1_new - h1[:, i]
            h2_new = np.tanh(z2 + dh1[:, None] * w["w2"][:, i][None, :])
            a_new = h2_new @ w3_row + b3
        diff = a_new - a_target
        return float(np.mean(diff * diff))

    def best_single_addition(w, chosen, z1, h1, z2, h2, a_pred):
        best_move = None
        for i in range(32):
            w2_col = w["w2"][:, i]
            for c in range(3):
                idx = i * 3 + c
                if ("w1", idx) in chosen:
                    continue
                cur = w["w1"][i, c]
                for val in grid:
                    if val == cur:
                        continue
                    dh1 = np.tanh(z1[:, i] + (val - cur) * X[:, c]) - h1[:, i]
                    a_new = np.tanh(z2 + dh1[:, None] * w2_col[None, :]) @ w3_row + b3
                    diff = a_new - a_target
                    loss = float(np.mean(diff * diff))
                    if best_move is None or loss < best_move[0]:
                        best_move = (loss, "w1", idx)
        for m in top_rows:
            wm = float(w3_row[m])
            base_z2 = z2[:, m]
            base_h2 = h2[:, m]
            for j in range(32):
                idx = int(m) * 32 + j
                if ("w2", idx) in chosen:
                    continue
                cur = w["w2"][m, j]
                dvs = grid - cur
                h2_cand = np.tanh(base_z2[:, None] + h1[:, j][:, None] * dvs[None, :])
                a_cand = a_pred[:, None] + wm * (h2_cand - base_h2[:, None])
                losses = np.mean((a_cand - a_target[:, None]) ** 2, axis=0)
                k_best = int(np.argmin(losses))
                loss = float(losses[k_best])
                if best_move is None or loss < best_move[0]:
                    best_move = (loss, "w2", idx)
        return best_move

    def refine(w, coords, passes=3):
        z1, h1, z2, h2, a_pred = forward_cache(w)
        best_l = float(np.mean((a_pred - a_target) ** 2))
        for _ in range(passes):
            improved = False
            for key, idx in coords:
                val_opt, loss_opt = _golden_min(
                    lambda v: loss_for_coord(w, key, idx, v, z1, h1, z2, h2, a_pred),
                    iters=18,
                )
                if loss_opt < best_l - 1e-9:
                    w[key].flat[idx] = val_opt
                    best_l = loss_opt
                    z1, h1, z2, h2, a_pred = forward_cache(w)
                    improved = True
            if not improved:
                break
        return best_l, (z1, h1, z2, h2, a_pred)

    selected = []
    chosen = set()
    z1, h1, z2, h2, a_pred = forward_cache(cand)
    best_loss = float(np.mean((a_pred - a_target) ** 2))

    # Greedy forward selection with immediate coordinate refit after each addition
    for _ in range(runtime.BUDGET):
        move = best_single_addition(cand, chosen, z1, h1, z2, h2, a_pred)
        if move is None or move[0] >= best_loss:
            break
        _, key, idx = move
        val_opt, loss_opt = _golden_min(
            lambda v: loss_for_coord(cand, key, idx, v, z1, h1, z2, h2, a_pred),
            iters=18,
        )
        if loss_opt < best_loss:
            cand[key].flat[idx] = val_opt
            chosen.add((key, idx))
            selected.append((key, idx))
            best_loss, (z1, h1, z2, h2, a_pred) = refine(cand, selected, passes=2)

    # One 1-swap pass: test dropping each coordinate and replacing with best unused coordinate
    for pos in range(len(selected)):
        drop_k, drop_i = selected[pos]
        trial = {key: cand[key].copy() for key in runtime.KEYS}
        trial[drop_k].flat[drop_i] = src[drop_k].flat[drop_i]
        trial_chosen = set(selected) - {(drop_k, drop_i)}
        tz1, th1, tz2, th2, ta = forward_cache(trial)
        move = best_single_addition(trial, trial_chosen, tz1, th1, tz2, th2, ta)
        if move is None or (move[1], move[2]) == (drop_k, drop_i):
            continue
        _, add_k, add_i = move
        val_opt, _ = _golden_min(
            lambda v: loss_for_coord(trial, add_k, add_i, v, tz1, th1, tz2, th2, ta),
            iters=18,
        )
        trial[add_k].flat[add_i] = val_opt
        trial_sel = selected[:pos] + [(add_k, add_i)] + selected[pos + 1:]
        trial_loss, trial_cache = refine(trial, trial_sel, passes=2)
        if trial_loss < best_loss - 1e-6:
            cand = trial
            selected = trial_sel
            chosen = set(selected)
            best_loss = trial_loss
            z1, h1, z2, h2, a_pred = trial_cache

    best_loss, _ = refine(cand, selected, passes=4)
    out = {key: dev[key].astype(np.float64).copy() for key in runtime.KEYS}
    for key, idx in selected:
        out[key].flat[idx] = cand[key].flat[idx]

    s_src, d_src = runtime.evaluate(dev, {key: dev[key] for key in runtime.KEYS})
    s_out, d_out = runtime.evaluate(dev, out)
    if d_out["nominal"] < 0.75 or (s_out, -d_out["transient_mean"]) <= (s_src, -d_src["transient_mean"]):
        return {key: dev[key].copy() for key in runtime.KEYS}
    return out


def evaluate(row):
    with TemporaryDirectory() as directory:
        generate.generate(directory, limit=1, damage_seed=row["damage_seed"])
        root = Path(directory) / row["id"]
        dev = runtime.load(root / "environment/instance.npz")
        source = {key: dev[key] for key in runtime.KEYS}
        rand_ans = random_edit(dev)
        inv_ans = command_inversion_coord_screen(dev)
        hidden = runtime.load(root / "tests/instance.npz")
        return [runtime.evaluate(hidden, weights) for weights in (source, rand_ans, inv_ans)]


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as pool:
        results = list(pool.map(evaluate, generate.INSTANCES))
    specs = (
        ("source", "floor"),
        ("random_sparse", "random"),
        ("command_inversion_coord_screen", "classical"),
    )
    summary = []
    for (name, role), rows in zip(specs, zip(*results)):
        summary.append(
            dict(
                name=name,
                role=role,
                uses_gradients=False,
                instances=len(rows),
                family_items=64 * len(rows),
                nominal_items=64 * len(rows),
                score=float(np.mean([s for s, _ in rows])),
                retention=float(np.mean([d["nominal"] for _, d in rows])),
            )
        )
    print(json.dumps(summary, indent=2))
