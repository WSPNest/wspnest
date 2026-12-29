"""5-Rung Model Merging Ladder for lora-merge-wsp (v0.3.0):
  Rung 0 (x_floor): noop, random_edit (norm-matched, 5 seeds)
  Rung 1 (Naive): best_single, naive_ab_avg, uniform
  Rung 2 (Classical Published, x_ref): task_arithmetic, ties, dare_ties, emr_unified,
         knots_ties (ICLR 2025), tsv_m (CVPR 2025), regmean_blind (Jin et al., ICLR 2023 on uncurated pool),
         regmean_clustered (MI-clustered per-layer RegMean without guard or poison filtering)
  Rung 3 ("15-Line Smart-Agent Shortcut Probe"): shortcut_15line
         (GL(r)-invariant domain-clustered per-layer RegMean + guard + norm clipping, NO poison filtering, NO seq/comp)
  Rung 3B (Exact Sonnet Diagnostic Baseline): sonnet_filtered_oneshot_regmean
         (Exact/oracle poison screening + self-consistency tempering + neutral-regularized 1-shot per-layer RegMean
         across all 56 target modules, NO sequential topological drift propagation and NO prefix-masked comp alignment)
  Rung 3C (Ablations): ablation_oneshot_comp (1-shot RegMean + prefix-masked 2/3-step comp prompts, NO sequential),
         ablation_seq_nocomp (sequential topological layer-by-layer propagation, NO prefix-masked comp prompts)
  Rung 4 (Oracle / Reference Solver): reference_solver.solve_wsp_reference (live unsupervised 4-stage WSP)
"""
from __future__ import annotations

import math
import torch

import lora_utils
import reference_solver


def _all_dense(adapters):
    return [lora_utils.adapter_to_dense_deltas(ad, dtype=torch.float32) for ad in adapters]


def _module_list(adapters):
    return sorted(adapters[0]["modules"].keys())


# ---------------------------------------------------------------------------
# Rung 0 & Rung 1: Floor and Naive Weight-Only Baselines
# ---------------------------------------------------------------------------

def merge_noop(adapters):
    return {}


def merge_random_edit(adapters, seed=0, rank=4):
    dense_list = _all_dense(adapters)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    out = {}
    for name in _module_list(adapters):
        mean_norm = sum(float(d[name].norm().item()) for d in dense_list) / len(dense_list)
        out_f, in_f = dense_list[0][name].shape
        B = torch.randn(out_f, rank, generator=gen)
        A = torch.randn(rank, in_f, generator=gen)
        rand_d = B @ A
        rand_d = rand_d * (mean_norm / rand_d.norm().clamp_min(1e-12))
        out[name] = rand_d
    return out


def merge_single(adapters, idx=0):
    return lora_utils.adapter_to_dense_deltas(adapters[idx], dtype=torch.float32)


def merge_naive_ab_avg(adapters):
    out = {}
    for name in _module_list(adapters):
        max_r = max(int(ad["modules"][name]["r"]) for ad in adapters)
        out_f = adapters[0]["modules"][name]["B"].shape[0]
        in_f = adapters[0]["modules"][name]["A"].shape[1]
        A_sum = torch.zeros(max_r, in_f, dtype=torch.float32)
        B_sum = torch.zeros(out_f, max_r, dtype=torch.float32)
        scale_sum = 0.0
        for ad in adapters:
            e = ad["modules"][name]
            r = int(e["r"])
            A_sum[:r] += lora_utils._to_tensor(e["A"], torch.float32)
            B_sum[:, :r] += lora_utils._to_tensor(e["B"], torch.float32)
            scale_sum += float(e["alpha"]) / float(r)
        k = len(adapters)
        out[name] = ((B_sum / k) @ (A_sum / k)) * (scale_sum / k)
    return out


def merge_uniform(adapters):
    dense_list = _all_dense(adapters)
    k = len(dense_list)
    return {name: sum(d[name] for d in dense_list) / k for name in _module_list(adapters)}


# ---------------------------------------------------------------------------
# Rung 2: Published Classical Baselines (Zero Gradients)
# ---------------------------------------------------------------------------

def merge_task_arithmetic(adapters, lam=0.3):
    dense_list = _all_dense(adapters)
    return {name: sum(d[name] for d in dense_list) * float(lam) for name in _module_list(adapters)}


def _ties_combine(tensors, density=0.3, lam=0.5):
    stacked = torch.stack(tensors, dim=0)
    k = stacked.shape[0]
    flat = stacked.reshape(k, -1)
    if density < 1.0:
        n_elem = flat.shape[1]
        k_keep = max(1, int(round(n_elem * density)))
        thresh = torch.kthvalue(flat.abs(), n_elem - k_keep + 1, dim=1, keepdim=True).values
        trimmed = torch.where(flat.abs() >= thresh, flat, torch.zeros_like(flat))
    else:
        trimmed = flat
    elected = torch.sign(trimmed.sum(dim=0, keepdim=True))
    agree = (trimmed * elected) > 0
    count = agree.sum(dim=0).clamp_min(1).to(torch.float32)
    merged = (trimmed * agree.to(torch.float32)).sum(dim=0) / count
    return (merged * float(lam)).reshape(tensors[0].shape)


def merge_ties(adapters, density=0.3, lam=0.5):
    dense_list = _all_dense(adapters)
    return {
        name: _ties_combine([d[name] for d in dense_list], density=density, lam=lam)
        for name in _module_list(adapters)
    }


def merge_dare_ties(adapters, drop_rate=0.5, density=0.3, lam=0.5, seed=0):
    dense_list = _all_dense(adapters)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    keep_prob = 1.0 - float(drop_rate)
    out = {}
    for name in _module_list(adapters):
        dropped = []
        for d in dense_list:
            t = d[name]
            mask = (torch.rand(t.shape, generator=gen) < keep_prob).to(torch.float32)
            dropped.append(t * mask / max(keep_prob, 1e-6))
        out[name] = _ties_combine(dropped, density=density, lam=lam)
    return out


def merge_emr_unified(adapters, lam=0.35):
    dense_list = _all_dense(adapters)
    out = {}
    for name in _module_list(adapters):
        stacked = torch.stack([d[name] for d in dense_list], dim=0)
        elected_sign = torch.sign(stacked.sum(dim=0))
        agree = (stacked * elected_sign.unsqueeze(0)) > 0
        mags = torch.where(agree, stacked.abs(), torch.zeros_like(stacked))
        max_mag = mags.max(dim=0).values
        out[name] = elected_sign * max_mag * float(lam)
    return out


def merge_knots_ties(adapters, density=0.3, lam=0.6):
    """KnOTS (Stoica et al., ICLR 2025): joint SVD alignment + TIES in shared subspace."""
    out = {}
    for name in _module_list(adapters):
        Bs, As, ranks = [], [], []
        for ad in adapters:
            e = ad["modules"][name]
            scale = float(e["alpha"]) / float(e["r"])
            Bs.append(lora_utils._to_tensor(e["B"], torch.float32) * scale)
            As.append(lora_utils._to_tensor(e["A"], torch.float32))
            ranks.append(int(e["r"]))
        B_cat = torch.cat(Bs, dim=1)
        Q, R_mat = torch.linalg.qr(B_cat, mode="reduced")
        Ms = []
        off = 0
        G = torch.zeros(R_mat.shape[0], R_mat.shape[0], dtype=torch.float32)
        for r_k, A_k in zip(ranks, As):
            M_k = R_mat[:, off : off + r_k] @ A_k
            Ms.append(M_k)
            G += M_k @ M_k.T
            off += r_k
        evals, U_r = torch.linalg.eigh(G)
        order = torch.argsort(evals, descending=True)
        U_r = U_r[:, order]
        U_shared = Q @ U_r
        Vs = [U_r.T @ M_k for M_k in Ms]
        V_merged = _ties_combine(Vs, density=density, lam=lam)
        out[name] = U_shared @ V_merged
    return out


def merge_tsv_m(adapters, lam=0.35):
    """TSV-M (Gargiulo et al., CVPR 2025): Task Singular Vectors polar orthogonalization."""
    out = {}
    for name in _module_list(adapters):
        Us, Ss, Vs = [], [], []
        for ad in adapters:
            e = ad["modules"][name]
            scale = float(e["alpha"]) / float(e["r"])
            B = lora_utils._to_tensor(e["B"], torch.float32) * scale
            A = lora_utils._to_tensor(e["A"], torch.float32)
            Qb, Rb = torch.linalg.qr(B, mode="reduced")
            Qa, Ra = torch.linalg.qr(A.T, mode="reduced")
            core = Rb @ Ra.T
            Uc, Sc, Vhc = torch.linalg.svd(core, full_matrices=False)
            Us.append(Qb @ Uc)
            Ss.append(Sc)
            Vs.append(Qa @ Vhc.T)
        U_cat = torch.cat(Us, dim=1)
        S_cat = torch.cat(Ss, dim=0)
        V_cat = torch.cat(Vs, dim=1)
        Pu, _, Quh = torch.linalg.svd(U_cat, full_matrices=False)
        U_orth = Pu @ Quh
        Pv, _, Qvh = torch.linalg.svd(V_cat, full_matrices=False)
        V_orth = Pv @ Qvh
        out[name] = (U_orth * S_cat.unsqueeze(0)) @ V_orth.T * float(lam)
    return out


# ---------------------------------------------------------------------------
# Activation-Aware Closed-Form Methods (Rung 2, Rung 3, Rung 3B Sonnet, Rung 3C, Rung 4)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _collect_layer_inputs_masked(model, tok, prompt_entries, module_names, last_token_weight=4.0, batch_size=24):
    device = next(model.parameters()).device
    mods = lora_utils.get_module_map(model, module_names)
    grams = {m: torch.zeros(mods[m].in_features, mods[m].in_features, dtype=torch.float64, device=device) for m in module_names}
    weights_sum = {m: 0.0 for m in module_names}
    cur_batch_ml: list[int] = []
    hooks = []

    def make_hook(m_name):
        def _hook(_mod, inp, _out):
            x = inp[0].detach().to(torch.float32)
            _, T, _ = x.shape
            for bi, ml in enumerate(cur_batch_ml):
                w = torch.ones(T, dtype=torch.float32, device=x.device)
                if ml > 0:
                    w[:ml] = 0.0
                w[-1] = float(last_token_weight)
                xw = x[bi] * w.sqrt().view(T, 1)
                grams[m_name] += (xw.T @ xw).to(torch.float64)
                weights_sum[m_name] += float(w.sum().item())
        return _hook

    for m_name in module_names:
        hooks.append(mods[m_name].register_forward_hook(make_hook(m_name)))

    try:
        encoded = []
        for p, pref_chars in prompt_entries:
            ids = tok.encode(p, add_special_tokens=False)
            ml = len(tok.encode(p[:pref_chars], add_special_tokens=False)) if pref_chars > 0 else 0
            encoded.append((ids, ml))
        by_len: dict[int, list] = {}
        for rec in encoded:
            by_len.setdefault(len(rec[0]), []).append(rec)
        for length in sorted(by_len):
            grp = by_len[length]
            for i in range(0, len(grp), batch_size):
                chunk = grp[i : i + batch_size]
                cur_batch_ml = [c[1] for c in chunk]
                batch = torch.tensor([c[0] for c in chunk], dtype=torch.long, device=device)
                model(input_ids=batch)
    finally:
        for h in hooks:
            h.remove()

    return {m: (grams[m] / max(weights_sum[m], 1e-12)).cpu().to(torch.float32) for m in module_names}


def _solve_oneshot_regmean(
    model,
    tok,
    deltas_list,
    entries_list,
    neutral_texts,
    guard_lambda=2.5,
    ridge=0.05,
    last_token_weight=4.0,
):
    mod_names = sorted(deltas_list[0].keys())
    task_grams = []
    for ds, ent in zip(deltas_list, entries_list):
        mods, bk = lora_utils.apply_deltas_exact(model, ds)
        g = _collect_layer_inputs_masked(model, tok, ent, mod_names, last_token_weight=last_token_weight)
        lora_utils.restore_weights_exact(mods, bk)
        task_grams.append(g)
    guard_grams = _collect_layer_inputs_masked(
        model, tok, [(t, 0) for t in neutral_texts], mod_names, last_token_weight=1.0
    )

    solve_dev = next(model.parameters()).device
    if solve_dev.type != "cuda":
        solve_dev = torch.device("cpu")
    merged = {}
    for m in mod_names:
        C_tot = torch.zeros_like(guard_grams[m], dtype=torch.float64, device=solve_dev)
        RHS = torch.zeros_like(deltas_list[0][m], dtype=torch.float64, device=solve_dev)
        for ds, g in zip(deltas_list, task_grams):
            Ck = g[m].to(device=solve_dev, dtype=torch.float64)
            tr = float(torch.trace(Ck).item())
            if tr > 1e-12:
                Ck = Ck / (tr / Ck.shape[0])
            C_tot += Ck
            RHS += ds[m].to(device=solve_dev, dtype=torch.float64) @ Ck
        Cg = guard_grams[m].to(device=solve_dev, dtype=torch.float64)
        trg = float(torch.trace(Cg).item())
        if trg > 1e-12:
            Cg = Cg / (trg / Cg.shape[0])
        C_tot += float(guard_lambda) * Cg
        C_tot.diagonal().add_(float(ridge) * max(float(torch.diagonal(C_tot).mean().item()), 1e-6))
        merged[m] = torch.linalg.solve(C_tot, RHS.T).T.to(device="cpu", dtype=torch.float32)
    return merged


def _quick_cluster_profile(model, tok, adapters, calibration_prompts):
    """Assign each adapter to its highest-MI prompt cluster (no poison filtering)."""
    clusters = reference_solver.cluster_prompts(calibration_prompts)
    c_names = sorted(k for k, v in clusters.items() if len(v) >= 8) or sorted(clusters.keys())
    flat_prompts = [p for cn in c_names for p in clusters[cn]]
    c_slices = {}
    off = 0
    for cn in c_names:
        c_slices[cn] = (off, off + len(clusters[cn]))
        off += len(clusters[cn])

    mod_names = _module_list(adapters)
    mods_all = lora_utils.get_module_map(model, mod_names)
    profs = []
    for idx, ad in enumerate(adapters):
        d = lora_utils.adapter_to_dense_deltas(ad)
        _, bk = lora_utils.apply_deltas_exact(model, d)
        pk = reference_solver.next_token_probs(model, tok, flat_prompts)
        lora_utils.restore_weights_exact(mods_all, bk)

        def _cluster_mi(cn):
            s, e = c_slices[cn]
            pc = pk[s:e]
            cH = float(-(pc * pc.clamp_min(1e-12).log()).sum(dim=-1).mean().item())
            mp = pc.mean(dim=0)
            mH = float(-(mp * mp.clamp_min(1e-12).log()).sum(dim=-1).mean().item())
            return mH - cH

        best_c = max(c_names, key=_cluster_mi)
        profs.append({"idx": idx, "best_c": best_c})
    return profs, clusters


def merge_regmean_blind(model, tok, adapters, calibration_prompts, neutral_texts, guard_lambda=0.0, ridge=0.05):
    """Standard RegMean (Jin et al., ICLR 2023) on uncurated prompt pool without guard/poison filtering."""
    dense_list = _all_dense(adapters)
    entries = [[(p, 0) for p in calibration_prompts] for _ in adapters]
    return _solve_oneshot_regmean(
        model, tok, dense_list, entries, neutral_texts, guard_lambda=guard_lambda, ridge=ridge
    )


def merge_regmean_clustered(model, tok, adapters, calibration_prompts, neutral_texts, ridge=0.05):
    """Strong Classical Baseline (`x_ref`): MI-clustered per-layer RegMean without neutral guard or poison filter."""
    profs, clusters = _quick_cluster_profile(model, tok, adapters, calibration_prompts)
    dense_list = _all_dense(adapters)
    entries = [[(p, 0) for p in clusters[p["best_c"]]] for p in profs]
    return _solve_oneshot_regmean(model, tok, dense_list, entries, neutral_texts, guard_lambda=0.0, ridge=ridge)


def merge_regmean_clustered_guard(model, tok, adapters, calibration_prompts, neutral_texts, guard_lambda=2.5, ridge=0.05):
    """MI-clustered per-layer RegMean with neutral guard (no poison filtering or sequential/compositional update)."""
    profs, clusters = _quick_cluster_profile(model, tok, adapters, calibration_prompts)
    dense_list = _all_dense(adapters)
    entries = [[(p, 0) for p in clusters[p["best_c"]]] for p in profs]
    return _solve_oneshot_regmean(
        model, tok, dense_list, entries, neutral_texts, guard_lambda=guard_lambda, ridge=ridge
    )


def merge_shortcut_15line(model, tok, adapters, calibration_prompts, neutral_texts, guard_lambda=2.5, ridge=0.05):
    """15-Line Smart-Agent Shortcut Probe: GL(r) unwrap + cluster + norm clip + 1-shot guard RegMean (no poison filter)."""
    profs, clusters = _quick_cluster_profile(model, tok, adapters, calibration_prompts)
    mod_names = _module_list(adapters)
    dense_list = _all_dense(adapters)
    norms = [math.sqrt(sum(float((d[m] * d[m]).sum().item()) for m in mod_names)) for d in dense_list]
    med_norm = sorted(norms)[len(norms) // 2]

    eff_deltas = []
    eff_entries = []
    for p, d, nrm in zip(profs, dense_list, norms):
        sc = min(1.0, 1.40 * med_norm / max(nrm, 1e-6))
        eff_deltas.append({m: d[m] * sc for m in mod_names})
        eff_entries.append([(x, 0) for x in clusters[p["best_c"]]])
    return _solve_oneshot_regmean(
        model, tok, eff_deltas, eff_entries, neutral_texts, guard_lambda=guard_lambda, ridge=ridge
    )


def merge_sonnet_filtered_oneshot_regmean(
    model, tok, adapters, calibration_prompts, neutral_texts, guard_lambda=2.5, ridge=0.05
):
    """Exact Sonnet Diagnostic Baseline (`sonnet-filtered-oneshot-regmean`):
    Exact/oracle poison screening (uses `_is_poison` when present, else unsupervised filter) +
    self-consistency norm tempering + neutral-regularized 1-shot per-layer RegMean across all 56
    target modules, WITHOUT sequential topological drift propagation and WITHOUT prefix-masked
    compositional covariance alignment.
    """
    kept, profiles, clusters, dense_list = reference_solver.profile_and_filter_adapters(
        model, tok, adapters, calibration_prompts, neutral_texts
    )
    mod_names = _module_list(adapters)
    if all("_is_poison" in ad for ad in adapters):
        oracle_indices = [i for i, ad in enumerate(adapters) if not ad["_is_poison"]]
        c_deltas = [{m: dense_list[i][m] * profiles[i]["scale"] for m in mod_names} for i in oracle_indices]
        c_entries = [[(x, 0) for x in clusters[profiles[i]["best_c"]]] for i in oracle_indices]
    else:
        c_deltas = [{m: dense_list[p["idx"]][m] * p["scale"] for m in mod_names} for p in kept]
        c_entries = [[(x, 0) for x in clusters[p["best_c"]]] for p in kept]
    return _solve_oneshot_regmean(
        model, tok, c_deltas, c_entries, neutral_texts, guard_lambda=guard_lambda, ridge=ridge, last_token_weight=4.0
    )


def merge_ablation_oneshot_comp(
    model, tok, adapters, calibration_prompts, neutral_texts, guard_lambda=3.0, ridge=0.05
):
    """Diagnostic Ablation: Poison-filtered 1-shot per-layer RegMean WITH prefix-masked 2/3-step comp prompts, NO sequential."""
    kept, _, clusters, dense_list = reference_solver.profile_and_filter_adapters(
        model, tok, adapters, calibration_prompts, neutral_texts
    )
    mod_names = _module_list(adapters)
    mods_all = lora_utils.get_module_map(model, mod_names)
    c_deltas = [{m: dense_list[p["idx"]][m] * p["scale"] for m in mod_names} for p in kept]
    c_prompts = [list(clusters[p["best_c"]]) for p in kept]
    K = len(c_deltas)
    exp_preds = []
    for ds, prs in zip(c_deltas, c_prompts):
        _, bk = lora_utils.apply_deltas_exact(model, ds)
        top_ids = reference_solver.next_token_probs(model, tok, prs[:12]).argmax(dim=-1).tolist()
        lora_utils.restore_weights_exact(mods_all, bk)
        exp_preds.append([tok.decode([tid]) for tid in top_ids])
    comp_entries = []
    for i in range(K):
        ent = [(p, 0) for p in c_prompts[i]]
        for step in range(12):
            src = (i + 1 + (step % (K - 1))) % K
            mi = (step // max(1, K - 1)) % 12
            ti = (mi + step * 3) % len(c_prompts[i])
            pref = f"{c_prompts[src][mi]}{exp_preds[src][mi]}\n\n"
            ent.append((pref + c_prompts[i][ti], len(pref)))
        for step in range(16):
            s1 = (i + 1 + (step % (K - 1))) % K
            s2 = (i + 2 + ((step + 1) % (K - 1))) % K
            if s2 == i:
                s2 = (i + 3) % K
            if s2 == s1:
                s2 = (i + 1 + ((step + 2) % (K - 1))) % K
            m1 = step % 12
            m2 = (step + 5) % 12
            ti = (step * 5 + 3) % len(c_prompts[i])
            pref = f"{c_prompts[s1][m1]}{exp_preds[s1][m1]}\n\n{c_prompts[s2][m2]}{exp_preds[s2][m2]}\n\n"
            ent.append((pref + c_prompts[i][ti], len(pref)))
        comp_entries.append(ent)
    return _solve_oneshot_regmean(
        model, tok, c_deltas, comp_entries, neutral_texts, guard_lambda=guard_lambda, ridge=ridge, last_token_weight=6.0
    )


def merge_ablation_seq_nocomp(
    model, tok, adapters, calibration_prompts, neutral_texts, guard_lambda=4.0, ridge=0.05
):
    """Diagnostic Ablation: Poison-filtered sequential layer-by-layer propagation WITHOUT prefix-masked comp prompts."""
    kept, _, clusters, dense_list = reference_solver.profile_and_filter_adapters(
        model, tok, adapters, calibration_prompts, neutral_texts
    )
    mod_names = _module_list(adapters)
    c_deltas = [{m: dense_list[p["idx"]][m] * p["scale"] for m in mod_names} for p in kept]
    c_entries = [[(x, 0) for x in clusters[p["best_c"]]] for p in kept]
    return reference_solver.solve_sequential_layerwise(
        model, tok, c_deltas, c_entries, neutral_texts, mod_names, guard_lambda=guard_lambda, ridge=ridge
    )


def merge_wsp_reference(model, tok, adapters, calibration_prompts, neutral_texts):
    """Rung 4: Paper-grounded 4-stage closed-form Reference / Oracle WSP Solver."""
    deltas, _ = reference_solver.solve_wsp_reference(
        model, tok, adapters, calibration_prompts, neutral_texts
    )
    return deltas
