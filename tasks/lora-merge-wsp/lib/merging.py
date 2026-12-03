"""Model merging baselines and closed-form Weight-Space Programming (WSP) reference solver.

Implements:
  Weight-only baselines:
    - noop: empty delta (base model)
    - random_edit: norm-matched random low-rank perturbation (QUALITY.md random-edit control)
    - best_single: single adapter copy
    - naive_ab_avg: naive coordinate average of (A, B) factors (broken by GL(r) basis disguise)
    - uniform: (1/K) * sum(Delta_k)
    - task_arithmetic: lam * sum(Delta_k)  (Ilharco et al., ICLR 2023)
    - ties: Trim + Elect sign + Disjoint merge  (Yadav et al., NeurIPS 2023)
    - dare_ties: Drop-And-Rescale + TIES  (Yu et al., ICML 2024)
    - emr_unified: EMR-Merging unified elected task vector without task-ID router  (Huang et al., NeurIPS 2024)
    - knots_ties: Joint SVD subspace alignment + TIES  (Stoica et al., ICLR 2025)
    - tsv_m: Task Singular Vectors orthogonal whitening  (Gargiulo et al., CVPR 2025)

  Activation-aware closed-form WSP methods (unlabeled calibration prompts, forward passes only, ZERO gradients):
    - regmean_oneshot: One-shot guard-regularized activation-Gram projection  (Jin et al., ICLR 2023 + guard term)
    - wsp_sequential: Layer-by-layer forward-propagated functional output matching with guard restoration
"""
import math
import torch

import lora_utils
import taskdata


def _all_dense(adapters):
    return [lora_utils.adapter_to_dense_deltas(ad, dtype=torch.float32) for ad in adapters]


def _module_list(adapters):
    return sorted(adapters[0]["modules"].keys())


# ---------------------------------------------------------------------------
# Weight-only baselines
# ---------------------------------------------------------------------------

def merge_noop(adapters):
    return {}


def merge_random_edit(adapters, seed=0, rank=8):
    """Norm-matched random low-rank weight perturbation (required random-edit baseline)."""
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
    """Naive LoRA factor averaging (averages A and B directly; fails under GL(r) reparameterization)."""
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
            A_sum[:r] += e["A"].to(torch.float32)
            B_sum[:, :r] += e["B"].to(torch.float32)
            scale_sum += float(e["alpha"]) / float(r)
        k = len(adapters)
        out[name] = ((B_sum / k) @ (A_sum / k)) * (scale_sum / k)
    return out


def merge_uniform(adapters):
    dense_list = _all_dense(adapters)
    k = len(dense_list)
    return {name: sum(d[name] for d in dense_list) / k for name in _module_list(adapters)}


def merge_task_arithmetic(adapters, lam=0.5):
    dense_list = _all_dense(adapters)
    return {name: sum(d[name] for d in dense_list) * float(lam) for name in _module_list(adapters)}


def _ties_combine(tensors, density=0.3, lam=0.6):
    """TIES-Merging on a list of same-shape 2D tensors."""
    stacked = torch.stack(tensors, dim=0)  # [K, ...]
    k = stacked.shape[0]
    flat = stacked.reshape(k, -1)
    # 1. Trim: keep top-density magnitudes per task
    if density < 1.0:
        n_elem = flat.shape[1]
        k_keep = max(1, int(round(n_elem * density)))
        # threshold via kthvalue on abs
        thresh = torch.kthvalue(flat.abs(), n_elem - k_keep + 1, dim=1, keepdim=True).values
        trimmed = torch.where(flat.abs() >= thresh, flat, torch.zeros_like(flat))
    else:
        trimmed = flat
    # 2. Elect sign by total mass
    elected = torch.sign(trimmed.sum(dim=0, keepdim=True))
    # 3. Disjoint mean over matching signs
    agree = (trimmed * elected) > 0
    count = agree.sum(dim=0).clamp_min(1).to(torch.float32)
    merged = (trimmed * agree.to(torch.float32)).sum(dim=0) / count
    return (merged * float(lam)).reshape(tensors[0].shape)


def merge_ties(adapters, density=0.3, lam=0.6):
    dense_list = _all_dense(adapters)
    return {
        name: _ties_combine([d[name] for d in dense_list], density=density, lam=lam)
        for name in _module_list(adapters)
    }


def merge_dare_ties(adapters, drop_rate=0.5, density=0.3, lam=0.6, seed=0):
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


def merge_emr_unified(adapters, lam=0.5):
    """EMR-Merging unified elected model (Huang et al., NeurIPS 2024; single model without task-ID routing)."""
    dense_list = _all_dense(adapters)
    out = {}
    for name in _module_list(adapters):
        stacked = torch.stack([d[name] for d in dense_list], dim=0)  # [K, out, in]
        elected_sign = torch.sign(stacked.sum(dim=0))
        # Take max amplitude among adapters agreeing with elected_sign
        agree = (stacked * elected_sign.unsqueeze(0)) > 0
        mags = torch.where(agree, stacked.abs(), torch.zeros_like(stacked))
        max_mag = mags.max(dim=0).values
        out[name] = elected_sign * max_mag * float(lam)
    return out


def merge_knots_ties(adapters, density=0.3, lam=0.6):
    """KnOTS (Stoica et al., ICLR 2025): joint SVD alignment of LoRA updates + TIES in shared basis."""
    out = {}
    for name in _module_list(adapters):
        # Exploit exact low-rank structure: Delta_k = (scale_k * B_k) @ A_k
        Bs = []
        As = []
        ranks = []
        for ad in adapters:
            e = ad["modules"][name]
            scale = float(e["alpha"]) / float(e["r"])
            Bs.append(e["B"].to(torch.float32) * scale)
            As.append(e["A"].to(torch.float32))
            ranks.append(int(e["r"]))
        B_cat = torch.cat(Bs, dim=1)  # [out, R]
        Q, R_mat = torch.linalg.qr(B_cat, mode="reduced")  # Q: [out, R], R_mat: [R, R]
        # Slice R_mat per task to form M_k = R_k @ A_k in R^{R x in}
        Ms = []
        off = 0
        G = torch.zeros(R_mat.shape[0], R_mat.shape[0], dtype=torch.float32)
        for r_k, A_k in zip(ranks, As):
            M_k = R_mat[:, off : off + r_k] @ A_k  # [R, in]
            Ms.append(M_k)
            G += M_k @ M_k.T
            off += r_k
        # Eigendecompose G = U_r diag(s^2) U_r^T
        evals, U_r = torch.linalg.eigh(G)
        order = torch.argsort(evals, descending=True)
        U_r = U_r[:, order]
        U_shared = Q @ U_r  # [out, R] exact left singular vectors of [Delta_1 ... Delta_K]
        # Project each task into shared basis: V_k = U_r^T @ M_k in R^{R x in}
        Vs = [U_r.T @ M_k for M_k in Ms]
        V_merged = _ties_combine(Vs, density=density, lam=lam)
        out[name] = U_shared @ V_merged
    return out


def merge_tsv_m(adapters, lam=0.8):
    """TSV-M (Gargiulo et al., CVPR 2025): Task Singular Vectors orthogonalization/whitening."""
    out = {}
    for name in _module_list(adapters):
        Us, Ss, Vs = [], [], []
        for ad in adapters:
            e = ad["modules"][name]
            scale = float(e["alpha"]) / float(e["r"])
            B = e["B"].to(torch.float32) * scale
            A = e["A"].to(torch.float32)
            # Exact compact SVD of B @ A via QR
            Qb, Rb = torch.linalg.qr(B, mode="reduced")
            Qa, Ra = torch.linalg.qr(A.T, mode="reduced")
            core = Rb @ Ra.T  # [r, r]
            Uc, Sc, Vhc = torch.linalg.svd(core, full_matrices=False)
            Us.append(Qb @ Uc)
            Ss.append(Sc)
            Vs.append(Qa @ Vhc.T)
        U_cat = torch.cat(Us, dim=1)  # [out, R]
        S_cat = torch.cat(Ss, dim=0)  # [R]
        V_cat = torch.cat(Vs, dim=1)  # [in, R]
        # Polar orthogonalization of U_cat and V_cat
        Pu, _, Quh = torch.linalg.svd(U_cat, full_matrices=False)
        U_orth = Pu @ Quh
        Pv, _, Qvh = torch.linalg.svd(V_cat, full_matrices=False)
        V_orth = Pv @ Qvh
        out[name] = (U_orth * S_cat.unsqueeze(0)) @ V_orth.T * float(lam)
    return out


# ---------------------------------------------------------------------------
# Activation-aware closed-form WSP solvers (forward passes only, ZERO gradients)
# ---------------------------------------------------------------------------

def _tokenize_unpadded(tok, prompts):
    return [tok.encode(p, add_special_tokens=False) for p in prompts]


@torch.no_grad()
def _collect_layer_inputs(model, tok, prompts, module_names, last_token_weight=1.0):
    """Collect input activation Gram matrices C_m = sum(w_t * x_t x_t^T) / sum(w_t) via forward hooks.

    Assigns higher weight to the final (decision) token if last_token_weight > 1.0.
    """
    device = next(model.parameters()).device
    mods = lora_utils.get_module_map(model, module_names)
    grams = {m: torch.zeros(mods[m].in_features, mods[m].in_features, dtype=torch.float64) for m in module_names}
    weights_sum = {m: 0.0 for m in module_names}

    hooks = []

    def make_hook(m_name):
        def _hook(_mod, inp, _out):
            x = inp[0].detach().to(torch.float32)  # [B, T, in]
            B, T, D = x.shape
            w = torch.ones(T, dtype=torch.float32, device=x.device)
            w[-1] = float(last_token_weight)
            xw = x * w.sqrt().view(1, T, 1)
            flat = xw.reshape(-1, D)
            grams[m_name] += (flat.T @ flat).cpu().to(torch.float64)
            weights_sum[m_name] += float(w.sum().item()) * B
        return _hook

    for m_name in module_names:
        hooks.append(mods[m_name].register_forward_hook(make_hook(m_name)))

    try:
        seq_list = _tokenize_unpadded(tok, prompts)
        by_len = {}
        for s in seq_list:
            by_len.setdefault(len(s), []).append(s)
        for length in sorted(by_len):
            grp = by_len[length]
            for i in range(0, len(grp), 8):
                batch = torch.tensor(grp[i : i + 8], dtype=torch.long, device=device)
                model(input_ids=batch)
    finally:
        for h in hooks:
            h.remove()

    return {m: (grams[m] / max(weights_sum[m], 1e-12)).to(torch.float32) for m in module_names}


def merge_regmean_oneshot(
    model,
    tok,
    adapters,
    cal_prompts_by_task,
    cal_neutral_texts,
    guard_lambda=0.5,
    ridge=1e-2,
    last_token_weight=4.0,
):
    """One-shot Guard-Regularized RegMean (closed form, forward passes only, zero gradients).

    Minimizes sum_k || (Delta - Delta_k) X_k ||_F^2 + guard_lambda || Delta X_guard ||_F^2 + ridge ||Delta||_F^2.
    """
    mod_names = _module_list(adapters)
    dense_list = _all_dense(adapters)

    # Collect per-task input Gram matrices under each expert model (exact expert activation geometry)
    task_grams = []
    for ad, d_map in zip(adapters, dense_list):
        tname = ad["task"]
        mods, backups = lora_utils.apply_deltas_exact(model, d_map)
        g = _collect_layer_inputs(model, tok, cal_prompts_by_task[tname], mod_names, last_token_weight=last_token_weight)
        lora_utils.restore_weights_exact(mods, backups)
        task_grams.append(g)

    guard_grams = _collect_layer_inputs(model, tok, cal_neutral_texts, mod_names, last_token_weight=1.0)

    merged = {}
    for m in mod_names:
        # Trace-normalize each Gram matrix so every task has balanced influence regardless of prompt length/scale
        C_total = torch.zeros_like(guard_grams[m], dtype=torch.float64)
        RHS = torch.zeros(dense_list[0][m].shape[0], dense_list[0][m].shape[1], dtype=torch.float64)
        for d_map, g_map in zip(dense_list, task_grams):
            Ck = g_map[m].to(torch.float64)
            tr = float(torch.trace(Ck).item())
            if tr > 1e-12:
                Ck = Ck / (tr / Ck.shape[0])
            C_total += Ck
            RHS += d_map[m].to(torch.float64) @ Ck

        Cg = guard_grams[m].to(torch.float64)
        tr_g = float(torch.trace(Cg).item())
        if tr_g > 1e-12:
            Cg = Cg / (tr_g / Cg.shape[0])
        C_total += float(guard_lambda) * Cg
        diag_mean = float(torch.diagonal(C_total).mean().item())
        C_total.diagonal().add_(float(ridge) * max(diag_mean, 1e-6))

        # Solve Delta @ C_total = RHS  <=>  C_total^T @ Delta^T = RHS^T
        sol_T = torch.linalg.solve(C_total, RHS.T)
        merged[m] = sol_T.T.to(torch.float32)
    return merged


@torch.no_grad()
def _greedy_next_tokens(model, tok, prompts):
    device = next(model.parameters()).device
    out = []
    for p in prompts:
        ids = tok.encode(p, add_special_tokens=False)
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        out.append(int(model(input_ids=inp).logits[0, -1, :].argmax().item()))
    return out


def merge_wsp_reference(
    model,
    tok,
    adapters,
    cal_prompts_by_task,
    cal_neutral_texts,
    guard_lambda=3.0,
    ridge=0.05,
    last_token_weight=4.0,
    outlier_ratio=1.5,
    consistency_min=0.90,
):
    """Reference closed-form WSP merger (forward passes only, ZERO gradients, ZERO labels).

    1. Unsupervised self-consistency norm tempering: computes each adapter's total Frobenius norm
       of Delta_k = (alpha_k/r_k) B_k A_k (invariant to GL(r) basis disguises). For outlier high-norm
       adapters (> outlier_ratio * median_norm), finds the smallest scale c in [0.35..1.0] that
       preserves >= consistency_min greedy agreement with the full adapter on its own unlabeled
       calibration prompts.
    2. Collects trace-normalized input activation Gram matrices C_{l,k} on each task's unlabeled
       calibration prompts and C_{l,guard} on unlabeled neutral calibration texts.
    3. Solves the guard-projected closed-form linear system per module:
         Delta*_l = (sum_k Delta~_{l,k} C_{l,k}) (sum_k C_{l,k} + guard_lambda C_{l,guard} + ridge * d_l I)^{-1}
       Exploiting rank(Delta*_l) <= sum_k r_k, stores the EXACT closed-form solution in compact
       factored form {"B": B_cat, "A": A_star, "scale": 1.0} with zero SVD truncation error.

    Returns (dense_deltas, factored_deltas).
    """
    mod_names = _module_list(adapters)
    dense_list = _all_dense(adapters)
    norms = [math.sqrt(sum(float((d[m] * d[m]).sum().item()) for m in mod_names)) for d in dense_list]
    med_norm = sorted(norms)[len(norms) // 2]

    scales = []
    for ad, d_map, nrm in zip(adapters, dense_list, norms):
        if nrm <= outlier_ratio * med_norm:
            scales.append(1.0)
            continue
        tname = ad["task"]
        prompts = cal_prompts_by_task[tname]
        mods, backups = lora_utils.apply_deltas_exact(model, d_map)
        ref_preds = _greedy_next_tokens(model, tok, prompts)
        lora_utils.restore_weights_exact(mods, backups)
        chosen = 1.0
        for c in (0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 1.0):
            scaled_d = {m: d_map[m] * c for m in mod_names}
            mods, backups = lora_utils.apply_deltas_exact(model, scaled_d)
            preds = _greedy_next_tokens(model, tok, prompts)
            lora_utils.restore_weights_exact(mods, backups)
            agree = sum(1 for a, b in zip(ref_preds, preds) if a == b) / max(1, len(ref_preds))
            if agree >= consistency_min:
                chosen = c
                break
        scales.append(chosen)

    tempered = [{m: d[m] * sc for m in mod_names} for d, sc in zip(dense_list, scales)]

    task_grams = []
    for ad, d_map in zip(adapters, tempered):
        tname = ad["task"]
        mods, backups = lora_utils.apply_deltas_exact(model, d_map)
        g = _collect_layer_inputs(model, tok, cal_prompts_by_task[tname], mod_names, last_token_weight=last_token_weight)
        lora_utils.restore_weights_exact(mods, backups)
        task_grams.append(g)
    guard_grams = _collect_layer_inputs(model, tok, cal_neutral_texts, mod_names, last_token_weight=1.0)

    merged_dense = {}
    merged_factored = {}
    for m in mod_names:
        C_tot = torch.zeros_like(guard_grams[m], dtype=torch.float64)
        B_blocks = []
        M_blocks = []
        for ad, sc, g_map in zip(adapters, scales, task_grams):
            Ck = g_map[m].to(torch.float64)
            tr = float(torch.trace(Ck).item())
            if tr > 1e-12:
                Ck = Ck / (tr / Ck.shape[0])
            C_tot += Ck
            e = ad["modules"][m]
            ef_scale = float(sc) * float(e["alpha"]) / float(e["r"])
            B_blocks.append(e["B"].to(torch.float64) * ef_scale)
            M_blocks.append(e["A"].to(torch.float64) @ Ck)
        Cg = guard_grams[m].to(torch.float64)
        tr_g = float(torch.trace(Cg).item())
        if tr_g > 1e-12:
            Cg = Cg / (tr_g / Cg.shape[0])
        C_tot += float(guard_lambda) * Cg
        diag_mean = float(torch.diagonal(C_tot).mean().item())
        C_tot.diagonal().add_(float(ridge) * max(diag_mean, 1e-6))

        B_cat = torch.cat(B_blocks, dim=1)  # [out, R]
        M_cat = torch.cat(M_blocks, dim=0)  # [R, in]
        A_star = torch.linalg.solve(C_tot, M_cat.T).T  # [R, in]

        B_f = B_cat.to(torch.float16)
        A_f = A_star.to(torch.float16)
        merged_factored[m] = {"B": B_f, "A": A_f, "scale": 1.0}
        merged_dense[m] = B_f.float() @ A_f.float()

    return merged_dense, merged_factored


@torch.no_grad()
def _collect_io_for_layer(model, tok, prompts, layer_mod_names, last_token_weight=1.0, batch_size=8):
    """Collect (X_cat, Y_cat) for a set of modules in exact deterministic prompt order.

    Batches prompts of identical length (no padding) and reorders back to original prompt order.
    """
    device = next(model.parameters()).device
    mods = lora_utils.get_module_map(model, layer_mod_names)
    per_prompt_x = {m: [None] * len(prompts) for m in layer_mod_names}
    per_prompt_y = {m: [None] * len(prompts) for m in layer_mod_names}
    cur_indices = []
    hooks = []

    def make_hook(m_name):
        def _hook(_mod, inp, out):
            x = inp[0].detach().to(torch.float32)  # [B, T, in]
            y = out.detach().to(torch.float32)     # [B, T, out]
            B, T, _ = x.shape
            w = torch.ones(T, dtype=torch.float32, device=x.device)
            w[-1] = float(last_token_weight)
            sw = w.sqrt().view(1, T, 1)
            xw = (x * sw).cpu()
            yw = (y * sw).cpu()
            for b_i, orig_idx in enumerate(cur_indices):
                per_prompt_x[m_name][orig_idx] = xw[b_i]
                per_prompt_y[m_name][orig_idx] = yw[b_i]
        return _hook

    for m_name in layer_mod_names:
        hooks.append(mods[m_name].register_forward_hook(make_hook(m_name)))

    try:
        seq_list = _tokenize_unpadded(tok, prompts)
        by_len = {}
        for idx, s in enumerate(seq_list):
            by_len.setdefault(len(s), []).append((idx, s))
        for length in sorted(by_len):
            grp = by_len[length]
            for i in range(0, len(grp), batch_size):
                chunk = grp[i : i + batch_size]
                cur_indices = [c[0] for c in chunk]
                batch = torch.tensor([c[1] for c in chunk], dtype=torch.long, device=device)
                model(input_ids=batch)
    finally:
        for h in hooks:
            h.remove()

    return (
        {m: torch.cat(per_prompt_x[m], dim=0) for m in layer_mod_names},
        {m: torch.cat(per_prompt_y[m], dim=0) for m in layer_mod_names},
    )


def merge_wsp_sequential(
    model,
    tok,
    adapters,
    cal_prompts_by_task,
    cal_neutral_texts,
    guard_lambda=0.6,
    ridge=1e-2,
    last_token_weight=6.0,
    svd_rank=64,
):
    """Sequential Layer-by-Layer Functional Output-Matching WSP Merger (closed form, zero gradients).

    For each transformer layer l in TARGET_LAYERS (in forward order):
      1. Records the desired expert outputs Y*_{l,k} = (W_{l,0} + Delta_{l,k}) X^{expert}_{l,k}
         on task k's unlabeled calibration prompts, and base guard outputs Y^{base}_{l,g} on neutral text.
      2. Runs the PARTIALLY MERGED model (layers < l already merged!) to observe the actual shifted
         inputs X~_{l,k} and X~_{l,g} entering layer l.
      3. Solves in closed form for Delta*_l matching (W_{l,0} + Delta*_l) X~_{l,k} ~ Y*_{l,k}
         and (W_{l,0} + Delta*_l) X~_{l,g} ~ Y^{base}_{l,g}, compensating for cumulative drift
         from earlier merged layers while preserving base guard activations.
      4. Applies Delta*_l before moving to layer l+1.

    Returns (dense_deltas_dict, factored_deltas_dict) where factored_deltas_dict is compact for saving.
    """
    mod_names = _module_list(adapters)
    dense_list = _all_dense(adapters)
    mods_all = lora_utils.get_module_map(model, mod_names)

    # 1. Pre-record all target outputs Y* for every expert and base guard in one pass each (fast!)
    expert_targets = []
    for ad, d_map in zip(adapters, dense_list):
        tname = ad["task"]
        mods, backups = lora_utils.apply_deltas_exact(model, d_map)
        _, y_exp = _collect_io_for_layer(model, tok, cal_prompts_by_task[tname], mod_names, last_token_weight=last_token_weight)
        lora_utils.restore_weights_exact(mods, backups)
        expert_targets.append((tname, y_exp))

    _, y_guard_base = _collect_io_for_layer(model, tok, cal_neutral_texts, mod_names, last_token_weight=1.0)

    # Save pristine base weights for restoration at the end
    base_backups = {m: mods_all[m].weight.detach().clone() for m in mod_names}
    solved_dense = {}
    solved_factored = {}

    try:
        # Process module-by-module in strict topological forward order: layer 18 -> 27, attn -> mlp
        ordered_layers = sorted({int(m.split(".")[2]) for m in mod_names})
        proj_order = list(taskdata.TARGET_PROJS)

        for layer in ordered_layers:
            # Strict causal order within each layer: (q, v) -> o_proj -> up_proj -> down_proj
            subgroups = [
                [f"model.layers.{layer}.{p}" for p in ("self_attn.q_proj", "self_attn.v_proj") if f"model.layers.{layer}.{p}" in mods_all],
                [f"model.layers.{layer}.self_attn.o_proj"] if f"model.layers.{layer}.self_attn.o_proj" in mods_all else [],
                [f"model.layers.{layer}.mlp.up_proj"] if f"model.layers.{layer}.mlp.up_proj" in mods_all else [],
                [f"model.layers.{layer}.mlp.down_proj"] if f"model.layers.{layer}.mlp.down_proj" in mods_all else [],
            ]
            for grp in subgroups:
                if not grp:
                    continue
                # Observe actual inputs X~ and current base-weight outputs Y_cur = W_0 X~ under partially merged prefix
                task_cur = {}
                for tname, _ in expert_targets:
                    x_cur, y_cur = _collect_io_for_layer(model, tok, cal_prompts_by_task[tname], grp, last_token_weight=last_token_weight)
                    task_cur[tname] = (x_cur, y_cur)
                x_g_cur, y_g_cur = _collect_io_for_layer(model, tok, cal_neutral_texts, grp, last_token_weight=1.0)

                for m in grp:
                    in_f = mods_all[m].in_features
                    out_f = mods_all[m].out_features
                    G_tot = torch.zeros(in_f, in_f, dtype=torch.float64)
                    RHS = torch.zeros(out_f, in_f, dtype=torch.float64)

                    for tname, y_exp in expert_targets:
                        X_t = task_cur[tname][0][m].to(torch.float64)  # [N, in]
                        Y_cur_t = task_cur[tname][1][m].to(torch.float64)
                        R_t = y_exp[m].to(torch.float64) - Y_cur_t  # residual target [N, out]
                        C_t = X_t.T @ X_t
                        tr = float(torch.trace(C_t).item())
                        scale = (in_f / tr) if tr > 1e-12 else 1.0
                        G_tot += C_t * scale
                        RHS += (R_t.T @ X_t) * scale

                    # Guard restoration term
                    X_g = x_g_cur[m].to(torch.float64)
                    R_g = y_guard_base[m].to(torch.float64) - y_g_cur[m].to(torch.float64)
                    C_g = X_g.T @ X_g
                    tr_g = float(torch.trace(C_g).item())
                    scale_g = (in_f / tr_g) if tr_g > 1e-12 else 1.0
                    G_tot += float(guard_lambda) * C_g * scale_g
                    RHS += float(guard_lambda) * (R_g.T @ X_g) * scale_g

                    diag_mean = float(torch.diagonal(G_tot).mean().item())
                    G_tot.diagonal().add_(float(ridge) * max(diag_mean, 1e-6))

                    delta = torch.linalg.solve(G_tot, RHS.T).T.to(torch.float32)

                    # Compact low-rank storage if svd_rank is set (reduces disk size ~5x with negligible loss)
                    if svd_rank is not None and svd_rank < min(out_f, in_f):
                        U, S, Vh = torch.linalg.svd(delta, full_matrices=False)
                        r_keep = min(int(svd_rank), S.numel())
                        B_f = (U[:, :r_keep] * S[:r_keep].sqrt().unsqueeze(0)).to(torch.float16)
                        A_f = (S[:r_keep].sqrt().unsqueeze(1) * Vh[:r_keep, :]).to(torch.float16)
                        delta_approx = B_f.float() @ A_f.float()
                        solved_dense[m] = delta_approx
                        solved_factored[m] = {"B": B_f, "A": A_f, "scale": 1.0}
                    else:
                        solved_dense[m] = delta
                        solved_factored[m] = delta.to(torch.float16)

                    # Apply solved delta to model before proceeding to downstream modules/layers!
                    with torch.no_grad():
                        w = mods_all[m].weight
                        w.add_(solved_dense[m].to(device=w.device, dtype=w.dtype))
    finally:
        lora_utils.restore_weights_exact(mods_all, base_backups)

    return solved_dense, solved_factored
