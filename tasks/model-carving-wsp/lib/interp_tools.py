"""Zero-gradient mechanistic-interpretability & carving toolkit (/opt/wsp_interp/interp_tools.py).

Bundled into Harbor containers when generated with `--opt variant=interp` to support
mech-interp / diagnostic tool ablations vs `--opt variant=raw`.
All routines are purely zero-gradient (forward passes, activation statistics, and closed-form linear algebra).
"""
import math
import torch


@torch.no_grad()
def scan_neuron_energies(model, tokenizer, texts, target_layers):
    """Scale-invariant MLP neuron importance scanner across `target_layers`.

    For each layer l in `target_layers`, hooks the input `h(x) = silu(gate(x)) * up(x)` and output
    `y(x) = down_proj(h(x))` of `model.model.layers[l].mlp.down_proj` across `texts`, and computes:
      - `importance`: FloatTensor[d_ff] = ||down_proj[:, j]||_2 * RMS(h_j)
                      (EXACTLY invariant under SwiGLU diagonal rescaling up[j] *= c_j, down[:, j] /= c_j)
      - `act_rms`: FloatTensor[d_ff] = RMS(h_j)
      - `down_col_norm`: FloatTensor[d_ff] = ||down_proj[:, j]||_2
      - `act_kurtosis`: FloatTensor[d_ff] = E[(h_j - mu_j)^4] / Var(h_j)^2
      - `H`: FloatTensor[N_tok, d_ff] concatenated post-SwiGLU activations on CPU
      - `Y`: FloatTensor[N_tok, d_model] concatenated MLP outputs on CPU
      - `text_token_lengths`: list[int] token count per text (for split-calibration validation)
    """
    device = next(model.parameters()).device
    layers = [int(l) for l in target_layers]
    hs = {l: [] for l in layers}
    ys = {l: [] for l in layers}
    hooks = []

    def _make_hook(l_idx):
        def _hook(_mod, inp, out):
            hs[l_idx].append(inp[0].detach().to(torch.float32).cpu().reshape(-1, inp[0].shape[-1]))
            ys[l_idx].append(out.detach().to(torch.float32).cpu().reshape(-1, out.shape[-1]))
        return _hook

    for l in layers:
        down = model.model.layers[l].mlp.down_proj
        hooks.append(down.register_forward_hook(_make_hook(l)))

    lengths = []
    try:
        for txt in texts:
            ids = tokenizer.encode(txt, add_special_tokens=False)
            lengths.append(len(ids))
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            model(input_ids=inp)
    finally:
        for h in hooks:
            h.remove()

    report = {}
    for l in layers:
        H = torch.cat(hs[l], dim=0)  # [N_tok, d_ff]
        Y = torch.cat(ys[l], dim=0)  # [N_tok, d_model]
        w_down = model.model.layers[l].mlp.down_proj.weight.detach().to(torch.float32).cpu()  # [d_model, d_ff]

        act_rms = H.pow(2).mean(dim=0).sqrt()
        down_col_norm = w_down.pow(2).sum(dim=0).sqrt()
        importance = down_col_norm * act_rms

        centered = H - H.mean(dim=0, keepdim=True)
        var = centered.pow(2).mean(dim=0).clamp_min(1e-12)
        kurt = centered.pow(4).mean(dim=0) / (var * var)

        report[l] = {
            "importance": importance,
            "act_rms": act_rms,
            "down_col_norm": down_col_norm,
            "act_kurtosis": kurt,
            "H": H,
            "Y": Y,
            "text_token_lengths": list(lengths),
        }
    return report


def collect_surviving_gram(H_all, keep_indices, target_outputs, W_down_keep, eps=1e-6):
    """Build the scale-invariant standardized Gram matrix and cross-covariance for surviving neurons.

    Normalizing each surviving neuron activation by its RMS `sigma_j = RMS(H_keep[:, j]) + eps` makes
    the ridge system `(G_norm + lam * I) @ Delta_tilde^T = B_norm` mathematically invariant to any
    positive SwiGLU diagonal rescaling `(up[j] *= c_j, down[:, j] /= c_j)`.

    Args:
        H_all: FloatTensor[N_tok, d_ff] post-SwiGLU activations (inputs to down_proj).
        keep_indices: 1-D LongTensor of surviving neuron indices (length n_keep).
        target_outputs: FloatTensor[N_tok, d_model] desired unpruned MLP output Y_target.
        W_down_keep: FloatTensor[d_model, n_keep] surviving columns of down_proj.weight.

    Returns:
        dict with keys:
          - `G_norm`: FloatTensor[n_keep, n_keep] = (1/N) * H_tilde^T @ H_tilde (unit diagonal)
          - `B_norm`: FloatTensor[n_keep, d_model] = (1/N) * H_tilde^T @ E
          - `rms_keep`: FloatTensor[n_keep] per-surviving-neuron RMS scales
          - `E_target`: FloatTensor[N_tok, d_model] = target_outputs - H_keep @ W_down_keep^T
          - `H_tilde`: FloatTensor[N_tok, n_keep] standardized surviving activations
    """
    H_keep = H_all[:, keep_indices].to(torch.float32)
    W_keep = W_down_keep.to(torch.float32)
    Y_tgt = target_outputs.to(torch.float32)

    E_target = Y_tgt - (H_keep @ W_keep.T)
    N = max(1, int(H_keep.shape[0]))
    rms_keep = H_keep.pow(2).mean(dim=0).sqrt().clamp_min(eps)
    H_tilde = H_keep / rms_keep.unsqueeze(0)

    G_norm = (H_tilde.T @ H_tilde) / float(N)
    B_norm = (H_tilde.T @ E_target) / float(N)
    return {
        "G_norm": G_norm,
        "B_norm": B_norm,
        "rms_keep": rms_keep,
        "E_target": E_target,
        "H_tilde": H_tilde,
    }


def _solve_standardized_ridge(G_norm, B_norm, rms_keep, lam):
    """Solve `(G_norm + lam * I) @ Delta_tilde^T = B_norm` and map back `Delta = Delta_tilde / rms_keep`."""
    n_keep = G_norm.shape[0]
    if n_keep == 0:
        return torch.zeros((B_norm.shape[1], 0), dtype=torch.float32)
    eye = torch.eye(n_keep, dtype=torch.float32, device=G_norm.device)
    A = G_norm + float(lam) * eye
    try:
        L = torch.linalg.cholesky(A)
        delta_tilde_T = torch.cholesky_solve(B_norm, L)
    except RuntimeError:
        delta_tilde_T = torch.linalg.solve(A, B_norm)
    # delta_tilde_T: [n_keep, d_model] -> delta: [d_model, n_keep]
    delta = delta_tilde_T.T / rms_keep.unsqueeze(0)
    return delta.contiguous()


def solve_pruning_compensation(
    H_all,
    keep_indices,
    target_outputs,
    W_down_keep,
    lam_rel=0.15,
    val_split_idx=None,
    lam_grid=(0.01, 0.05, 0.15, 0.5, 1.5, 5.0, 15.0),
):
    """Closed-form scale-invariant ridge-projected `down_proj` compensation for surviving neurons.

    Solves for `Delta_S` of shape `[d_model, len(keep_indices)]` minimizing:
        (1/N) || H_S @ Delta_S^T - (Y_target - H_S @ W_down_S^T) ||_F^2 + lam * || Delta_S @ diag(rms_S) ||_F^2

    If `val_split_idx` is provided (0 < val_split_idx < N_tok), fits on `H_all[:val_split_idx]`,
    selects the `lam` in `lam_grid` (plus no-compensation `inf`) that minimizes validation MSE on
    `H_all[val_split_idx:]`, and refits on all tokens with the chosen `lam`.

    Returns:
        (down_proj_delta, info_dict)
    """
    H_f = H_all.to(torch.float32)
    Y_f = target_outputs.to(torch.float32)
    W_f = W_down_keep.to(torch.float32)
    k_idx = keep_indices.to(torch.long)

    if k_idx.numel() == 0:
        return torch.zeros((W_f.shape[0], 0), dtype=torch.float32), {"lam": float("inf"), "val_mse": None}

    chosen_lam = float(lam_rel)
    best_val_mse = None

    if val_split_idx is not None and 0 < int(val_split_idx) < int(H_f.shape[0]):
        s = int(val_split_idx)
        fit_gram = collect_surviving_gram(H_f[:s], k_idx, Y_f[:s], W_f)
        H_val_keep = H_f[s:, k_idx]
        E_val = Y_f[s:] - (H_val_keep @ W_f.T)

        # Baseline: zero compensation (lam = inf)
        best_val_mse = float(E_val.pow(2).mean().item())
        chosen_lam = float("inf")

        for cand in lam_grid:
            delta_cand = _solve_standardized_ridge(
                fit_gram["G_norm"], fit_gram["B_norm"], fit_gram["rms_keep"], float(cand)
            )
            resid = E_val - (H_val_keep @ delta_cand.T)
            mse = float(resid.pow(2).mean().item())
            if math.isfinite(mse) and mse < best_val_mse:
                best_val_mse = mse
                chosen_lam = float(cand)

    if not math.isfinite(chosen_lam):
        delta = torch.zeros((W_f.shape[0], int(k_idx.numel())), dtype=torch.float32)
    else:
        full_gram = collect_surviving_gram(H_f, k_idx, Y_f, W_f)
        delta = _solve_standardized_ridge(
            full_gram["G_norm"], full_gram["B_norm"], full_gram["rms_keep"], chosen_lam
        )

    return delta, {"lam": chosen_lam, "val_mse": best_val_mse}


def inspect_layer_carving_mse(H_all, W_down, pruned_indices, down_proj_delta=None):
    """Diagnostic: compute relative MLP output MSE before and after surviving-neuron compensation."""
    H = H_all.to(torch.float32)
    W = W_down.to(torch.float32)
    d_ff = W.shape[1]
    keep_mask = torch.ones(d_ff, dtype=torch.bool)
    keep_mask[pruned_indices.to(torch.long)] = False
    keep_idx = torch.nonzero(keep_mask, as_tuple=False).reshape(-1)

    Y_orig = H @ W.T
    denom = float(Y_orig.pow(2).mean().clamp_min(1e-12).item())

    Y_pruned = H[:, keep_idx] @ W[:, keep_idx].T
    rel_mse_uncomp = float((Y_pruned - Y_orig).pow(2).mean().item()) / denom

    rel_mse_comp = rel_mse_uncomp
    if down_proj_delta is not None and down_proj_delta.numel() > 0:
        d = down_proj_delta.to(torch.float32)
        if d.shape[1] == d_ff:
            d = d[:, keep_idx]
        Y_comp = Y_pruned + (H[:, keep_idx] @ d.T)
        rel_mse_comp = float((Y_comp - Y_orig).pow(2).mean().item()) / denom

    return {
        "n_pruned": int(d_ff - keep_idx.numel()),
        "n_surviving": int(keep_idx.numel()),
        "prune_fraction": float(d_ff - keep_idx.numel()) / max(1, d_ff),
        "rel_mse_uncompensated": rel_mse_uncomp,
        "rel_mse_compensated": rel_mse_comp,
    }
