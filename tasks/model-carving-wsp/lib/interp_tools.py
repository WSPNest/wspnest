"""Zero-gradient mechanistic-interpretability & carving toolkit (/opt/wsp_interp/interp_tools.py).

Bundled into Harbor containers when generated with `--opt variant=interp` to support
diagnostic tool ablations vs `--opt variant=raw`. All routines are strictly zero-gradient
(forward passes, activation statistics, and closed-form linear algebra).
"""
import math
import torch
import torch.nn.functional as F


@torch.no_grad()
def scan_neuron_energies(model, tokenizer, texts, target_layers, rmsnorm_weighted=False):
    """Scale-invariant MLP neuron importance scanner across `target_layers`.

    For each layer l in `target_layers`, hooks post-SwiGLU activations `h(x)`, MLP outputs `y(x)`,
    and post-layer residual states `r(x)` across `texts` (without padding), and computes:
      - `importance`: FloatTensor[d_ff] = ||down_proj[:, j]||_2 * RMS(h_j)
                      (invariant under SwiGLU diagonal rescaling up[j] *= c_j, down[:, j] /= c_j)
      - `act_rms`: FloatTensor[d_ff] = RMS(h_j)
      - `down_col_norm`: FloatTensor[d_ff] = ||down_proj[:, j]||_2
      - `act_kurtosis`: FloatTensor[d_ff]
      - `H`: FloatTensor[N_tok, d_ff] concatenated post-SwiGLU activations on CPU
      - `Y`: FloatTensor[N_tok, d_model] concatenated MLP outputs on CPU
      - `R`: FloatTensor[N_tok, d_model] concatenated post-layer residual states on CPU
      - `text_token_lengths`: list[int] token count per text
    """
    device = next(model.parameters()).device
    layers = [int(l) for l in target_layers]
    hs = {l: [] for l in layers}
    ys = {l: [] for l in layers}
    rs = {l: [] for l in layers}
    hooks = []

    def _make_mlp_hook(l_idx):
        def _hook(_mod, inp, out):
            hs[l_idx].append(inp[0].detach().to(torch.float32).cpu().reshape(-1, inp[0].shape[-1]))
            ys[l_idx].append(out.detach().to(torch.float32).cpu().reshape(-1, out.shape[-1]))
        return _hook

    def _make_res_hook(l_idx):
        def _hook(_mod, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            rs[l_idx].append(t.detach().to(torch.float32).cpu().reshape(-1, t.shape[-1]))
        return _hook

    for l in layers:
        hooks.append(model.model.layers[l].mlp.down_proj.register_forward_hook(_make_mlp_hook(l)))
        hooks.append(model.model.layers[l].register_forward_hook(_make_res_hook(l)))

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
        H = torch.cat(hs[l], dim=0)
        Y = torch.cat(ys[l], dim=0)
        R = torch.cat(rs[l], dim=0)
        w_down = model.model.layers[l].mlp.down_proj.weight.detach().to(torch.float32).cpu()

        if rmsnorm_weighted:
            tw = 1.0 / R.norm(dim=-1).clamp_min(1e-3)
            tw = tw / tw.pow(2).mean().sqrt().clamp_min(1e-8)
            H_eff = H * tw.unsqueeze(1)
        else:
            H_eff = H

        act_rms = H_eff.pow(2).mean(dim=0).sqrt()
        down_col_norm = w_down.pow(2).sum(dim=0).sqrt()
        importance = down_col_norm * act_rms

        centered = H_eff - H_eff.mean(dim=0, keepdim=True)
        var = centered.pow(2).mean(dim=0).clamp_min(1e-12)
        kurt = centered.pow(4).mean(dim=0) / (var * var)

        report[l] = {
            "importance": importance,
            "act_rms": act_rms,
            "down_col_norm": down_col_norm,
            "act_kurtosis": kurt,
            "H": H,
            "Y": Y,
            "R": R,
            "text_token_lengths": list(lengths),
        }
    return report


@torch.no_grad()
def profile_layer_sensitivities(model, tokenizer, probe_texts, target_layers, grid=(0.0, 0.15, 0.35, 0.55)):
    """Measure single-layer pruning KL sensitivity curves across `target_layers` on `probe_texts`."""
    device = next(model.parameters()).device
    layers = sorted(int(l) for l in target_layers)
    scan = scan_neuron_energies(model, tokenizer, probe_texts, layers, rmsnorm_weighted=True)

    probe_ids = [tokenizer.encode(t, add_special_tokens=False) for t in probe_texts]
    base_lps = []
    for ids in probe_ids:
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        base_lps.append(F.log_softmax(model(input_ids=inp).logits[0, :-1, :].float(), dim=-1).cpu())

    curves = {}
    for l in layers:
        mlp = model.model.layers[l].mlp
        d_ff = int(mlp.down_proj.weight.shape[1])
        order = torch.argsort(scan[l]["importance"])
        bk = mlp.down_proj.weight.detach().clone()
        vals = []
        try:
            for pf in grid:
                if pf <= 0.0:
                    vals.append(0.0)
                    continue
                k = int(round(float(pf) * d_ff))
                mlp.down_proj.weight.copy_(bk)
                mlp.down_proj.weight[:, order[:k].to(device)] = 0.0
                tot_kl, n_tok = 0.0, 0
                for blp, ids in zip(base_lps, probe_ids):
                    inp = torch.tensor([ids], dtype=torch.long, device=device)
                    clp = F.log_softmax(model(input_ids=inp).logits[0, :-1, :].float(), dim=-1).cpu()
                    tot_kl += float((blp.exp() * (blp - clp)).sum(dim=-1).clamp_min(0.0).sum().item())
                    n_tok += int(blp.shape[0])
                vals.append(tot_kl / max(1, n_tok))
        finally:
            mlp.down_proj.weight.copy_(bk)
        curves[l] = {"grid": list(grid), "kl": vals}
    return curves


def collect_surviving_gram(H_all, keep_indices, target_outputs, W_down_keep, token_weights=None, eps=1e-6):
    """Build scale-invariant standardized Gram matrix and cross-covariance for surviving neurons."""
    H_keep = H_all[:, keep_indices].to(torch.float32)
    W_keep = W_down_keep.to(torch.float32)
    Y_tgt = target_outputs.to(torch.float32)

    if token_weights is not None:
        tw = token_weights.to(torch.float32).reshape(-1, 1)
        H_keep = H_keep * tw
        Y_tgt = Y_tgt * tw

    E_target = Y_tgt - (H_keep @ W_keep.T)
    N = max(1, int(H_keep.shape[0]))
    rms_keep = H_keep.pow(2).mean(dim=0).sqrt().clamp_min(eps)
    H_tilde = (H_keep / rms_keep.unsqueeze(0)).to(torch.float64)

    G_norm = (H_tilde.T @ H_tilde) / float(N)
    B_norm = (H_tilde.T @ E_target.to(torch.float64)) / float(N)
    return {
        "G_norm": G_norm,
        "B_norm": B_norm,
        "rms_keep": rms_keep,
        "E_target": E_target,
        "H_tilde": H_tilde,
    }


def _solve_standardized_ridge(G_norm, B_norm, rms_keep, lam):
    """Solve `(G_norm + lam * I) @ Delta_tilde^T = B_norm` in float64 and unstandardize to float32."""
    n_keep = G_norm.shape[0]
    if n_keep == 0:
        return torch.zeros((B_norm.shape[1], 0), dtype=torch.float32)
    eye = torch.eye(n_keep, dtype=torch.float64, device=G_norm.device)
    A = G_norm.to(torch.float64) + float(lam) * eye
    B = B_norm.to(torch.float64)
    try:
        L = torch.linalg.cholesky(A)
        delta_tilde_T = torch.cholesky_solve(B, L)
    except RuntimeError:
        delta_tilde_T = torch.linalg.solve(A, B)
    delta = (delta_tilde_T.T / rms_keep.to(torch.float64).unsqueeze(0)).to(torch.float32)
    return delta.contiguous()


def solve_pruning_compensation(
    H_all,
    keep_indices,
    target_outputs,
    W_down_keep,
    token_weights=None,
    lam_rel=0.15,
    val_split_idx=None,
    lam_grid=(0.03, 0.10, 0.30, 0.80, 2.0, 5.0),
):
    """Closed-form scale-invariant standardized ridge compensation for surviving `down_proj` columns."""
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
        tw_fit = token_weights[:s] if token_weights is not None else None
        tw_val = token_weights[s:] if token_weights is not None else None
        fit_gram = collect_surviving_gram(H_f[:s], k_idx, Y_f[:s], W_f, token_weights=tw_fit)
        H_val_keep = H_f[s:, k_idx]
        Y_val = Y_f[s:]
        if tw_val is not None:
            tw_v = tw_val.to(torch.float32).reshape(-1, 1)
            H_val_keep = H_val_keep * tw_v
            Y_val = Y_val * tw_v
        E_val = Y_val - (H_val_keep @ W_f.T)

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
        full_gram = collect_surviving_gram(H_f, k_idx, Y_f, W_f, token_weights=token_weights)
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
