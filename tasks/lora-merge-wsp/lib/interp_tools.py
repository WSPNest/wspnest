"""Zero-gradient Mechanistic Interpretability Toolkit for WSPNest.

Designed to work standalone (only `torch`, `numpy`, `transformers` — no `wspnest`
imports) so it can be bundled directly into `/opt/wsp_interp/interp_tools.py`
inside Harbor containers (`variant=interp`).

Every public analysis function is wrapped in `@torch.no_grad()` and performs
strictly forward-only / analytical weight-space computations (zero gradients,
zero autograd, zero optimizers).
"""
from __future__ import annotations

import inspect
import re
from typing import Any, Callable, Sequence

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Internal architecture & tensor helpers
# ---------------------------------------------------------------------------

def _get_backbone(model: torch.nn.Module) -> torch.nn.Module:
    for attr in ("model", "transformer", "gpt_neox"):
        if hasattr(model, attr):
            return getattr(model, attr)
    return model


def _get_layers(model: torch.nn.Module) -> torch.nn.ModuleList:
    backbone = _get_backbone(model)
    for attr in ("layers", "h", "blocks"):
        if hasattr(backbone, attr):
            return getattr(backbone, attr)
    raise AttributeError(f"Could not locate transformer layer list on {type(model).__name__}")


def _get_final_norm(model: torch.nn.Module) -> torch.nn.Module | None:
    backbone = _get_backbone(model)
    for attr in ("norm", "ln_f", "final_layer_norm"):
        if hasattr(backbone, attr):
            return getattr(backbone, attr)
    return None


def _get_lm_head(model: torch.nn.Module) -> torch.nn.Module:
    if hasattr(model, "lm_head"):
        return model.lm_head
    if hasattr(model, "get_output_embeddings"):
        emb = model.get_output_embeddings()
        if emb is not None:
            return emb
    raise AttributeError(f"Could not locate lm_head on {type(model).__name__}")


def _get_embed_tokens(model: torch.nn.Module) -> torch.nn.Module:
    backbone = _get_backbone(model)
    if hasattr(backbone, "embed_tokens"):
        return backbone.embed_tokens
    if hasattr(model, "get_input_embeddings"):
        emb = model.get_input_embeddings()
        if emb is not None:
            return emb
    raise AttributeError(f"Could not locate input embeddings on {type(model).__name__}")


def _model_device(model: torch.nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _get_head_info(model: torch.nn.Module, layer: torch.nn.Module) -> tuple[int, int, int]:
    """Return `(num_attention_heads, num_key_value_heads, head_dim)` safely (handles Qwen3)."""
    attn = layer.self_attn
    cfg = getattr(model, "config", None)
    num_heads = int(
        getattr(cfg, "num_attention_heads", None)
        or getattr(attn, "num_heads", None)
        or 1
    )
    num_kv_heads = int(
        getattr(cfg, "num_key_value_heads", None)
        or getattr(attn, "num_key_value_heads", None)
        or num_heads
    )
    if hasattr(attn, "o_proj") and hasattr(attn.o_proj, "in_features"):
        head_dim = int(attn.o_proj.in_features // num_heads)
    else:
        head_dim = int(getattr(cfg, "head_dim", None) or (getattr(cfg, "hidden_size", num_heads) // num_heads))
    return num_heads, num_kv_heads, head_dim


def _tokenize_prompt(tok: Any, prompt: str | torch.Tensor | Sequence[int], device: torch.device) -> torch.Tensor:
    """Return `input_ids` tensor of shape `(1, seq_len)` on `device` without padding."""
    if isinstance(prompt, torch.Tensor):
        ids = prompt.to(device=device, dtype=torch.long)
        return ids.unsqueeze(0) if ids.ndim == 1 else ids
    if isinstance(prompt, (list, tuple)) and prompt and isinstance(prompt[0], int):
        return torch.tensor([list(prompt)], dtype=torch.long, device=device)
    encoded = tok(prompt, return_tensors="pt")
    ids = encoded["input_ids"] if isinstance(encoded, dict) else encoded.input_ids
    return ids.to(device=device, dtype=torch.long)


def _decode_token(tok: Any, token_id: int) -> str:
    try:
        return str(tok.decode([int(token_id)]))
    except Exception:
        return f"<id:{int(token_id)}>"


def _resolve_token_id(tok: Any, token_or_id: int | str) -> int:
    if isinstance(token_or_id, (int, np.integer)):
        return int(token_or_id)
    ids = tok.encode(str(token_or_id), add_special_tokens=False)
    if not ids:
        raise ValueError(f"Token string {token_or_id!r} encoded to empty token list")
    return int(ids[0])


def _normalize_module_name(name: str) -> str:
    return name[:-7] if name.endswith(".weight") else name


def _materialize_delta(val: Any, ref_weight: torch.Tensor) -> torch.Tensor:
    """Convert dense tensor or factored dict `{B, A, scale}` into a delta matching `ref_weight`."""
    if isinstance(val, dict) and "B" in val and "A" in val:
        B = torch.as_tensor(val["B"], device=ref_weight.device, dtype=torch.float32)
        A = torch.as_tensor(val["A"], device=ref_weight.device, dtype=torch.float32)
        if "scale" in val:
            scale = float(val["scale"])
        elif "alpha" in val and "r" in val:
            scale = float(val["alpha"]) / float(val["r"])
        else:
            scale = 1.0
        delta = scale * (B @ A)
    else:
        delta = torch.as_tensor(val, device=ref_weight.device)
    return delta.to(device=ref_weight.device, dtype=ref_weight.dtype)


# ---------------------------------------------------------------------------
# 1. Logit Lens & 2. Neuron Logit Lens
# ---------------------------------------------------------------------------

@torch.no_grad()
def logit_lens(
    model: torch.nn.Module,
    tok: Any,
    vector: torch.Tensor | np.ndarray,
    top_k: int = 10,
    apply_norm: bool = True,
) -> dict[str, Any]:
    """Project a residual-stream vector through final RMSNorm + `lm_head`.

    Args:
        model: CausalLM transformer model.
        tok: Matching tokenizer.
        vector: Residual-stream vector of shape `(hidden_size,)` or `(1, hidden_size)`.
        top_k: Number of top promoted and top suppressed tokens to return.
        apply_norm: Whether to pass `vector` through `model.model.norm` before `lm_head`.

    Returns:
        Dict with keys `"logits"` (1-D float32 CPU tensor), `"promoted"`, and `"suppressed"`.
    """
    lm_head = _get_lm_head(model)
    final_norm = _get_final_norm(model)
    device = lm_head.weight.device
    dtype = lm_head.weight.dtype

    vec = torch.as_tensor(vector, device=device, dtype=dtype)
    if vec.ndim == 2 and vec.shape[0] == 1:
        vec = vec.squeeze(0)
    if vec.ndim != 1:
        raise ValueError(f"Expected 1-D residual vector, got shape {tuple(vec.shape)}")

    h = vec.unsqueeze(0)
    if apply_norm and final_norm is not None:
        h = final_norm(h)
    logits = lm_head(h).squeeze(0).float()

    k = min(int(top_k), int(logits.numel()))
    top_vals, top_idx = torch.topk(logits, k=k, largest=True)
    bot_vals, bot_idx = torch.topk(logits, k=k, largest=False)

    promoted = [
        {"token_id": int(i), "token": _decode_token(tok, int(i)), "logit": float(v)}
        for v, i in zip(top_vals.tolist(), top_idx.tolist())
    ]
    suppressed = [
        {"token_id": int(i), "token": _decode_token(tok, int(i)), "logit": float(v)}
        for v, i in zip(bot_vals.tolist(), bot_idx.tolist())
    ]
    return {
        "logits": logits.detach().cpu(),
        "promoted": promoted,
        "suppressed": suppressed,
    }


@torch.no_grad()
def neuron_logit_lens(
    model: torch.nn.Module,
    tok: Any,
    layer_idx: int,
    neuron_idx: int,
    top_k: int = 10,
    apply_norm: bool = True,
) -> dict[str, Any]:
    """Apply `logit_lens` to column `neuron_idx` of `layers[layer_idx].mlp.down_proj`."""
    layer = _get_layers(model)[int(layer_idx)]
    w_down = layer.mlp.down_proj.weight  # (hidden_size, intermediate_size)
    col = w_down[:, int(neuron_idx)].detach()
    res = logit_lens(model, tok, col, top_k=top_k, apply_norm=apply_norm)
    res["layer_idx"] = int(layer_idx)
    res["neuron_idx"] = int(neuron_idx)
    res["norm"] = float(col.float().norm().item())
    return res


# ---------------------------------------------------------------------------
# 3. Direct Logit Attribution (Exact Per-Layer Attention & MLP Decomposition)
# ---------------------------------------------------------------------------

@torch.no_grad()
def direct_logit_attribution(
    model: torch.nn.Module,
    tok: Any,
    prompt: str | torch.Tensor | Sequence[int],
    target_token_id: int | str,
    foil_token_id: int | str | None = None,
) -> dict[str, Any]:
    """Compute exact per-layer attention & MLP direct contribution to `logit[target] - logit[foil]`.

    Uses the exact linearized final RMSNorm/LayerNorm scale from the forward pass so that:
        embed_contrib + sum_l (attn_l + mlp_l) + bias_contrib == total_logit_diff
    up to floating-point precision.
    """
    device = _model_device(model)
    layers = _get_layers(model)
    embed_mod = _get_embed_tokens(model)
    final_norm = _get_final_norm(model)
    lm_head = _get_lm_head(model)

    tid = _resolve_token_id(tok, target_token_id)
    fid = _resolve_token_id(tok, foil_token_id) if foil_token_id is not None else None
    ids = _tokenize_prompt(tok, prompt, device)

    captured: dict[str, torch.Tensor] = {}
    hooks: list[torch.utils.hooks.RemovableHandle] = []

    def _capture_last(key: str):
        def _hook(_mod, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            captured[key] = t[0, -1].detach().double().cpu()
        return _hook

    def _capture_norm_in(_mod, inp):
        captured["final_resid"] = inp[0][0, -1].detach().double().cpu()

    try:
        hooks.append(embed_mod.register_forward_hook(_capture_last("embed")))
        for idx, layer in enumerate(layers):
            hooks.append(layer.self_attn.register_forward_hook(_capture_last(f"attn_{idx}")))
            hooks.append(layer.mlp.register_forward_hook(_capture_last(f"mlp_{idx}")))
        if final_norm is not None:
            hooks.append(final_norm.register_forward_pre_hook(_capture_norm_in))

        out = model(ids)
        last_logits = out.logits[0, -1].detach().double().cpu()
    finally:
        for h in hooks:
            h.remove()

    total_diff = float(last_logits[tid] - (last_logits[fid] if fid is not None else 0.0))

    # Unembedding direction u = W[target] - W[foil]
    w_lm = lm_head.weight.detach().double().cpu()
    u = w_lm[tid] - (w_lm[fid] if fid is not None else 0.0)
    bias_contrib = 0.0
    if getattr(lm_head, "bias", None) is not None:
        b_lm = lm_head.bias.detach().double().cpu()
        bias_contrib += float(b_lm[tid] - (b_lm[fid] if fid is not None else 0.0))

    # Exact linear projection through final_norm at the observed residual stream
    if final_norm is not None and "final_resid" in captured:
        h_final = captured["final_resid"]
        eps = float(getattr(final_norm, "variance_epsilon", getattr(final_norm, "eps", 1e-6)))
        w_norm = final_norm.weight.detach().double().cpu() if getattr(final_norm, "weight", None) is not None else torch.ones_like(h_final)
        is_layernorm = isinstance(final_norm, torch.nn.LayerNorm)
        if is_layernorm:
            var = h_final.var(unbiased=False)
            inv_scale = torch.rsqrt(var + eps)
            proj_vec = inv_scale * w_norm * u
            # Subtract mean projection for each component so sum(c - mean(c)) == h_final - mean(h_final)
            def _dla(comp: torch.Tensor) -> float:
                return float(torch.dot(comp - comp.mean(), proj_vec).item())
            if getattr(final_norm, "bias", None) is not None:
                bias_contrib += float(torch.dot(final_norm.bias.detach().double().cpu(), u).item())
        else:
            # RMSNorm: y = (x / sqrt(mean(x^2) + eps)) * weight
            inv_rms = torch.rsqrt(h_final.pow(2).mean() + eps)
            proj_vec = inv_rms * w_norm * u
            def _dla(comp: torch.Tensor) -> float:
                return float(torch.dot(comp, proj_vec).item())
    else:
        def _dla(comp: torch.Tensor) -> float:
            return float(torch.dot(comp, u).item())

    embed_contrib = _dla(captured["embed"])
    layer_rows: list[dict[str, Any]] = []
    running = embed_contrib + bias_contrib
    for idx in range(len(layers)):
        a_val = _dla(captured[f"attn_{idx}"])
        m_val = _dla(captured[f"mlp_{idx}"])
        running += a_val + m_val
        layer_rows.append({
            "layer": idx,
            "attn": a_val,
            "mlp": m_val,
            "total": a_val + m_val,
        })

    return {
        "total_logit_diff": total_diff,
        "reconstructed_logit_diff": float(running),
        "embed_contrib": embed_contrib,
        "bias_contrib": bias_contrib,
        "layers": layer_rows,
        "target_token_id": tid,
        "foil_token_id": fid,
    }


# ---------------------------------------------------------------------------
# 4. Activation Diff Scan (Top MLP Neurons & Attention Heads)
# ---------------------------------------------------------------------------

@torch.no_grad()
def activation_diff_scan(
    model: torch.nn.Module,
    tok: Any,
    pos_prompts: Sequence[str | torch.Tensor],
    neg_prompts: Sequence[str | torch.Tensor],
    layers: Sequence[int] | None = None,
    top_k: int = 20,
) -> dict[str, Any]:
    """Find top MLP neurons and attention heads whose last-token activation differs most
    between `pos_prompts` and `neg_prompts`.
    """
    if not pos_prompts or not neg_prompts:
        raise ValueError("Both pos_prompts and neg_prompts must be non-empty")

    device = _model_device(model)
    all_layers = _get_layers(model)
    layer_indices = list(range(len(all_layers))) if layers is None else [int(i) for i in layers]

    def _collect(prompt_list: Sequence[str | torch.Tensor]):
        mlp_sums: dict[int, torch.Tensor] = {}
        head_sums: dict[int, torch.Tensor] = {}
        hooks: list[torch.utils.hooks.RemovableHandle] = []

        def _make_mlp_hook(l_idx: int):
            def _hook(_mod, inp):
                x = inp[0][0, -1].detach().double().cpu()
                mlp_sums[l_idx] = mlp_sums[l_idx] + x if l_idx in mlp_sums else x.clone()
            return _hook

        def _make_attn_hook(l_idx: int, n_heads: int, h_dim: int):
            def _hook(_mod, inp):
                x = inp[0][0, -1].detach().double().cpu().reshape(n_heads, h_dim)
                head_sums[l_idx] = head_sums[l_idx] + x if l_idx in head_sums else x.clone()
            return _hook

        try:
            for l_idx in layer_indices:
                layer = all_layers[l_idx]
                n_heads, _, h_dim = _get_head_info(model, layer)
                hooks.append(layer.mlp.down_proj.register_forward_pre_hook(_make_mlp_hook(l_idx)))
                hooks.append(layer.self_attn.o_proj.register_forward_pre_hook(_make_attn_hook(l_idx, n_heads, h_dim)))
            for p in prompt_list:
                model(_tokenize_prompt(tok, p, device))
        finally:
            for h in hooks:
                h.remove()

        n = float(len(prompt_list))
        mlp_means = {k: v / n for k, v in mlp_sums.items()}
        head_means = {k: v / n for k, v in head_sums.items()}
        return mlp_means, head_means

    pos_mlp, pos_head = _collect(pos_prompts)
    neg_mlp, neg_head = _collect(neg_prompts)

    neuron_rows: list[dict[str, Any]] = []
    head_rows: list[dict[str, Any]] = []

    for l_idx in layer_indices:
        diff_vec = pos_mlp[l_idx] - neg_mlp[l_idx]
        abs_diff = diff_vec.abs()
        k_layer = min(int(top_k), int(abs_diff.numel()))
        top_vals, top_idxs = torch.topk(abs_diff, k=k_layer)
        for v, n_idx in zip(top_vals.tolist(), top_idxs.tolist()):
            neuron_rows.append({
                "layer": l_idx,
                "neuron": int(n_idx),
                "diff": float(diff_vec[n_idx].item()),
                "abs_diff": float(v),
                "pos_mean": float(pos_mlp[l_idx][n_idx].item()),
                "neg_mean": float(neg_mlp[l_idx][n_idx].item()),
            })

        h_diff = pos_head[l_idx] - neg_head[l_idx]  # (num_heads, head_dim)
        diff_norms = h_diff.norm(dim=-1)
        pos_norms = pos_head[l_idx].norm(dim=-1)
        neg_norms = neg_head[l_idx].norm(dim=-1)
        for h_idx in range(h_diff.shape[0]):
            head_rows.append({
                "layer": l_idx,
                "head": int(h_idx),
                "diff_norm": float(diff_norms[h_idx].item()),
                "pos_norm": float(pos_norms[h_idx].item()),
                "neg_norm": float(neg_norms[h_idx].item()),
            })

    neuron_rows.sort(key=lambda r: r["abs_diff"], reverse=True)
    head_rows.sort(key=lambda r: r["diff_norm"], reverse=True)
    return {
        "top_neurons": neuron_rows[: int(top_k)],
        "top_heads": head_rows[: int(top_k)],
    }


# ---------------------------------------------------------------------------
# 5. Head Ablation Scan & 6. Neuron Ablation Scan
# ---------------------------------------------------------------------------

@torch.no_grad()
def _score_prompts(
    model: torch.nn.Module,
    tok: Any,
    prompts: Sequence[str | torch.Tensor],
    target_ids: Sequence[int | str],
) -> tuple[float, float]:
    """Return `(mean_target_logit, greedy_exact_acc)` over unpadded single-prompt forward passes."""
    device = _model_device(model)
    resolved_targets = [_resolve_token_id(tok, t) for t in target_ids]
    if len(prompts) != len(resolved_targets):
        raise ValueError(f"prompts ({len(prompts)}) and target_ids ({len(resolved_targets)}) must have equal length")
    if not prompts:
        raise ValueError("prompts must be non-empty")

    total_logit = 0.0
    correct = 0
    for p, tid in zip(prompts, resolved_targets):
        logits = model(_tokenize_prompt(tok, p, device)).logits[0, -1]
        total_logit += float(logits[tid].item())
        if int(logits.argmax().item()) == tid:
            correct += 1
    n = float(len(prompts))
    return total_logit / n, correct / n


@torch.no_grad()
def head_ablation_scan(
    model: torch.nn.Module,
    tok: Any,
    prompts: Sequence[str | torch.Tensor],
    target_ids: Sequence[int | str],
    layers: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Zero-ablate each attention head (via `o_proj` input hook) and measure logit/accuracy change."""
    all_layers = _get_layers(model)
    layer_indices = list(range(len(all_layers))) if layers is None else [int(i) for i in layers]

    base_logit, base_acc = _score_prompts(model, tok, prompts, target_ids)
    results: list[dict[str, Any]] = []

    for l_idx in layer_indices:
        layer = all_layers[l_idx]
        num_heads, _, head_dim = _get_head_info(model, layer)
        o_proj = layer.self_attn.o_proj

        for h_idx in range(num_heads):
            start = h_idx * head_dim
            end = start + head_dim

            def _ablate_head(_mod, inp, s=start, e=end):
                x = inp[0].clone()
                x[..., s:e] = 0
                return (x,) + inp[1:]

            hook = o_proj.register_forward_pre_hook(_ablate_head)
            try:
                ab_logit, ab_acc = _score_prompts(model, tok, prompts, target_ids)
            finally:
                hook.remove()

            results.append({
                "layer": l_idx,
                "head": h_idx,
                "logit": ab_logit,
                "logit_delta": ab_logit - base_logit,
                "acc": ab_acc,
                "acc_delta": ab_acc - base_acc,
            })

    results.sort(key=lambda r: abs(r["logit_delta"]), reverse=True)
    return {
        "baseline_logit": base_logit,
        "baseline_acc": base_acc,
        "results": results,
    }


@torch.no_grad()
def neuron_ablation_scan(
    model: torch.nn.Module,
    tok: Any,
    prompts: Sequence[str | torch.Tensor],
    target_ids: Sequence[int | str],
    layer_idx: int,
    neuron_indices: Sequence[int],
) -> dict[str, Any]:
    """Zero-ablate candidate MLP neurons (via `down_proj` input hook) and measure logit/accuracy change."""
    layer = _get_layers(model)[int(layer_idx)]
    down_proj = layer.mlp.down_proj

    base_logit, base_acc = _score_prompts(model, tok, prompts, target_ids)
    results: list[dict[str, Any]] = []

    for n_idx in [int(i) for i in neuron_indices]:
        def _ablate_neuron(_mod, inp, idx=n_idx):
            x = inp[0].clone()
            x[..., idx] = 0
            return (x,) + inp[1:]

        hook = down_proj.register_forward_pre_hook(_ablate_neuron)
        try:
            ab_logit, ab_acc = _score_prompts(model, tok, prompts, target_ids)
        finally:
            hook.remove()

        results.append({
            "layer": int(layer_idx),
            "neuron": n_idx,
            "logit": ab_logit,
            "logit_delta": ab_logit - base_logit,
            "acc": ab_acc,
            "acc_delta": ab_acc - base_acc,
        })

    results.sort(key=lambda r: abs(r["logit_delta"]), reverse=True)
    return {
        "layer": int(layer_idx),
        "baseline_logit": base_logit,
        "baseline_acc": base_acc,
        "results": results,
    }


# ---------------------------------------------------------------------------
# 7. Exact Weight-Space Symmetry Detector
# ---------------------------------------------------------------------------

def _fit_row_scales(
    w_old: torch.Tensor,
    w_new: torch.Tensor,
    rtol: float,
    atol: float,
) -> tuple[bool, torch.Tensor, float]:
    """Check if every row `i` satisfies `w_new[i] == c_i * w_old[i]`.

    Returns `(ok, scales, max_rel_err)`.
    """
    a = w_old.double()
    b = w_new.double()
    denom = (a * a).sum(dim=-1)
    numer = (a * b).sum(dim=-1)
    scales = torch.where(denom > (atol * atol), numer / denom.clamp_min(1e-30), torch.ones_like(denom))
    resid = (b - scales.unsqueeze(-1) * a).norm(dim=-1)
    b_norm = b.norm(dim=-1)
    a_norm = a.norm(dim=-1)
    tol = atol + rtol * torch.maximum(b_norm, a_norm)
    ok = bool(torch.all(resid <= tol).item())
    rel_err = float((resid / torch.maximum(b_norm, a_norm).clamp_min(1e-12)).max().item()) if resid.numel() else 0.0
    return ok, scales, rel_err


def _fit_col_scales(
    w_old: torch.Tensor,
    w_new: torch.Tensor,
    rtol: float,
    atol: float,
) -> tuple[bool, torch.Tensor, float]:
    return _fit_row_scales(w_old.T, w_new.T, rtol, atol)


def _fit_1d_scales(
    w_old: torch.Tensor,
    w_new: torch.Tensor,
    rtol: float,
    atol: float,
) -> tuple[bool, torch.Tensor, float]:
    a = w_old.double()
    b = w_new.double()
    zero_a = a.abs() <= atol
    if bool(torch.any(zero_a & (b.abs() > atol)).item()):
        return False, torch.ones_like(a), float("inf")
    scales = torch.where(zero_a, torch.ones_like(a), b / a.where(~zero_a, torch.ones_like(a)))
    err = (b - scales * a).abs()
    rel_err = float((err / torch.maximum(a.abs(), b.abs()).clamp_min(1e-12)).max().item()) if err.numel() else 0.0
    return True, scales, rel_err


def _fit_block_row_scales(
    w_old: torch.Tensor,
    w_new: torch.Tensor,
    n_blocks: int,
    rtol: float,
    atol: float,
) -> tuple[bool, torch.Tensor, float]:
    """Fit one scalar `c_b` per contiguous row block (e.g. per attention head)."""
    return _fit_row_scales(
        w_old.reshape(n_blocks, -1),
        w_new.reshape(n_blocks, -1),
        rtol,
        atol,
    )


def _check_inverse_scales(
    s1: torch.Tensor,
    s2: torch.Tensor,
    rtol: float,
    atol: float,
) -> tuple[bool, float]:
    if bool(torch.any(s1.abs() <= 1e-8).item()) or bool(torch.any(s2.abs() <= 1e-8).item()):
        return False, float("inf")
    prod_err = (s1 * s2 - 1.0).abs()
    max_err = float(prod_err.max().item()) if prod_err.numel() else 0.0
    return bool(max_err <= max(rtol, atol)), max_err


@torch.no_grad()
def check_exact_symmetry(
    model: torch.nn.Module,
    delta_dict: dict[str, Any],
    rtol: float = 1e-4,
    atol: float = 1e-6,
) -> dict[str, Any]:
    """Analytically detect exact functional no-op weight symmetries in `delta_dict`.

    Detects:
    - `zero_delta`: zero / negligible weight deltas.
    - `qk_norm_scaling`: positive per-head scaling of `q_proj`/`k_proj` absorbed by
      `q_norm`/`k_norm`, paired inverse `q_norm`/`k_norm` rescaling, or paired inverse
      `q_proj`/`k_proj` rescaling.
    - `swiglu_paired_rescaling`: per-neuron `up_proj[j] *= c_j`, `down_proj[:, j] /= c_j`.
    - `vo_paired_rescaling`: per-channel/head `v_proj[j] *= c_j`, `o_proj[:, j'] /= c_j`.
    - `rmsnorm_exact_noop`: paired inverse rescaling of `input_layernorm` with
      `{q_proj, k_proj, v_proj}`, `post_attention_layernorm` with `{gate_proj, up_proj}`,
      or final `model.norm` with `lm_head`.

    Returns:
        Dict with keys `"is_exact_noop"`, `"symmetries"`, `"explained_modules"`,
        and `"unexplained_modules"`.
    """
    # Normalize module names and materialize dense deltas
    norm_deltas: dict[str, torch.Tensor] = {}
    orig_weights: dict[str, torch.Tensor] = {}
    new_weights: dict[str, torch.Tensor] = {}
    symmetries: list[dict[str, Any]] = []
    explained: set[str] = set()

    for raw_name, val in delta_dict.items():
        name = _normalize_module_name(raw_name)
        mod = model.get_submodule(name)
        w0 = mod.weight.detach()
        d = _materialize_delta(val, w0)
        if d.shape != w0.shape:
            raise ValueError(f"Delta shape {tuple(d.shape)} does not match weight shape {tuple(w0.shape)} for {name}")
        norm_deltas[name] = d
        orig_weights[name] = w0
        new_weights[name] = w0 + d

    # 1. Zero deltas
    nonzero_modules: set[str] = set()
    for name, d in norm_deltas.items():
        if float(d.abs().max().item()) <= atol:
            explained.add(name)
            symmetries.append({
                "type": "zero_delta",
                "layer": None,
                "modules": [name],
                "max_rel_error": 0.0,
                "details": {"max_abs": float(d.abs().max().item())},
            })
        else:
            nonzero_modules.add(name)

    def _w0(name: str) -> torch.Tensor:
        if name in orig_weights:
            return orig_weights[name]
        return model.get_submodule(name).weight.detach()

    def _w1(name: str) -> torch.Tensor:
        if name in new_weights:
            return new_weights[name]
        return model.get_submodule(name).weight.detach()

    # Determine layer prefix (e.g. "model.layers")
    layer_prefix = "model.layers" if hasattr(model, "model") and hasattr(model.model, "layers") else "layers"
    layers = _get_layers(model)

    # 2. Per-layer symmetry checks
    for l_idx, layer in enumerate(layers):
        lp = f"{layer_prefix}.{l_idx}"
        num_heads, num_kv_heads, head_dim = _get_head_info(model, layer)
        groups = max(1, num_heads // num_kv_heads)

        in_ln = f"{lp}.input_layernorm"
        post_ln = f"{lp}.post_attention_layernorm"
        q_name = f"{lp}.self_attn.q_proj"
        k_name = f"{lp}.self_attn.k_proj"
        v_name = f"{lp}.self_attn.v_proj"
        o_name = f"{lp}.self_attn.o_proj"
        qn_name = f"{lp}.self_attn.q_norm"
        kn_name = f"{lp}.self_attn.k_norm"
        gate_name = f"{lp}.mlp.gate_proj"
        up_name = f"{lp}.mlp.up_proj"
        down_name = f"{lp}.mlp.down_proj"

        has_q_norm = hasattr(layer.self_attn, "q_norm")
        has_k_norm = hasattr(layer.self_attn, "k_norm")

        # 2a. RMSNorm exact no-op: input_layernorm + {q_proj, k_proj, v_proj}
        if in_ln in nonzero_modules:
            ok_ln, c_ln, err_ln = _fit_1d_scales(_w0(in_ln), _w1(in_ln), rtol, atol)
            if ok_ln and bool(torch.all(c_ln.abs() > 1e-8).item()):
                # Check exact inverse column scaling across q, k, v
                ok_v, c_v, err_v = _fit_col_scales(_w0(v_name), _w1(v_name), rtol, atol)
                inv_v, inv_v_err = _check_inverse_scales(c_ln, c_v, rtol, atol)
                ok_q, c_q, err_q = _fit_col_scales(_w0(q_name), _w1(q_name), rtol, atol)
                inv_q, inv_q_err = _check_inverse_scales(c_ln, c_q, rtol, atol)
                ok_k, c_k, err_k = _fit_col_scales(_w0(k_name), _w1(k_name), rtol, atol)
                inv_k, inv_k_err = _check_inverse_scales(c_ln, c_k, rtol, atol)

                # Also allow uniform positive scalar on input_layernorm absorbed by q_norm/k_norm
                is_uniform_pos = bool(
                    (c_ln > 0).all().item() and ((c_ln - c_ln[0]).abs().max().item() <= rtol * abs(float(c_ln[0].item())) + atol)
                )
                q_ok = (ok_q and inv_q) or (is_uniform_pos and has_q_norm and q_name not in nonzero_modules)
                k_ok = (ok_k and inv_k) or (is_uniform_pos and has_k_norm and k_name not in nonzero_modules)

                if ok_v and inv_v and q_ok and k_ok:
                    mods = [m for m in (in_ln, q_name, k_name, v_name) if m in nonzero_modules]
                    explained.update(mods)
                    symmetries.append({
                        "type": "rmsnorm_exact_noop",
                        "layer": l_idx,
                        "modules": mods,
                        "max_rel_error": max(err_ln, err_v, inv_v_err, err_q if ok_q and inv_q else 0.0, err_k if ok_k and inv_k else 0.0),
                        "details": {"norm": "input_layernorm", "scale_min": float(c_ln.min().item()), "scale_max": float(c_ln.max().item())},
                    })

        # 2b. RMSNorm exact no-op: post_attention_layernorm + {gate_proj, up_proj}
        if post_ln in nonzero_modules:
            ok_ln, c_ln, err_ln = _fit_1d_scales(_w0(post_ln), _w1(post_ln), rtol, atol)
            if ok_ln and bool(torch.all(c_ln.abs() > 1e-8).item()):
                ok_g, c_g, err_g = _fit_col_scales(_w0(gate_name), _w1(gate_name), rtol, atol)
                inv_g, inv_g_err = _check_inverse_scales(c_ln, c_g, rtol, atol)
                ok_u, c_u, err_u = _fit_col_scales(_w0(up_name), _w1(up_name), rtol, atol)
                inv_u, inv_u_err = _check_inverse_scales(c_ln, c_u, rtol, atol)
                if ok_g and inv_g and ok_u and inv_u:
                    mods = [m for m in (post_ln, gate_name, up_name) if m in nonzero_modules]
                    explained.update(mods)
                    symmetries.append({
                        "type": "rmsnorm_exact_noop",
                        "layer": l_idx,
                        "modules": mods,
                        "max_rel_error": max(err_ln, err_g, inv_g_err, err_u, inv_u_err),
                        "details": {"norm": "post_attention_layernorm", "scale_min": float(c_ln.min().item()), "scale_max": float(c_ln.max().item())},
                    })

        # 2c. SwiGLU paired rescaling: up_proj[j, :] *= c_j, down_proj[:, j] /= c_j
        if (up_name in nonzero_modules or down_name in nonzero_modules) and up_name not in explained and down_name not in explained:
            ok_u, c_u, err_u = _fit_row_scales(_w0(up_name), _w1(up_name), rtol, atol)
            ok_d, c_d, err_d = _fit_col_scales(_w0(down_name), _w1(down_name), rtol, atol)
            inv_ok, inv_err = _check_inverse_scales(c_u, c_d, rtol, atol)
            if ok_u and ok_d and inv_ok:
                mods = [m for m in (up_name, down_name) if m in nonzero_modules]
                explained.update(mods)
                symmetries.append({
                    "type": "swiglu_paired_rescaling",
                    "layer": l_idx,
                    "modules": mods,
                    "max_rel_error": max(err_u, err_d, inv_err),
                    "details": {"scale_min": float(c_u.min().item()), "scale_max": float(c_u.max().item())},
                })

        # 2d. Attention VO paired rescaling (GQA-aware)
        if (v_name in nonzero_modules or o_name in nonzero_modules) and v_name not in explained and o_name not in explained:
            ok_v, c_v, err_v = _fit_row_scales(_w0(v_name), _w1(v_name), rtol, atol)
            ok_o, c_o, err_o = _fit_col_scales(_w0(o_name), _w1(o_name), rtol, atol)
            if ok_v and ok_o:
                # Expand KV scales via repeat_kv layout: (num_kv_heads, head_dim) -> (num_kv_heads, groups, head_dim)
                c_v_rep = c_v.reshape(num_kv_heads, 1, head_dim).expand(num_kv_heads, groups, head_dim).reshape(-1)
                inv_ok, inv_err = _check_inverse_scales(c_v_rep, c_o, rtol, atol)
                if inv_ok:
                    mods = [m for m in (v_name, o_name) if m in nonzero_modules]
                    explained.update(mods)
                    symmetries.append({
                        "type": "vo_paired_rescaling",
                        "layer": l_idx,
                        "modules": mods,
                        "max_rel_error": max(err_v, err_o, inv_err),
                        "details": {"scale_min": float(c_v.min().item()), "scale_max": float(c_v.max().item())},
                    })

        # 2e. QK-norm scaling symmetries
        # (i) Paired q_norm / k_norm inverse scaling (strictly exact even with RoPE if c[i]==c[i+d/2])
        if has_q_norm and has_k_norm and (qn_name in nonzero_modules or kn_name in nonzero_modules):
            ok_qn, c_qn, err_qn = _fit_1d_scales(_w0(qn_name), _w1(qn_name), rtol, atol)
            ok_kn, c_kn, err_kn = _fit_1d_scales(_w0(kn_name), _w1(kn_name), rtol, atol)
            inv_ok, inv_err = _check_inverse_scales(c_qn, c_kn, rtol, atol)
            half = c_qn.numel() // 2
            rope_compat = bool(
                half == 0
                or torch.allclose(c_qn[:half], c_qn[half : 2 * half], rtol=rtol, atol=atol)
            )
            if ok_qn and ok_kn and inv_ok and rope_compat:
                mods = [m for m in (qn_name, kn_name) if m in nonzero_modules]
                explained.update(mods)
                symmetries.append({
                    "type": "qk_norm_scaling",
                    "layer": l_idx,
                    "modules": mods,
                    "max_rel_error": max(err_qn, err_kn, inv_err),
                    "details": {"subtype": "paired_qk_norm_inverse", "scale_min": float(c_qn.min().item()), "scale_max": float(c_qn.max().item())},
                })

        # (ii) Positive per-head scaling of q_proj absorbed by q_norm (exact up to RMSNorm eps)
        if has_q_norm and q_name in nonzero_modules and q_name not in explained:
            ok_q, c_q, err_q = _fit_block_row_scales(_w0(q_name), _w1(q_name), num_heads, rtol, atol)
            if ok_q and bool(torch.all(c_q > 1e-8).item()):
                explained.add(q_name)
                symmetries.append({
                    "type": "qk_norm_scaling",
                    "layer": l_idx,
                    "modules": [q_name],
                    "max_rel_error": err_q,
                    "details": {"subtype": "q_proj_positive_head_scaling", "head_scales": [float(x) for x in c_q.tolist()]},
                })

        # (iii) Positive per-KV-head scaling of k_proj absorbed by k_norm (exact up to RMSNorm eps)
        if has_k_norm and k_name in nonzero_modules and k_name not in explained:
            ok_k, c_k, err_k = _fit_block_row_scales(_w0(k_name), _w1(k_name), num_kv_heads, rtol, atol)
            if ok_k and bool(torch.all(c_k > 1e-8).item()):
                explained.add(k_name)
                symmetries.append({
                    "type": "qk_norm_scaling",
                    "layer": l_idx,
                    "modules": [k_name],
                    "max_rel_error": err_k,
                    "details": {"subtype": "k_proj_positive_head_scaling", "head_scales": [float(x) for x in c_k.tolist()]},
                })

        # (iv) Paired q_proj / k_proj inverse per-head scaling (for architectures without q_norm/k_norm)
        if not (has_q_norm or has_k_norm) and (q_name in nonzero_modules or k_name in nonzero_modules) and q_name not in explained and k_name not in explained:
            ok_q, c_q, err_q = _fit_block_row_scales(_w0(q_name), _w1(q_name), num_heads, rtol, atol)
            ok_k, c_k, err_k = _fit_block_row_scales(_w0(k_name), _w1(k_name), num_kv_heads, rtol, atol)
            if ok_q and ok_k:
                c_k_rep = c_k.repeat_interleave(groups)
                inv_ok, inv_err = _check_inverse_scales(c_q, c_k_rep, rtol, atol)
                if inv_ok:
                    mods = [m for m in (q_name, k_name) if m in nonzero_modules]
                    explained.update(mods)
                    symmetries.append({
                        "type": "qk_norm_scaling",
                        "layer": l_idx,
                        "modules": mods,
                        "max_rel_error": max(err_q, err_k, inv_err),
                        "details": {"subtype": "paired_qk_proj_inverse", "scale_min": float(c_q.min().item()), "scale_max": float(c_q.max().item())},
                    })

    # 3. Final RMSNorm + lm_head paired rescaling
    final_norm_name = "model.norm" if hasattr(model, "model") and hasattr(model.model, "norm") else "norm"
    lm_head_name = "lm_head"
    if final_norm_name in nonzero_modules and lm_head_name in nonzero_modules:
        ok_fn, c_fn, err_fn = _fit_1d_scales(_w0(final_norm_name), _w1(final_norm_name), rtol, atol)
        ok_lm, c_lm, err_lm = _fit_col_scales(_w0(lm_head_name), _w1(lm_head_name), rtol, atol)
        inv_ok, inv_err = _check_inverse_scales(c_fn, c_lm, rtol, atol)
        if ok_fn and ok_lm and inv_ok:
            explained.update([final_norm_name, lm_head_name])
            symmetries.append({
                "type": "rmsnorm_exact_noop",
                "layer": None,
                "modules": [final_norm_name, lm_head_name],
                "max_rel_error": max(err_fn, err_lm, inv_err),
                "details": {"norm": final_norm_name, "scale_min": float(c_fn.min().item()), "scale_max": float(c_fn.max().item())},
            })

    explained_sorted = sorted(explained)
    unexplained_sorted = sorted(nonzero_modules - explained)
    return {
        "is_exact_noop": len(unexplained_sorted) == 0,
        "symmetries": symmetries,
        "explained_modules": explained_sorted,
        "unexplained_modules": unexplained_sorted,
    }


# ---------------------------------------------------------------------------
# 8. Input Gram / Covariance Collector
# ---------------------------------------------------------------------------

@torch.no_grad()
def collect_input_gram(
    model: torch.nn.Module,
    tok: Any,
    prompts: Sequence[str | torch.Tensor],
    module_names: Sequence[str],
    last_token_weight: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Collect normalized input Gram matrices `G_m = (1/Z) sum_t w_t x_t x_t^T` for `module_names`.

    Accumulates in `float64` across unpadded forward passes (weighting the final token
    of each prompt by `last_token_weight` and all earlier tokens by `1.0`) and returns
    `float32` symmetric PSD matrices `{module_name: Tensor[in_features, in_features]}`.
    """
    if not prompts:
        raise ValueError("prompts must be non-empty")

    device = _model_device(model)
    names = [_normalize_module_name(n) for n in module_names]
    grams: dict[str, torch.Tensor] = {}
    cur_weights: list[torch.Tensor] = [torch.ones(1, dtype=torch.float64)]
    hooks: list[torch.utils.hooks.RemovableHandle] = []

    def _make_hook(m_name: str):
        def _hook(_mod, inp):
            x = inp[0][0].detach().double()  # (seq_len, in_features)
            w = cur_weights[0].to(x.device)
            g = x.T @ (x * w[:, None])
            grams[m_name] = grams[m_name] + g if m_name in grams else g
        return _hook

    total_weight = 0.0
    try:
        for name in names:
            mod = model.get_submodule(name)
            hooks.append(mod.register_forward_pre_hook(_make_hook(name)))
        for p in prompts:
            ids = _tokenize_prompt(tok, p, device)
            seq_len = int(ids.shape[1])
            w = torch.ones(seq_len, dtype=torch.float64)
            w[-1] = float(last_token_weight)
            cur_weights[0] = w
            total_weight += float(w.sum().item())
            model(ids)
    finally:
        for h in hooks:
            h.remove()

    denom = max(total_weight, 1e-12)
    return {name: (grams[name] / denom).float().cpu() for name in names}


# ---------------------------------------------------------------------------
# 9. First-Order Linear Response Forecast (Zero-Gradient Directional Derivative)
# ---------------------------------------------------------------------------

def _call_scorer(scorer_fn: Callable[..., float], model: torch.nn.Module, tok: Any, prompts: Sequence[Any]) -> float:
    try:
        sig = inspect.signature(scorer_fn)
        params = [
            p for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
        if not has_varargs and len(params) == 1:
            return float(scorer_fn(model))
    except (ValueError, TypeError):
        pass
    return float(scorer_fn(model, tok, prompts))


@torch.no_grad()
def linear_response_forecast(
    model: torch.nn.Module,
    tok: Any,
    prompts: Sequence[str | torch.Tensor],
    delta_dict: dict[str, Any],
    scorer_fn: Callable[..., float],
    eps: float = 1e-3,
    central: bool = True,
    scale: float = 1.0,
) -> dict[str, Any]:
    """Estimate first-order linear response `d/dt scorer(W + t*Delta)|_{t=0}` via forward finite differences.

    Restores original weights unconditionally in a `finally` block.
    """
    if eps <= 0:
        raise ValueError(f"eps must be positive, got {eps}")

    base_score = _call_scorer(scorer_fn, model, tok, prompts)

    saved: list[tuple[torch.nn.Module, torch.Tensor, torch.Tensor]] = []
    for raw_name, val in delta_dict.items():
        name = _normalize_module_name(raw_name)
        mod = model.get_submodule(name)
        w0 = mod.weight.data.clone()
        delta = _materialize_delta(val, w0)
        saved.append((mod, w0, delta))

    try:
        for mod, w0, delta in saved:
            mod.weight.data.copy_(w0 + eps * delta)
        score_plus = _call_scorer(scorer_fn, model, tok, prompts)

        if central:
            for mod, w0, delta in saved:
                mod.weight.data.copy_(w0 - eps * delta)
            score_minus = _call_scorer(scorer_fn, model, tok, prompts)
            deriv = (score_plus - score_minus) / (2.0 * eps)
        else:
            score_minus = None
            deriv = (score_plus - base_score) / eps
    finally:
        for mod, w0, _ in saved:
            mod.weight.data.copy_(w0)

    forecast = base_score + float(scale) * deriv
    return {
        "base_score": float(base_score),
        "directional_derivative": float(deriv),
        "forecast_score": float(forecast),
        "score_plus": float(score_plus),
        "score_minus": float(score_minus) if score_minus is not None else None,
        "eps": float(eps),
        "central": bool(central),
        "scale": float(scale),
    }


__all__ = [
    "logit_lens",
    "neuron_logit_lens",
    "direct_logit_attribution",
    "activation_diff_scan",
    "head_ablation_scan",
    "neuron_ablation_scan",
    "check_exact_symmetry",
    "collect_input_gram",
    "linear_response_forecast",
]
