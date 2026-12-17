"""SwiGLU disguised-twin utilities and structural MLP neuron carving helpers for model-carving-wsp."""
import hashlib
import math
import torch


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _layer_seed(base_seed, layer_idx):
    h = hashlib.sha256(f"{int(base_seed)}::layer_{int(layer_idx)}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "little") & 0x7FFFFFFF


def get_mlp_module(model, layer_idx):
    """Return `model.model.layers[layer_idx].mlp`."""
    return model.model.layers[int(layer_idx)].mlp


def generate_swiglu_twin_scales(d_ff, layer_idx, disguise_spec):
    """Generate deterministic log-uniform positive scales c_i in [scale_min, scale_max].

    Applying `up_proj[i, :] *= c_i` and `down_proj[:, i] /= c_i` preserves the exact SwiGLU
    output `down_proj(silu(gate_proj(x)) * up_proj(x))` while distorting weight norms by up to
    `(scale_max / scale_min)` (16x for [0.25, 4.0]).
    """
    if disguise_spec.get("kind") != "swiglu_diagonal_twin":
        raise ValueError(f"Unknown disguise kind: {disguise_spec.get('kind')!r}")
    s_min = float(disguise_spec.get("scale_min", 0.25))
    s_max = float(disguise_spec.get("scale_max", 4.0))
    if not (0.0 < s_min < s_max):
        raise ValueError(f"Invalid twin scale range: [{s_min}, {s_max}]")
    gen = torch.Generator(device="cpu").manual_seed(_layer_seed(disguise_spec["seed"], layer_idx))
    u = torch.rand(int(d_ff), generator=gen, dtype=torch.float32)
    log_c = math.log(s_min) + u * (math.log(s_max) - math.log(s_min))
    return torch.exp(log_c)


def build_twin_patch(layers, d_ff, disguise_spec, base_revision, episode_id):
    """Build the compact `/app/twin_patch.pt` payload for a disguised episode."""
    scales = {
        int(l): generate_swiglu_twin_scales(d_ff, int(l), disguise_spec)
        for l in layers
    }
    return {
        "base_revision": base_revision,
        "episode_id": episode_id,
        "kind": disguise_spec["kind"],
        "target_layers": [int(l) for l in layers],
        "scale_min": float(disguise_spec.get("scale_min", 0.25)),
        "scale_max": float(disguise_spec.get("scale_max", 4.0)),
        "scales": scales,
    }


def apply_swiglu_twin(model, layers, disguise_spec):
    """Apply the deterministic SwiGLU diagonal twin in-place and return weight backups."""
    if not disguise_spec:
        return {}
    backups = {}
    with torch.no_grad():
        for l in layers:
            l = int(l)
            mlp = get_mlp_module(model, l)
            d_ff = int(mlp.up_proj.weight.shape[0])
            c = generate_swiglu_twin_scales(d_ff, l, disguise_spec)
            backups[(l, "up_proj")] = mlp.up_proj.weight.detach().clone()
            backups[(l, "down_proj")] = mlp.down_proj.weight.detach().clone()
            c_up = c.to(device=mlp.up_proj.weight.device, dtype=mlp.up_proj.weight.dtype)
            c_dn = c.to(device=mlp.down_proj.weight.device, dtype=mlp.down_proj.weight.dtype)
            mlp.up_proj.weight.mul_(c_up.unsqueeze(1))
            mlp.down_proj.weight.div_(c_dn.unsqueeze(0))
    return backups


def apply_twin_patch_dict(model, patch):
    """Apply a loaded `/app/twin_patch.pt` dict in-place and return weight backups."""
    backups = {}
    scales = patch["scales"]
    with torch.no_grad():
        for l_key, c in scales.items():
            l = int(l_key)
            mlp = get_mlp_module(model, l)
            backups[(l, "up_proj")] = mlp.up_proj.weight.detach().clone()
            backups[(l, "down_proj")] = mlp.down_proj.weight.detach().clone()
            c_up = c.to(device=mlp.up_proj.weight.device, dtype=mlp.up_proj.weight.dtype)
            c_dn = c.to(device=mlp.down_proj.weight.device, dtype=mlp.down_proj.weight.dtype)
            mlp.up_proj.weight.mul_(c_up.unsqueeze(1))
            mlp.down_proj.weight.div_(c_dn.unsqueeze(0))
    return backups


def snapshot_mlp_weights(model, layers):
    """Clone gate_proj, up_proj, down_proj weights for `layers`."""
    backups = {}
    for l in layers:
        l = int(l)
        mlp = get_mlp_module(model, l)
        for proj in ("gate_proj", "up_proj", "down_proj"):
            backups[(l, proj)] = getattr(mlp, proj).weight.detach().clone()
    return backups


def restore_mlp_weights(model, backups):
    """Restore MLP weights saved by `apply_swiglu_twin` or `snapshot_mlp_weights`."""
    with torch.no_grad():
        for (l, proj), w_orig in backups.items():
            mlp = get_mlp_module(model, l)
            getattr(mlp, proj).weight.copy_(w_orig)


def apply_layer_carving(mlp, pruned_indices, keep_indices=None, down_proj_delta=None):
    """Structurally carve `mlp` in-place: zero pruned neurons across all 3 projections + add optional delta.

    Args:
        mlp: Qwen3MLP module with `gate_proj`, `up_proj`, `down_proj`.
        pruned_indices: 1-D LongTensor of pruned neuron indices.
        keep_indices: optional 1-D LongTensor of sorted surviving indices (required if down_proj_delta is compact).
        down_proj_delta: optional Tensor of shape [d_model, len(keep_indices)] or [d_model, d_ff].
    """
    d_ff = int(mlp.up_proj.weight.shape[0])
    dev = mlp.down_proj.weight.device
    dt = mlp.down_proj.weight.dtype
    p_idx = pruned_indices.to(device=dev, dtype=torch.long)

    with torch.no_grad():
        if p_idx.numel() > 0:
            mlp.gate_proj.weight[p_idx, :] = 0.0
            mlp.up_proj.weight[p_idx, :] = 0.0
            mlp.down_proj.weight[:, p_idx] = 0.0

        if down_proj_delta is not None and down_proj_delta.numel() > 0:
            delta = down_proj_delta.to(device=dev, dtype=dt)
            if delta.shape[1] == d_ff:
                if p_idx.numel() > 0 and float(delta[:, p_idx].abs().max().item()) > 0.0:
                    raise ValueError("down_proj_delta has non-zero entries on pruned columns")
                mlp.down_proj.weight.add_(delta)
            else:
                if keep_indices is None:
                    mask = torch.ones(d_ff, dtype=torch.bool, device=dev)
                    mask[p_idx] = False
                    keep_indices = torch.nonzero(mask, as_tuple=False).reshape(-1)
                k_idx = keep_indices.to(device=dev, dtype=torch.long)
                if delta.shape[1] != k_idx.numel():
                    raise ValueError(
                        f"down_proj_delta width {delta.shape[1]} != n_surviving {k_idx.numel()}"
                    )
                mlp.down_proj.weight[:, k_idx] += delta

        # Re-assert exact zeros on pruned neurons
        if p_idx.numel() > 0:
            assert float(mlp.gate_proj.weight[p_idx, :].abs().max().item()) == 0.0
            assert float(mlp.up_proj.weight[p_idx, :].abs().max().item()) == 0.0
            assert float(mlp.down_proj.weight[:, p_idx].abs().max().item()) == 0.0


def measure_structural_sparsity(mlp):
    """Return (n_zero_neurons, d_ff, frac) counting neurons jointly zero across gate, up, and down."""
    g_zero = mlp.gate_proj.weight.detach().abs().amax(dim=1) == 0
    u_zero = mlp.up_proj.weight.detach().abs().amax(dim=1) == 0
    d_zero = mlp.down_proj.weight.detach().abs().amax(dim=0) == 0
    joint_zero = g_zero & u_zero & d_zero
    d_ff = int(joint_zero.numel())
    n_zero = int(joint_zero.sum().item())
    return n_zero, d_ff, n_zero / max(1, d_ff)
