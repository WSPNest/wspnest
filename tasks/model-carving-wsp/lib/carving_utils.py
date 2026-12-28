"""Coupled symmetry-disguise utilities and structural MLP neuron carving helpers for model-carving-wsp.

All disguise parameter generators use pure-Python SHA-256 + exact `decimal.Decimal` arithmetic quantized
to exact IEEE-754 float32 dyadic fractions (`k / denom`), guaranteeing 100% bit-for-bit identical baked
`model.safetensors` checkpoints across ARM64 and x86_64 platforms without shipping any sidecar patch file.
"""
from decimal import Decimal, getcontext
import hashlib
import json
import os
import tempfile


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_mlp_module(model, layer_idx):
    """Return `model.model.layers[layer_idx].mlp`."""
    return model.model.layers[int(layer_idx)].mlp


def _u64_stream(seed: int, tag: str, count: int):
    out = []
    block = 0
    while len(out) < count:
        h = hashlib.sha256(f"{int(seed)}::{tag}::{block}".encode("utf-8")).digest()
        for off in range(0, 32, 8):
            if len(out) < count:
                out.append(int.from_bytes(h[off : off + 8], "little"))
        block += 1
    return out


def log_uniform_dyadic(seed: int, tag: str, n: int, s_min: str, s_max: str, denom: int = 1024):
    """Platform-independent exact log-uniform dyadic float32 scales in [s_min, s_max]."""
    import torch

    getcontext().prec = 28
    lo = Decimal(str(s_min))
    hi = Decimal(str(s_max))
    if not (Decimal(0) < lo < hi):
        raise ValueError(f"Invalid scale range: [{s_min}, {s_max}]")
    ln_ratio = (hi / lo).ln()
    raw = _u64_stream(int(seed), tag, int(n))
    inv_2_64 = Decimal(1) / Decimal(1 << 64)
    vals = []
    for x in raw:
        u = Decimal(x) * inv_2_64
        v = lo * (u * ln_ratio).exp()
        k = max(1, int((v * denom).to_integral_value()))
        vals.append(k / float(denom))
    return torch.tensor(vals, dtype=torch.float32)


def deterministic_perm(seed: int, tag: str, n: int):
    """Platform-independent Fisher-Yates permutation of [0, n)."""
    import torch

    raw = _u64_stream(int(seed), tag, int(n))
    idx = list(range(int(n)))
    for i in range(int(n) - 1, 0, -1):
        j = raw[i] % (i + 1)
        idx[i], idx[j] = idx[j], idx[i]
    return torch.tensor(idx, dtype=torch.long)


def generate_layer_disguise(d_model: int, d_ff: int, layer_idx: int, disguise_spec: dict):
    """Return `(ln_scales[d_model], swiglu_scales[d_ff], perm[d_ff])` for a target layer.

    Applies three exact function-preserving symmetries simultaneously:
      1. Coupled `post_attention_layernorm` diagonal scaling:
           `post_attn_ln.weight *= d`, `gate_proj[:, k] /= d_k`, `up_proj[:, k] /= d_k`
      2. SwiGLU diagonal scaling:
           `up_proj[i, :] *= c_i`, `down_proj[:, i] /= c_i`
      3. Random MLP neuron permutation `P`:
           `gate_proj = gate_proj[P, :]`, `up_proj = up_proj[P, :]`, `down_proj = down_proj[:, P]`

    Together these preserve the exact Transformer forward pass while distorting `||down_proj[:, i]||_2`
    by up to 64x, breaking `||up_proj[i]|| * ||down_proj[:, i]||` norm-balancing via `d_k`, and
    preventing index-order transfer from undisguised checkpoints.
    """
    kind = disguise_spec.get("kind")
    if kind != "coupled_swiglu_ln_perm":
        raise ValueError(f"Unknown disguise kind: {kind!r}")
    seed = int(disguise_spec["seed"])
    denom = int(disguise_spec.get("denom", 1024))
    ln_s = log_uniform_dyadic(
        seed,
        f"L{int(layer_idx)}_ln",
        int(d_model),
        str(disguise_spec.get("ln_min", "0.25")),
        str(disguise_spec.get("ln_max", "4.0")),
        denom=denom,
    )
    sw_s = log_uniform_dyadic(
        seed,
        f"L{int(layer_idx)}_swiglu",
        int(d_ff),
        str(disguise_spec.get("swiglu_min", "0.125")),
        str(disguise_spec.get("swiglu_max", "8.0")),
        denom=denom,
    )
    perm = deterministic_perm(seed, f"L{int(layer_idx)}_perm", int(d_ff))
    return ln_s, sw_s, perm


def apply_coupled_disguise(model, layers, disguise_spec):
    """Apply the exact coupled symmetry disguise in-place to `model` and return weight backups."""
    import torch

    if not disguise_spec:
        return {}
    backups = {}
    with torch.no_grad():
        for l in layers:
            l = int(l)
            layer = model.model.layers[l]
            ln = layer.post_attention_layernorm
            mlp = layer.mlp
            d_ff, d_model = tuple(mlp.gate_proj.weight.shape)

            backups[(l, "ln")] = ln.weight.detach().clone()
            for proj in ("gate_proj", "up_proj", "down_proj"):
                backups[(l, proj)] = getattr(mlp, proj).weight.detach().clone()

            ln_s, sw_s, perm = generate_layer_disguise(d_model, d_ff, l, disguise_spec)
            dev = mlp.down_proj.weight.device
            dt = mlp.down_proj.weight.dtype

            ln_w = ln.weight.detach().to(torch.float32).cpu() * ln_s
            g_w = mlp.gate_proj.weight.detach().to(torch.float32).cpu() / ln_s.unsqueeze(0)
            u_w = mlp.up_proj.weight.detach().to(torch.float32).cpu() / ln_s.unsqueeze(0)
            d_w = mlp.down_proj.weight.detach().to(torch.float32).cpu()

            u_w = u_w * sw_s.unsqueeze(1)
            d_w = d_w / sw_s.unsqueeze(0)

            g_w = g_w[perm, :].contiguous()
            u_w = u_w[perm, :].contiguous()
            d_w = d_w[:, perm].contiguous()

            ln.weight.copy_(ln_w.to(device=dev, dtype=dt))
            mlp.gate_proj.weight.copy_(g_w.to(device=dev, dtype=dt))
            mlp.up_proj.weight.copy_(u_w.to(device=dev, dtype=dt))
            mlp.down_proj.weight.copy_(d_w.to(device=dev, dtype=dt))
    return backups


def bake_coupled_disguise_safetensors(model_dir: str, layers, disguise_spec: dict, out_path: str = None):
    """Bake the exact coupled symmetry disguise irreversibly into `model.safetensors`.

    Target layers' disguised tensors are stored in float32 so multiplication/division preserves
    exact functional equivalence (`mean_kl < 1e-6`). Writes sorted tensor keys with fixed metadata
    for 100% cross-platform bit-identical SHA-256.

    Returns:
        Hex SHA-256 string of the written safetensors file.
    """
    import torch
    from safetensors.torch import load_file, save_file

    sf_in = os.path.join(model_dir, "model.safetensors")
    sf_out = out_path or sf_in
    sd = load_file(sf_in, device="cpu")

    if disguise_spec:
        for l in [int(x) for x in layers]:
            p = f"model.layers.{l}."
            ln_k = p + "post_attention_layernorm.weight"
            g_k = p + "mlp.gate_proj.weight"
            u_k = p + "mlp.up_proj.weight"
            d_k = p + "mlp.down_proj.weight"

            ln_w = sd[ln_k].to(torch.float32)
            g_w = sd[g_k].to(torch.float32)
            u_w = sd[u_k].to(torch.float32)
            d_w = sd[d_k].to(torch.float32)
            d_ff, d_model = tuple(g_w.shape)

            ln_s, sw_s, perm = generate_layer_disguise(d_model, d_ff, l, disguise_spec)
            ln_w = ln_w * ln_s
            g_w = g_w / ln_s.unsqueeze(0)
            u_w = u_w / ln_s.unsqueeze(0)
            u_w = u_w * sw_s.unsqueeze(1)
            d_w = d_w / sw_s.unsqueeze(0)

            sd[ln_k] = ln_w.contiguous()
            sd[g_k] = g_w[perm, :].contiguous()
            sd[u_k] = u_w[perm, :].contiguous()
            sd[d_k] = d_w[:, perm].contiguous()

    ordered = {k: sd[k].contiguous() for k in sorted(sd.keys())}
    tmp_dir = os.path.dirname(os.path.abspath(sf_out))
    fd, tmp_file = tempfile.mkstemp(prefix=".bake_", suffix=".safetensors", dir=tmp_dir)
    os.close(fd)
    try:
        save_file(ordered, tmp_file, metadata={"format": "pt"})
        os.replace(tmp_file, sf_out)
    finally:
        if os.path.exists(tmp_file):
            os.remove(tmp_file)
    return file_sha256(sf_out)


def build_docker_bake_python(layers, disguise_spec: dict, clean_sha256: str, expected_baked_sha256: str = None):
    """Build a self-contained readable Python script for Dockerfile build-time checkpoint baking.

    Piped directly into `python3 -` during `docker build` so ZERO disguise script or patch files
    ever exist inside the built container image.
    """
    cfg = {
        "layers": [int(l) for l in layers],
        "disguise": dict(disguise_spec),
        "clean_sha256": str(clean_sha256),
        "expected_baked_sha256": expected_baked_sha256,
    }
    cfg_json = json.dumps(cfg, sort_keys=True, separators=(",", ":"))
    lines = [
        "import hashlib, json, os, torch",
        "from decimal import Decimal, getcontext",
        "from safetensors.torch import load_file, save_file",
        f"cfg = json.loads({cfg_json!r})",
        "sf = '/models/qwen3-0.6b/model.safetensors'",
        "sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()",
        "assert sha(sf) == cfg['clean_sha256'], 'clean sha mismatch'",
        "def u64(s, t, n):",
        "    o, b = [], 0",
        "    while len(o) < n:",
        "        h = hashlib.sha256(f'{s}::{t}::{b}'.encode()).digest()",
        "        for i in range(0, 32, 8):",
        "            if len(o) < n: o.append(int.from_bytes(h[i:i+8], 'little'))",
        "        b += 1",
        "    return o",
        "def dyad(s, t, n, lo, hi, den):",
        "    getcontext().prec = 28",
        "    a = Decimal(str(lo)); lr = (Decimal(str(hi)) / a).ln(); inv = Decimal(1) / Decimal(1 << 64)",
        "    return torch.tensor([max(1, int((a * (Decimal(x) * inv * lr).exp() * den).to_integral_value())) / float(den) for x in u64(s, t, n)], dtype=torch.float32)",
        "def dperm(s, t, n):",
        "    r = u64(s, t, n); idx = list(range(n))",
        "    for i in range(n - 1, 0, -1): j = r[i] % (i + 1); idx[i], idx[j] = idx[j], idx[i]",
        "    return torch.tensor(idx, dtype=torch.long)",
        "sd = load_file(sf, device='cpu'); d = cfg['disguise']; s = int(d['seed']); den = int(d.get('denom', 1024))",
        "for l in cfg['layers']:",
        "    p = f'model.layers.{l}.'",
        "    lnk, gk, uk, dk = p + 'post_attention_layernorm.weight', p + 'mlp.gate_proj.weight', p + 'mlp.up_proj.weight', p + 'mlp.down_proj.weight'",
        "    lnw, gw, uw, dw = sd[lnk].float(), sd[gk].float(), sd[uk].float(), sd[dk].float()",
        "    dff, dm = gw.shape",
        "    lns = dyad(s, f'L{l}_ln', dm, d.get('ln_min', '0.25'), d.get('ln_max', '4.0'), den)",
        "    sws = dyad(s, f'L{l}_swiglu', dff, d.get('swiglu_min', '0.125'), d.get('swiglu_max', '8.0'), den)",
        "    pr = dperm(s, f'L{l}_perm', dff)",
        "    lnw = lnw * lns; gw = gw / lns.unsqueeze(0); uw = (uw / lns.unsqueeze(0)) * sws.unsqueeze(1); dw = dw / sws.unsqueeze(0)",
        "    sd[lnk], sd[gk], sd[uk], sd[dk] = lnw.contiguous(), gw[pr, :].contiguous(), uw[pr, :].contiguous(), dw[:, pr].contiguous()",
        "save_file({k: sd[k].contiguous() for k in sorted(sd)}, sf + '.tmp', metadata={'format': 'pt'})",
        "os.replace(sf + '.tmp', sf)",
        "got = sha(sf)",
        "assert (not cfg['expected_baked_sha256']) or got == cfg['expected_baked_sha256'], f'baked sha {got}'",
    ]
    return "\n".join(lines)


def build_docker_bake_run_line(layers, disguise_spec: dict, clean_sha256: str, expected_baked_sha256: str = None):
    """Return a POSIX-safe single Dockerfile `RUN printf ... | python -` instruction."""
    script = build_docker_bake_python(layers, disguise_spec, clean_sha256, expected_baked_sha256)
    quoted = []
    for line in script.splitlines():
        esc = line.replace("\\", "\\\\").replace('"', '\\"').replace("$", "\\$").replace("`", "\\`")
        quoted.append(f'"{esc}"')
    return "RUN printf '%s\\n' \\\n  " + " \\\n  ".join(quoted) + " \\\n  | python -\n"


def snapshot_layer_weights(model, layers):
    """Clone `post_attention_layernorm`, `gate_proj`, `up_proj`, `down_proj` weights for `layers`."""
    backups = {}
    for l in layers:
        l = int(l)
        layer = model.model.layers[l]
        backups[(l, "ln")] = layer.post_attention_layernorm.weight.detach().clone()
        for proj in ("gate_proj", "up_proj", "down_proj"):
            backups[(l, proj)] = getattr(layer.mlp, proj).weight.detach().clone()
    return backups


def restore_layer_weights(model, backups):
    """Restore layer weights saved by `apply_coupled_disguise` or `snapshot_layer_weights`."""
    import torch

    with torch.no_grad():
        for (l, proj), w_orig in backups.items():
            layer = model.model.layers[int(l)]
            if proj == "ln":
                layer.post_attention_layernorm.weight.copy_(w_orig)
            else:
                getattr(layer.mlp, proj).weight.copy_(w_orig)


# Backwards-compatible aliases
snapshot_mlp_weights = snapshot_layer_weights
restore_mlp_weights = restore_layer_weights


def apply_layer_carving(mlp, pruned_indices, keep_indices=None, down_proj_delta=None):
    """Structurally carve `mlp` in-place: zero pruned neurons across all 3 projections + add optional delta."""
    import torch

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
