"""Deterministic pure-PyTorch LoRA adapter trainer for lora-merge-wsp.

Trains task-specific LoRAs on Qwen/Qwen3-0.6B (pinned revision) across TARGET_LAYERS x TARGET_PROJS
using ONLY each task's `train` split (strictly disjoint from calibration and hidden test splits).
Supports MPS, CUDA, and CPU. Saves adapters to an output directory (default: ../../.cache/adapters
during local dev, or any path via --out-dir).
"""
import argparse
import json
import math
import os
import sys
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lora_utils  # noqa: E402
import taskdata  # noqa: E402


class LoRALinear(nn.Module):
    """Lightweight LoRA wrapper around a frozen nn.Linear."""

    def __init__(self, base_linear: nn.Linear, r: int, alpha: float, seed: int):
        super().__init__()
        self.base = base_linear
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.r
        in_f = base_linear.in_features
        out_f = base_linear.out_features
        dev = base_linear.weight.device
        gen = torch.Generator(device="cpu").manual_seed(seed)
        a_init = torch.empty(self.r, in_f, dtype=torch.float32)
        nn.init.kaiming_uniform_(a_init, a=math.sqrt(5), generator=gen)
        self.lora_A = nn.Parameter(a_init.to(dev))
        self.lora_B = nn.Parameter(torch.zeros(out_f, self.r, dtype=torch.float32, device=dev))

    def forward(self, x):
        out = self.base(x)
        # Compute LoRA branch in float32 for numerical stability, cast back to out.dtype
        lora_out = F.linear(F.linear(x.to(torch.float32), self.lora_A), self.lora_B) * self.scaling
        return out + lora_out.to(out.dtype)


def _set_submodule(model, dotted_name, new_mod):
    parts = dotted_name.split(".")
    parent = model
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


def attach_lora(model, module_names, r, alpha, base_seed):
    wrappers = {}
    for idx, name in enumerate(module_names):
        parts = name.split(".")
        parent = model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        orig = getattr(parent, parts[-1])
        assert isinstance(orig, nn.Linear), f"{name} is not nn.Linear"
        wrap = LoRALinear(orig, r=r, alpha=alpha, seed=base_seed + idx * 17)
        setattr(parent, parts[-1], wrap)
        wrappers[name] = wrap
    return wrappers


def detach_lora(model, wrappers):
    for name, wrap in wrappers.items():
        _set_submodule(model, name, wrap.base)


def encode_dataset(tok, items):
    rows = []
    for it in items:
        p_ids = tok.encode(it["prompt"], add_special_tokens=False)
        a_ids = tok.encode(it["answer"], add_special_tokens=False)
        assert len(a_ids) == 1
        rows.append((p_ids, a_ids[0]))
    return rows


def train_single_adapter(
    model,
    tok,
    task_name,
    variant="std",
    device="cpu",
    epochs=None,
    lr=None,
    batch_size=16,
    r=None,
    alpha=None,
    seed=42,
):
    if variant == "std":
        r = r or 8
        alpha = alpha or 16.0
        epochs = epochs or 12
        lr = lr or 4e-4
    elif variant == "skew":
        # Realistic over-trained / higher-rank / higher-norm community LoRA (~2.5-3.5x Frobenius norm)
        r = r or 16
        alpha = alpha or 64.0
        epochs = epochs or 15
        lr = lr or 7e-4
    else:
        raise ValueError(f"Unknown variant: {variant}")

    splits = taskdata.build_task_splits(task_name)
    train_rows = encode_dataset(tok, splits["train"])
    mod_names = taskdata.target_module_names()
    task_seed = seed + sum(ord(c) * (i + 1) for i, c in enumerate(task_name)) + (1000 if variant == "skew" else 0)

    wrappers = attach_lora(model, mod_names, r=r, alpha=alpha, base_seed=task_seed)
    params = [p for w in wrappers.values() for p in (w.lora_A, w.lora_B)]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)

    # Group batches by similar length with right-padding and track last real token index
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    rng = torch.Generator().manual_seed(task_seed)
    total_steps = epochs * ((len(train_rows) + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=lr * 0.05)

    t0 = time.time()
    step = 0
    for ep in range(epochs):
        perm = torch.randperm(len(train_rows), generator=rng).tolist()
        ep_loss = 0.0
        ep_n = 0
        for i in range(0, len(perm), batch_size):
            batch = [train_rows[j] for j in perm[i : i + batch_size]]
            max_len = max(len(x[0]) for x in batch)
            inp = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
            attn = torch.zeros((len(batch), max_len), dtype=torch.long)
            last_pos = []
            targets = []
            for b_idx, (p_ids, ans_id) in enumerate(batch):
                L = len(p_ids)
                inp[b_idx, :L] = torch.tensor(p_ids, dtype=torch.long)
                attn[b_idx, :L] = 1
                last_pos.append(L - 1)
                targets.append(ans_id)
            inp = inp.to(device)
            attn = attn.to(device)
            pos_t = torch.tensor(last_pos, dtype=torch.long, device=device)
            tgt_t = torch.tensor(targets, dtype=torch.long, device=device)

            opt.zero_grad(set_to_none=True)
            logits = model(input_ids=inp, attention_mask=attn).logits
            pred_logits = logits[torch.arange(len(batch), device=device), pos_t, :].to(torch.float32)
            loss = F.cross_entropy(pred_logits, tgt_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            step += 1
            ep_loss += float(loss.item()) * len(batch)
            ep_n += len(batch)

    elapsed = time.time() - t0
    # Extract adapter dict (fp16) and detach cleanly
    modules_dict = {}
    total_norm_sq = 0.0
    for name, w in wrappers.items():
        A = w.lora_A.detach().cpu().to(torch.float16)
        B = w.lora_B.detach().cpu().to(torch.float16)
        d = (B.float() @ A.float()) * (alpha / r)
        total_norm_sq += float((d * d).sum().item())
        modules_dict[name] = {"A": A, "B": B, "r": r, "alpha": alpha}
    detach_lora(model, wrappers)

    adapter = {
        "task": task_name,
        "variant": variant,
        "base_model": taskdata.MODEL_ID,
        "base_revision": taskdata.MODEL_REV,
        "r": r,
        "alpha": alpha,
        "train_epochs": epochs,
        "train_lr": lr,
        "train_seed": task_seed,
        "frobenius_norm": math.sqrt(total_norm_sq),
        "modules": modules_dict,
    }

    # Evaluate on held-out test split (exact unpadded greedy next-token!)
    deltas = lora_utils.adapter_to_dense_deltas(adapter, dtype=torch.float32)
    mods, backups = lora_utils.apply_deltas_exact(model, deltas)
    test_res = lora_utils.score_next_token_items(model, tok, splits["test"], batch_size=16)
    lora_utils.restore_weights_exact(mods, backups)

    print(
        f"[{task_name}:{variant}] r={r} alpha={alpha:.0f} ep={epochs} "
        f"final_loss={ep_loss/ep_n:.4f} test_acc={test_res['accuracy']:.4f} "
        f"frob={adapter['frobenius_norm']:.3f} time={elapsed:.1f}s",
        flush=True,
    )
    return adapter, test_res["accuracy"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    ap.add_argument("--only", nargs="*", help="optional list of task:variant specs to train")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    dtype = torch.bfloat16 if args.device in ("mps", "cuda") else torch.float32
    print(f"Loading {args.model_dir} on {args.device} ({dtype})...", flush=True)
    tok, model = lora_utils.load_base_model(args.model_dir, dtype=dtype, device=args.device)
    for p in model.parameters():
        p.requires_grad_(False)

    # Compute base accuracies first
    specs = []
    for t in taskdata.TEST_TASK_GENERATORS:
        specs.append((t, "std"))
    for t in ("triage", "dispatch", "protocol"):
        specs.append((t, "skew"))
    for t in taskdata.TRAIN_TASK_GENERATORS:
        specs.append((t, "std"))

    if args.only:
        wanted = set(args.only)
        specs = [(t, v) for t, v in specs if f"{t}:{v}" in wanted]

    seen_tasks = sorted({t for t, _ in specs})
    base_accs = {}
    for t in seen_tasks:
        sp = taskdata.build_task_splits(t)
        res = lora_utils.score_next_token_items(model, tok, sp["test"], batch_size=16)
        base_accs[t] = res["accuracy"]
        print(f"  base[{t:<10}] test_acc={res['accuracy']:.4f}", flush=True)

    summary = {"base_acc": base_accs, "adapters": {}}
    for t, v in specs:
        adapter, acc = train_single_adapter(model, tok, t, variant=v, device=args.device)
        fname = f"{t}_{v}.pt"
        fpath = os.path.join(args.out_dir, fname)
        torch.save(adapter, fpath)
        sha = lora_utils.file_sha256(fpath)
        summary["adapters"][f"{t}:{v}"] = {
            "file": fname,
            "sha256": sha,
            "r": adapter["r"],
            "alpha": adapter["alpha"],
            "frobenius_norm": adapter["frobenius_norm"],
            "test_acc": acc,
            "base_acc": base_accs[t],
        }

    sum_path = os.path.join(args.out_dir, "train_summary.json")
    with open(sum_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary to {sum_path}")


if __name__ == "__main__":
    main()
