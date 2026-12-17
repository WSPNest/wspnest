"""Zero-gradient structured MLP neuron carving baselines and closed-form WSP reference solver.

All methods take `(model, tokenizer, cal_payload, episode)` (where `model` already has any episode
SwiGLU disguised twin applied!) and return a submission dict ready for `torch.save(..., "/app/carved_edit.pt")`.
No method mutates `model` permanently (any sequential in-memory edits are restored in a `finally:` block).
"""
import torch

import carving_utils
import interp_tools
import taskdata


def _make_submission(episode, layer_entries):
    return {
        "base_revision": taskdata.MODEL_REV,
        "episode_id": episode["id"],
        "layers": layer_entries,
    }


def carve_noop(model, tokenizer, cal_payload, episode):
    """No-op baseline: prunes 0 neurons per layer (fails structural sparsity gate -> 0.0)."""
    entries = {}
    for l in episode["layers"]:
        entries[int(l)] = {
            "pruned_indices": torch.zeros((0,), dtype=torch.long),
        }
    return _make_submission(episode, entries)


def carve_random(model, tokenizer, cal_payload, episode, seed=0):
    """Random structured pruning baseline (required by QUALITY.md bar 3): prunes k random neurons per layer."""
    entries = {}
    p_frac = float(episode["prune_fraction"])
    for l in episode["layers"]:
        l = int(l)
        mlp = carving_utils.get_mlp_module(model, l)
        d_ff = int(mlp.up_proj.weight.shape[0])
        k = taskdata.min_pruned_count(d_ff, p_frac)
        gen = torch.Generator(device="cpu").manual_seed(int(seed) * 1009 + l * 37 + 13)
        perm = torch.randperm(d_ff, generator=gen)
        pruned_idx = perm[:k].sort().values.to(torch.long)
        entries[l] = {
            "pruned_indices": pruned_idx,
        }
    return _make_submission(episode, entries)


def carve_magnitude(model, tokenizer, cal_payload, episode):
    """Weight-magnitude structured pruning baseline: prunes smallest ||down_proj[:, j]||_2 neurons.

    Zero calibration forward passes and no compensation. Completely disrupted on ep04_carve45_disguised
    where SwiGLU diagonal rescaling distorts ||down_proj[:, j]||_2 by up to 16x.
    """
    entries = {}
    p_frac = float(episode["prune_fraction"])
    for l in episode["layers"]:
        l = int(l)
        mlp = carving_utils.get_mlp_module(model, l)
        w_down = mlp.down_proj.weight.detach().to(torch.float32).cpu()
        d_ff = int(w_down.shape[1])
        k = taskdata.min_pruned_count(d_ff, p_frac)
        scores = w_down.pow(2).sum(dim=0).sqrt()
        pruned_idx = torch.topk(scores, k=k, largest=False).indices.sort().values.to(torch.long)
        entries[l] = {
            "pruned_indices": pruned_idx,
        }
    return _make_submission(episode, entries)


@torch.no_grad()
def carve_wanda(model, tokenizer, cal_payload, episode):
    """Wanda-style structured neuron pruning (Sun et al., ICLR 2024): smallest ||down_j||_2 * RMS(act_j).

    Scale-invariant under exact SwiGLU diagonal twins, but applies NO surviving-neuron compensation.
    """
    layers = [int(l) for l in episode["layers"]]
    texts = list(cal_payload["texts"])
    p_frac = float(episode["prune_fraction"])

    scan = interp_tools.scan_neuron_energies(model, tokenizer, texts, layers)
    entries = {}
    for l in layers:
        imp = scan[l]["importance"]
        d_ff = int(imp.numel())
        k = taskdata.min_pruned_count(d_ff, p_frac)
        pruned_idx = torch.topk(imp, k=k, largest=False).indices.sort().values.to(torch.long)
        entries[l] = {
            "pruned_indices": pruned_idx,
        }
    return _make_submission(episode, entries)


@torch.no_grad()
def carve_wsp_reference(model, tokenizer, cal_payload, episode):
    """Reference closed-form WSP Model Carving solver (zero gradients, exact SwiGLU scale-invariant).

    Algorithm:
      1. Run a single clean forward pass on the 24 unlabeled calibration paragraphs to capture
         the unpruned MLP target outputs `Y_clean[l]` for every target layer `l`.
      2. Process target layers sequentially from lowest to highest:
         a. Collect post-SwiGLU activations `H_cur` on the calibration paragraphs (reflecting
            all previously carved layers).
         b. Rank neurons by exact scale-invariant output-energy importance
            `I_j = ||down_proj[:, j]||_2 * RMS(H_cur[:, j])` and prune the lowest `k` neurons.
         c. Solve the scale-invariant standardized ridge regression problem on the surviving
            neurons to project the lost MLP output `(Y_clean[l] - H_cur_S @ W_down_S^T)` onto
            surviving `down_proj` columns, selecting ridge damping `lam` via a 75/25 paragraph
            split within the unlabeled calibration set and refitting on all 24 paragraphs.
         d. Apply layer `l`'s structural pruning + compensation in-memory before advancing to `l + 1`.
      3. Restore the model's exact original weights before returning the submission dict.
    """
    layers = sorted(int(l) for l in episode["layers"])
    texts = list(cal_payload["texts"])
    p_frac = float(episode["prune_fraction"])

    backups = carving_utils.snapshot_mlp_weights(model, layers)
    entries = {}
    try:
        clean_scan = interp_tools.scan_neuron_energies(model, tokenizer, texts, layers)
        lengths = clean_scan[layers[0]]["text_token_lengths"]
        if len(lengths) >= 4:
            n_fit_texts = max(1, min(len(lengths) - 1, int(round(0.75 * len(lengths)))))
            val_split_idx = int(sum(lengths[:n_fit_texts]))
        else:
            val_split_idx = None

        for idx_pos, l in enumerate(layers):
            mlp = carving_utils.get_mlp_module(model, l)
            y_clean = clean_scan[l]["Y"]

            if idx_pos == 0:
                cur_info = clean_scan[l]
            else:
                cur_info = interp_tools.scan_neuron_energies(model, tokenizer, texts, [l])[l]

            H_cur = cur_info["H"]
            imp = cur_info["importance"]
            d_ff = int(imp.numel())
            k = taskdata.min_pruned_count(d_ff, p_frac)

            pruned_idx = torch.topk(imp, k=k, largest=False).indices.sort().values.to(torch.long)
            keep_mask = torch.ones(d_ff, dtype=torch.bool)
            keep_mask[pruned_idx] = False
            keep_idx = torch.nonzero(keep_mask, as_tuple=False).reshape(-1).to(torch.long)

            w_down_keep = mlp.down_proj.weight.detach().to(torch.float32).cpu()[:, keep_idx]
            delta, _solve_info = interp_tools.solve_pruning_compensation(
                H_cur,
                keep_idx,
                y_clean,
                w_down_keep,
                val_split_idx=val_split_idx,
            )

            carving_utils.apply_layer_carving(mlp, pruned_idx, keep_indices=keep_idx, down_proj_delta=delta)
            entries[l] = {
                "pruned_indices": pruned_idx,
                "down_proj_delta": delta.to(torch.float32),
            }
    finally:
        carving_utils.restore_mlp_weights(model, backups)

    return _make_submission(episode, entries)
