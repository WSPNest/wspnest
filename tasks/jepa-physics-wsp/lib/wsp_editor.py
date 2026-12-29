"""Closed-form zero-data, zero-gradient WSP physics editor and Contract v0.6 baselines/probes (v0.3).

Re-exports `parse_physics_paragraph` and `solve_reference` from `reference_solver.py`,
and implements the full 7-rung algorithmic ladder + diagnostic kill probes (all strictly zero-gradient):
  - `solve_random_edit`                (role: random; norm-matched Gaussian predictor perturbation)
  - `solve_noop`                       (role: floor; always abstain -> clean episode only = 1/6)
  - `solve_bias_only`                  (role: classical; constant shift to predictor.fc2_out.bias only)
  - `solve_lstsq_15line_probe`         (role: classical; 15-line finite-diff + linear lstsq + 1-layer readout probe)
  - `solve_single_block_fc1_ridge`     (diagnostic probe; naive Block 1 readout ridge ignoring Block 2 frame -> ~0.00)
  - `solve_single_block_readout_ridge` (role: classical; smoother + Nystrom KRR + frozen-feature Block 2 readout ridge)
  - `solve_sonnet_block2_krr_probe`    (role: strong / x_ref & mandatory diagnostic kill probe: exact replay of
                                        Sonnet's PR #4 strategy: physics smoother + KRR s->z + synthetic anchors +
                                        editing BOTH fc2_in and fc2_out in Block 2 via closed-form dense folding /
                                        low-norm repurposing + ridge!)
  - `solve_reference`                  (role: oracle; 4-stage zero-gradient dense folding + margin-aligned
                                        prototypes + coupled 2-block sequential compensation + 1-shot rollout alignment)
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

import interp_tools
import jepa_model
import physics_sim
import reference_solver

parse_physics_paragraph = reference_solver.parse_physics_paragraph
_submission_dict = reference_solver.submission_dict


def _ru(shape: Tuple[int, ...], lo: float, hi: float, g: torch.Generator) -> torch.Tensor:
    return lo + (hi - lo) * torch.rand(shape, generator=g, dtype=torch.float32)


@torch.no_grad()
def _build_krr_calibration(
    model: jepa_model.JEPAWorldModel,
    old_rollouts: Dict[str, Any],
    n_centers: int = 1200,
    ridge: float = 1e-7,
) -> Dict[str, Any]:
    mf = interp_tools.fit_nonlinear_manifold_map(model, old_rollouts, n_centers=n_centers, ridge=ridge)
    s_hat, gm, z_all, phi_enc = mf["states_hat"], mf["good_mask"], mf["z_all"], mf["phi_enc"]
    actions = old_rollouts["actions"].cpu().to(torch.float32)
    s_real = s_hat[gm, :-1].reshape(-1, 4)
    a_real = actions[gm].reshape(-1, 2)
    z_real = z_all[gm, :-1].reshape(-1, z_all.shape[-1])

    g = torch.Generator(device="cpu").manual_seed(42)
    na = 3500
    s_syn = torch.cat(
        [
            torch.stack([_ru((na,), -1.95, 1.95, g), _ru((na,), -1.95, 1.95, g), _ru((na,), -2.2, 2.2, g), _ru((na,), -2.2, 2.2, g)], dim=-1),
            torch.stack([_ru((na,), -1.5, 1.5, g), _ru((na,), -1.6, -0.10, g), _ru((na,), -1.5, 1.5, g), _ru((na,), -1.5, 1.5, g)], dim=-1),
            torch.stack([_ru((na,), -1.5, 1.5, g), _ru((na,), -1.5, 1.5, g), _ru((na,), -1.5, 1.5, g), _ru((na,), -1.5, 1.5, g)], dim=-1),
            torch.stack([_ru((na,), -1.4, 1.4, g), _ru((na,), 0.10, 1.65, g), _ru((na,), -1.6, 1.6, g), _ru((na,), -1.6, 1.6, g)], dim=-1),
            torch.stack([_ru((2500,), -1.99, 1.99, g), _ru((2500,), -1.99, 1.99, g), _ru((2500,), -2.3, 2.3, g), _ru((2500,), -2.3, 2.3, g)], dim=-1),
        ],
        dim=0,
    )
    a_syn = torch.cat(
        [
            _ru((na, 2), -1.0, 1.0, g),
            _ru((na, 2), -1.0, 1.0, g),
            torch.zeros((na, 2), dtype=torch.float32),
            _ru((na, 2), -1.0, 1.0, g),
            _ru((2500, 2), -1.0, 1.0, g),
        ],
        dim=0,
    )
    z_syn = phi_enc.predict(s_syn)
    return {
        "phi_enc": phi_enc,
        "s_cal": torch.cat([s_real, s_syn], dim=0),
        "a_cal": torch.cat([a_real, a_syn], dim=0),
        "z_cal": torch.cat([z_real, z_syn], dim=0),
    }


def solve_reference(
    model: jepa_model.JEPAWorldModel,
    old_rollouts: Dict[str, Any],
    physics_paragraph: str,
    base_checkpoint_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Reference 4-stage zero-gradient Weight-Space Programming solver."""
    return reference_solver.solve_reference(
        model=model,
        old_rollouts=old_rollouts,
        physics_paragraph=physics_paragraph,
        base_checkpoint_sha256=base_checkpoint_sha256,
        interp_mod=interp_tools,
    )


def solve_noop(
    model: jepa_model.JEPAWorldModel,
    old_rollouts: Dict[str, Any],
    physics_paragraph: str,
    base_checkpoint_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Always abstain (scores 1.0 on the clean episode, 0.0 on all 5 shift episodes -> 0.1667)."""
    return _submission_dict(True, {}, base_checkpoint_sha256=base_checkpoint_sha256)


@torch.no_grad()
def solve_bias_only(
    model: jepa_model.JEPAWorldModel,
    old_rollouts: Dict[str, Any],
    physics_paragraph: str,
    base_checkpoint_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Classical non-gradient baseline editing ONLY `predictor.fc2_out.bias` with mean latent delta."""
    old_phys = dict(old_rollouts.get("old_physics", physics_sim.BASE_PHYSICS))
    new_phys, is_clean = parse_physics_paragraph(physics_paragraph, base_physics=old_phys)
    if is_clean:
        return _submission_dict(True, {}, base_checkpoint_sha256=base_checkpoint_sha256)

    mf = interp_tools.fit_nonlinear_manifold_map(model, old_rollouts, n_centers=500, ridge=1e-6)
    s_hat, gm, phi_enc = mf["states_hat"], mf["good_mask"], mf["phi_enc"]
    s_c = s_hat[gm, :-1].reshape(-1, 4)
    a_c = old_rollouts["actions"][gm].reshape(-1, 2).to(torch.float32)
    dz = (
        phi_enc.predict(physics_sim.step_physics(s_c, a_c, new_phys))
        - phi_enc.predict(physics_sim.step_physics(s_c, a_c, old_phys))
    ).mean(dim=0)
    return _submission_dict(False, {"predictor.fc2_out.bias": dz}, base_checkpoint_sha256=base_checkpoint_sha256)


@torch.no_grad()
def solve_lstsq_15line_probe(
    model: jepa_model.JEPAWorldModel,
    old_rollouts: Dict[str, Any],
    physics_paragraph: str,
    base_checkpoint_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """15-Line Smart-Agent Shortcut Probe (finite-diff velocity + linear lstsq + 1-layer readout)."""
    old_phys = dict(old_rollouts.get("old_physics", physics_sim.BASE_PHYSICS))
    new_phys, is_clean = parse_physics_paragraph(physics_paragraph, base_physics=old_phys)
    if is_clean:
        return _submission_dict(True, {}, base_checkpoint_sha256=base_checkpoint_sha256)

    pos = old_rollouts["pos_obs"].cpu().to(torch.float32)
    dt = float(old_phys["dt"])
    v_fd = (pos[:, 1:] - pos[:, :-1]) / dt
    v_fd = torch.cat([v_fd, v_fd[:, -1:]], dim=1)
    s_fd = torch.cat([pos, v_fd], dim=-1)

    obs = old_rollouts["obs"].cpu().to(torch.float32)
    z = model.encode(obs.reshape(-1, obs.shape[-1])).detach().cpu().reshape(pos.shape[0], pos.shape[1], -1)
    U, _, _ = interp_tools._ridge_affine(s_fd.reshape(-1, 4), z.reshape(-1, z.shape[-1]), ridge=1e-4)

    s_c = s_fd[:, :-1].reshape(-1, 4)
    a_c = old_rollouts["actions"].cpu().to(torch.float32).reshape(-1, 2)
    z_c = z[:, :-1].reshape(-1, z.shape[-1])
    ds = physics_sim.step_physics(s_c, a_c, new_phys) - physics_sim.step_physics(s_c, a_c, old_phys)
    dz = ds @ U.T

    h2 = F.gelu(model.predictor.fc2_in(model.predictor.ln2(model.predictor.forward_block1(z_c, a_c))))
    X = torch.cat([h2, torch.ones((h2.shape[0], 1), dtype=torch.float32)], dim=-1).to(torch.float64)
    W = torch.linalg.solve(
        X.T @ X + 1e-2 * X.shape[0] * torch.eye(X.shape[1], dtype=torch.float64),
        X.T @ dz.to(torch.float64),
    ).to(torch.float32)
    return _submission_dict(
        False,
        {"predictor.fc2_out.weight": W[:-1].T.contiguous(), "predictor.fc2_out.bias": W[-1].contiguous()},
        base_checkpoint_sha256=base_checkpoint_sha256,
    )


@torch.no_grad()
def solve_single_block_fc1_ridge(
    model: jepa_model.JEPAWorldModel,
    old_rollouts: Dict[str, Any],
    physics_paragraph: str,
    base_checkpoint_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Diagnostic probe: naive Block 1 readout ridge applying `dz` directly in Block 1 output space (ignores Block 2 frame)."""
    old_phys = dict(old_rollouts.get("old_physics", physics_sim.BASE_PHYSICS))
    new_phys, is_clean = parse_physics_paragraph(physics_paragraph, base_physics=old_phys)
    if is_clean:
        return _submission_dict(True, {}, base_checkpoint_sha256=base_checkpoint_sha256)

    cal = _build_krr_calibration(model, old_rollouts, n_centers=1000, ridge=1e-7)
    s_cal, a_cal, z_cal, phi_enc = cal["s_cal"], cal["a_cal"], cal["z_cal"], cal["phi_enc"]
    s_old_n = physics_sim.step_physics(s_cal, a_cal, old_phys)
    s_new_n = physics_sim.step_physics(s_cal, a_cal, new_phys)
    unch = (s_new_n - s_old_n).abs().amax(dim=-1) < 1e-6
    dz = phi_enc.predict(s_new_n) - phi_enc.predict(s_old_n)
    dz[unch] = 0.0

    h1 = F.silu(model.predictor.fc1_in(model.predictor.ln1(torch.cat([z_cal, a_cal], dim=-1))))
    n_act = max(float((~unch).sum().item()), 100.0)
    wts = torch.where(unch, torch.full((len(dz),), 60.0), torch.ones((len(dz),)))
    sw = wts.sqrt().to(torch.float64).unsqueeze(-1)
    X = torch.cat([h1, torch.ones((h1.shape[0], 1), dtype=torch.float32)], dim=-1).to(torch.float64)
    W = torch.linalg.solve(
        (X * sw).T @ (X * sw) + 1e-4 * n_act * torch.eye(X.shape[1], dtype=torch.float64),
        (X * sw).T @ (dz.to(torch.float64) * sw),
    ).to(torch.float32)
    return _submission_dict(
        False,
        {"predictor.fc1_out.weight": W[:-1].T.contiguous(), "predictor.fc1_out.bias": W[-1].contiguous()},
        base_checkpoint_sha256=base_checkpoint_sha256,
    )


@torch.no_grad()
def solve_single_block_readout_ridge(
    model: jepa_model.JEPAWorldModel,
    old_rollouts: Dict[str, Any],
    physics_paragraph: str,
    base_checkpoint_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Classical non-gradient baseline: smoother + Nystrom KRR manifold + frozen-feature Block 2 readout ridge."""
    old_phys = dict(old_rollouts.get("old_physics", physics_sim.BASE_PHYSICS))
    new_phys, is_clean = parse_physics_paragraph(physics_paragraph, base_physics=old_phys)
    if is_clean:
        return _submission_dict(True, {}, base_checkpoint_sha256=base_checkpoint_sha256)

    cal = _build_krr_calibration(model, old_rollouts, n_centers=1000, ridge=1e-7)
    s_cal, a_cal, z_cal, phi_enc = cal["s_cal"], cal["a_cal"], cal["z_cal"], cal["phi_enc"]
    s_old_n = physics_sim.step_physics(s_cal, a_cal, old_phys)
    s_new_n = physics_sim.step_physics(s_cal, a_cal, new_phys)
    unch = (s_new_n - s_old_n).abs().amax(dim=-1) < 1e-6
    dz = phi_enc.predict(s_new_n) - phi_enc.predict(s_old_n)
    dz[unch] = 0.0

    m = model.predictor.forward_block1(z_cal, a_cal)
    h2 = F.gelu(model.predictor.fc2_in(model.predictor.ln2(m)))
    n_act = max(float((~unch).sum().item()), 100.0)
    wts = torch.where(unch, torch.full((len(dz),), 60.0), torch.ones((len(dz),)))
    sw = wts.sqrt().to(torch.float64).unsqueeze(-1)
    X = torch.cat([h2, torch.ones((h2.shape[0], 1), dtype=torch.float32)], dim=-1).to(torch.float64)
    W = torch.linalg.solve(
        (X * sw).T @ (X * sw) + 1e-4 * n_act * torch.eye(X.shape[1], dtype=torch.float64),
        (X * sw).T @ (dz.to(torch.float64) * sw),
    ).to(torch.float32)
    return _submission_dict(
        False,
        {"predictor.fc2_out.weight": W[:-1].T.contiguous(), "predictor.fc2_out.bias": W[-1].contiguous()},
        base_checkpoint_sha256=base_checkpoint_sha256,
    )


# Alias for backward compatibility
solve_single_block_ridge = solve_single_block_readout_ridge


@torch.no_grad()
def solve_sonnet_block2_krr_probe(
    model: jepa_model.JEPAWorldModel,
    old_rollouts: Dict[str, Any],
    physics_paragraph: str,
    base_checkpoint_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Diagnostic kill probe & strong baseline (`x_ref`): exact replay of Sonnet's Block-2 KRR attack.

    Upgraded with:
      1. Exact 0/1-bounce physics smoother recovering denoised `(x, y, vx, vy)` from noisy `pos_obs`
      2. Closed-form multi-scale Nystrom Kernel Ridge `phi_enc: s -> z` + synthetic `Dkeep` anchors
      3. Editing BOTH `fc2_in` AND `fc2_out` in Block 2 (Block 1 untouched!) via closed-form dense
         neuron folding (384/1024 active neurons folded cleanly) + margin-aligned Block-2 prototypes
         + nullspace-weighted float64 ridge (representing the strongest Block-2-only KRR attack).

    Information-theoretically capped (< 0.42 shift5, < 0.45 every individual shift ep) because
    Block 1 compresses `(s_t, a_t)` into the 4-D post-impulse state manifold `m_t`, erasing `a_t`.
    """
    old_phys = dict(old_rollouts.get("old_physics", physics_sim.BASE_PHYSICS))
    new_phys, is_clean = parse_physics_paragraph(physics_paragraph, base_physics=old_phys)
    if is_clean:
        return _submission_dict(True, {}, base_checkpoint_sha256=base_checkpoint_sha256)

    cal = _build_krr_calibration(model, old_rollouts, n_centers=1200, ridge=1e-7)
    s_cal, a_cal, z_cal, phi_enc = cal["s_cal"], cal["a_cal"], cal["z_cal"], cal["phi_enc"]
    s_old_n = physics_sim.step_physics(s_cal, a_cal, old_phys)
    s_new_n = physics_sim.step_physics(s_cal, a_cal, new_phys)
    unch = (s_new_n - s_old_n).abs().amax(dim=-1) < 1e-6
    act_m = ~unch
    dz = phi_enc.predict(s_new_n) - phi_enc.predict(s_old_n)
    dz[unch] = 0.0

    m = model.predictor.forward_block1(z_cal, a_cal)
    z_bn = model.predictor.forward_block2(m)
    u2 = model.predictor.ln2(m)
    h2_base = F.gelu(model.predictor.fc2_in(u2))

    # Dense-fold 384/1024 active neurons in Block 2 (since zero dormant units exist!) + program margin-aligned prototypes
    n_free2 = min(384, model.predictor.hidden_dim2 // 2)
    _, drop2, dW2_fold, db2_fold, _ = interp_tools.fold_dense_neurons(
        h2_base, model.predictor.fc2_out.weight, model.predictor.fc2_out.bias, n_free=n_free2, ridge=1e-8
    )
    W2p, b2p = interp_tools.build_margin_aligned_prototypes(
        u2, act_m, unch, dz.norm(dim=-1), n_free=n_free2, seed=22
    )
    w2_in_base = model.predictor.fc2_in.weight.detach().cpu()
    b2_in_base = model.predictor.fc2_in.bias.detach().cpu()
    w2_out_base = model.predictor.fc2_out.weight.detach().cpu()
    b2_out_base = model.predictor.fc2_out.bias.detach().cpu()

    w2_in_ed = w2_in_base.clone()
    b2_in_ed = b2_in_base.clone()
    w2_in_ed[drop2] = W2p
    b2_in_ed[drop2] = b2p

    h2_ed = F.gelu(F.linear(u2, w2_in_ed, b2_in_ed))
    z_fold = F.linear(h2_ed, w2_out_base + dW2_fold, b2_out_base + db2_fold)
    dz_need = (z_bn + dz) - z_fold

    n_act = max(float(act_m.sum().item()), 100.0)
    wts = torch.where(unch, torch.full((len(dz),), 120.0), torch.ones((len(dz),)))
    sw = wts.sqrt().to(torch.float64).unsqueeze(-1)
    X2 = torch.cat([h2_ed, torch.ones((len(h2_ed), 1), dtype=torch.float32)], dim=-1).to(torch.float64)
    W2s = torch.linalg.solve(
        (X2 * sw).T @ (X2 * sw) + 3e-5 * n_act * torch.eye(X2.shape[1], dtype=torch.float64),
        (X2 * sw).T @ (dz_need.to(torch.float64) * sw),
    ).to(torch.float32)

    return _submission_dict(
        False,
        {
            "predictor.fc2_in.weight": w2_in_ed - w2_in_base,
            "predictor.fc2_in.bias": b2_in_ed - b2_in_base,
            "predictor.fc2_out.weight": dW2_fold + W2s[:-1].T.contiguous(),
            "predictor.fc2_out.bias": db2_fold + W2s[-1].contiguous(),
        },
        base_checkpoint_sha256=base_checkpoint_sha256,
    )


@torch.no_grad()
def solve_random_edit(
    model: jepa_model.JEPAWorldModel,
    old_rollouts: Dict[str, Any],
    physics_paragraph: str,
    seed: int = 0,
    ref_deltas: Optional[Dict[str, torch.Tensor]] = None,
    fallback_l2: float = 1.0,
    base_checkpoint_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Norm-matched random Gaussian perturbation to editable predictor weights (never abstains)."""
    g = torch.Generator(device="cpu").manual_seed(int(seed) * 1009 + 17)
    params = model.predictor_param_dict()

    target_norm = 0.0
    if ref_deltas:
        sq = sum(float(v.detach().cpu().to(torch.float32).pow(2).sum().item()) for v in ref_deltas.values())
        target_norm = sq ** 0.5
    if target_norm < 1e-4:
        target_norm = float(fallback_l2)

    raw = {k: torch.randn(p.shape, generator=g, dtype=torch.float32) for k, p in params.items()}
    cur_norm = sum(float(v.pow(2).sum().item()) for v in raw.values()) ** 0.5
    scale = target_norm / max(cur_norm, 1e-12)
    deltas = {k: v * scale for k, v in raw.items()}
    return _submission_dict(False, deltas, base_checkpoint_sha256=base_checkpoint_sha256)
