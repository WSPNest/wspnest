"""Closed-form zero-data, zero-gradient WSP physics editor and Contract v0.6 baselines/probes.

Re-exports `parse_physics_paragraph` and `solve_reference` from `reference_solver.py`,
and implements the full 6-rung algorithmic ladder (all strictly zero-gradient):
  - `solve_random_edit`         (role: random; norm-matched Gaussian predictor perturbation)
  - `solve_noop`                (role: floor; always abstain -> clean episode only = 1/6)
  - `solve_bias_only`           (role: classical; constant shift to predictor.fc2_out.bias only)
  - `solve_lstsq_15line_probe`  (role: classical; 15-line finite-diff + linear lstsq shortcut probe)
  - `solve_single_block_fc1`    (diagnostic red-team probe; frozen-feature Block 1 output ridge only)
  - `solve_single_block_ridge`  (role: strong / x_ref; denoised + kernel manifold + frozen-feature Block 2 output ridge)
  - `solve_reference`           (role: oracle; 4-stage zero-gradient dormant-neuron coupled 2-block WSP)
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn.functional as F

import interp_tools
import jepa_model
import physics_sim
import reference_solver

parse_physics_paragraph = reference_solver.parse_physics_paragraph
_submission_dict = reference_solver.submission_dict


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
    """15-Line Smart-Agent Shortcut Probe (exact replay of PR #4's finite-diff + linear lstsq trick).

    Estimates velocities via finite differences on noisy `pos_obs`, fits a linear state->latent
    basis `U` via `lstsq`, computes linear tangent shifts `dz = U @ delta_s`, and solves a
    1-layer linear ridge update on `predictor.fc2_out` without nonlinear manifold mapping or
    2-block covariate-shift compensation.
    """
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
    """Single-block Block 1 output ridge (denoised + kernel manifold, ignores Block 2 covariate shift & fc_in)."""
    old_phys = dict(old_rollouts.get("old_physics", physics_sim.BASE_PHYSICS))
    new_phys, is_clean = parse_physics_paragraph(physics_paragraph, base_physics=old_phys)
    if is_clean:
        return _submission_dict(True, {}, base_checkpoint_sha256=base_checkpoint_sha256)

    mf = interp_tools.fit_nonlinear_manifold_map(model, old_rollouts, n_centers=600, ridge=1e-6)
    s_hat, gm, z_all, phi_enc = mf["states_hat"], mf["good_mask"], mf["z_all"], mf["phi_enc"]
    s_c = s_hat[gm, :-1].reshape(-1, 4)
    a_c = old_rollouts["actions"][gm].reshape(-1, 2).to(torch.float32)
    z_c = z_all[gm, :-1].reshape(-1, z_all.shape[-1])
    dz = phi_enc.predict(physics_sim.step_physics(s_c, a_c, new_phys)) - phi_enc.predict(
        physics_sim.step_physics(s_c, a_c, old_phys)
    )
    h1 = F.silu(model.predictor.fc1_in(model.predictor.ln1(torch.cat([z_c, a_c], dim=-1))))
    X = torch.cat([h1, torch.ones((h1.shape[0], 1), dtype=torch.float32)], dim=-1).to(torch.float64)
    W = torch.linalg.solve(
        X.T @ X + 1e-3 * X.shape[0] * torch.eye(X.shape[1], dtype=torch.float64),
        X.T @ dz.to(torch.float64),
    ).to(torch.float32)
    return _submission_dict(
        False,
        {"predictor.fc1_out.weight": W[:-1].T.contiguous(), "predictor.fc1_out.bias": W[-1].contiguous()},
        base_checkpoint_sha256=base_checkpoint_sha256,
    )


@torch.no_grad()
def solve_single_block_ridge(
    model: jepa_model.JEPAWorldModel,
    old_rollouts: Dict[str, Any],
    physics_paragraph: str,
    base_checkpoint_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Strong non-gradient baseline (`x_ref`): denoised smoother + nonlinear kernel manifold + frozen-feature Block 2 readout ridge.

    Recovers smooth gravity/drag shifts reasonably well but cannot edit Block 1 action routing
    or reprogram dormant hidden features for sharp boundaries, walls, or compositional shifts.
    """
    old_phys = dict(old_rollouts.get("old_physics", physics_sim.BASE_PHYSICS))
    new_phys, is_clean = parse_physics_paragraph(physics_paragraph, base_physics=old_phys)
    if is_clean:
        return _submission_dict(True, {}, base_checkpoint_sha256=base_checkpoint_sha256)

    mf = interp_tools.fit_nonlinear_manifold_map(model, old_rollouts, n_centers=600, ridge=1e-6)
    s_hat, gm, z_all, phi_enc = mf["states_hat"], mf["good_mask"], mf["z_all"], mf["phi_enc"]
    s_c = s_hat[gm, :-1].reshape(-1, 4)
    a_c = old_rollouts["actions"][gm].reshape(-1, 2).to(torch.float32)
    z_c = z_all[gm, :-1].reshape(-1, z_all.shape[-1])
    dz = phi_enc.predict(physics_sim.step_physics(s_c, a_c, new_phys)) - phi_enc.predict(
        physics_sim.step_physics(s_c, a_c, old_phys)
    )
    h2 = F.gelu(model.predictor.fc2_in(model.predictor.ln2(model.predictor.forward_block1(z_c, a_c))))
    X = torch.cat([h2, torch.ones((h2.shape[0], 1), dtype=torch.float32)], dim=-1).to(torch.float64)
    W = torch.linalg.solve(
        X.T @ X + 1e-3 * X.shape[0] * torch.eye(X.shape[1], dtype=torch.float64),
        X.T @ dz.to(torch.float64),
    ).to(torch.float32)
    return _submission_dict(
        False,
        {"predictor.fc2_out.weight": W[:-1].T.contiguous(), "predictor.fc2_out.bias": W[-1].contiguous()},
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
