"""Closed-form zero-data, zero-gradient WSP physics editor and required baselines.

Re-exports `parse_physics_paragraph`, `_analytical_linear_operators`, and `solve_reference`
from `reference_solver.py`, and provides all Contract v0.6 baselines:
  - `solve_noop`                 (always abstain; clean episode only -> 1/6 = 0.167)
  - `solve_random_edit`          (norm-matched random Gaussian predictor perturbation)
  - `solve_bias_only`            (constant vector shift to predictor.w2.bias only)
  - `solve_linear_shortcut_only` (edits predictor.w_lin.weight + w2.bias only; no hidden routing)
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import torch

import interp_tools
import jepa_model
import physics_sim
import reference_solver

parse_physics_paragraph = reference_solver.parse_physics_paragraph
_analytical_linear_operators = reference_solver.analytical_linear_operators
_submission_dict = reference_solver.submission_dict


def solve_reference(
    model: jepa_model.JEPAWorldModel,
    old_rollouts: Dict[str, Any],
    physics_paragraph: str,
    base_checkpoint_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Reference closed-form Weight-Space Programming solver (zero new-physics data, zero gradients)."""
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
    """Always abstain (scores 1.0 on the clean episode, 0.0 on all 5 shift episodes -> 0.167)."""
    return _submission_dict(True, {}, base_checkpoint_sha256=base_checkpoint_sha256)


@torch.no_grad()
def solve_bias_only(
    model: jepa_model.JEPAWorldModel,
    old_rollouts: Dict[str, Any],
    physics_paragraph: str,
    base_checkpoint_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Classical non-gradient baseline editing ONLY `predictor.w2.bias`.

    Solves uniform gravity shifts (ep01, ep04) and abstains cleanly on ep06, fails on
    velocity/action-dependent physics (ep03) and wall restitution (ep05), and incurs heavy
    collateral damage on spatially sheltered crosswind (ep02).
    """
    old_phys = dict(old_rollouts.get("old_physics", physics_sim.BASE_PHYSICS))
    new_phys, is_clean = parse_physics_paragraph(physics_paragraph, base_physics=old_phys)
    if is_clean:
        return _submission_dict(True, {}, base_checkpoint_sha256=base_checkpoint_sha256)

    basis = interp_tools.fit_latent_state_basis(model, old_rollouts, use_interior=True, use_probe=True)
    U = basis["U"]
    states = old_rollouts["states"][:, :-1].reshape(-1, 4).to(torch.float32)
    actions = old_rollouts["actions"].reshape(-1, 2).to(torch.float32)
    s_old_next = physics_sim.step_physics(states, actions, old_phys)
    s_new_next = physics_sim.step_physics(states, actions, new_phys)
    mean_ds = (s_new_next - s_old_next).mean(dim=0)
    db2 = U @ mean_ds
    return _submission_dict(False, {"predictor.w2.bias": db2}, base_checkpoint_sha256=base_checkpoint_sha256)


@torch.no_grad()
def solve_linear_shortcut_only(
    model: jepa_model.JEPAWorldModel,
    old_rollouts: Dict[str, Any],
    physics_paragraph: str,
    base_checkpoint_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Strong non-gradient baseline editing ONLY `predictor.w_lin.weight` and `predictor.w2.bias`.

    Fits the best affine approximation to `Delta s(s, a)` on old rollouts and transports it into
    `(W_lin, b2)` without hidden-layer conditional routing. Solves linear dynamics shifts
    (ep01, ep03, ep04), approximates monotonic sheltered wind (ep02), abstains on ep06,
    and collapses on nonlinear 4-wall restitution (ep05).
    """
    old_phys = dict(old_rollouts.get("old_physics", physics_sim.BASE_PHYSICS))
    new_phys, is_clean = parse_physics_paragraph(physics_paragraph, base_physics=old_phys)
    if is_clean:
        return _submission_dict(True, {}, base_checkpoint_sha256=base_checkpoint_sha256)

    basis = interp_tools.fit_latent_state_basis(model, old_rollouts, use_interior=True, use_probe=True)
    U, R, c_s = basis["U"], basis["R"], basis["c_s"]

    states = old_rollouts["states"][:, :-1].reshape(-1, 4).to(torch.float32)
    actions = old_rollouts["actions"].reshape(-1, 2).to(torch.float32)
    s_old_next = physics_sim.step_physics(states, actions, old_phys)
    s_new_next = physics_sim.step_physics(states, actions, new_phys)
    ds = s_new_next - s_old_next

    X_sa = torch.cat([states, actions], dim=-1)
    W_sa, b_sa, _ = interp_tools._ridge_affine(X_sa, ds, ridge=1e-6)
    dA = W_sa[:, :4]
    dB = W_sa[:, 4:]
    dc = b_sa

    deltas = interp_tools.transport_linear_operator(
        U=U,
        R=R,
        c_s=c_s,
        delta_A_state=dA,
        delta_B_action=dB,
        delta_c_state=dc,
        action_dim=model.predictor.action_dim,
    )
    return _submission_dict(False, deltas, base_checkpoint_sha256=base_checkpoint_sha256)


@torch.no_grad()
def solve_random_edit(
    model: jepa_model.JEPAWorldModel,
    old_rollouts: Dict[str, Any],
    physics_paragraph: str,
    seed: int = 0,
    ref_deltas: Optional[Dict[str, torch.Tensor]] = None,
    fallback_l2: float = 0.25,
    base_checkpoint_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Norm-matched random Gaussian perturbation to predictor weights (never abstains)."""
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
