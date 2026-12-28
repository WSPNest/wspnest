"""Deterministic 2D nonlinear particle physics simulator and swirl-twisted sensor encoder.

State:   s_t = (x, y, vx, vy) in R^4 inside a square chamber [-L, L]^2 (L = 2.0 m)
Action:  a_t = (ax_cmd, ay_cmd) in [-1, 1]^2 (2D thruster command)
Obs:     o_t = Q_obs @ raw_nonlinear_features(s_t) in R^16, where `raw_nonlinear_features`
         applies a smooth global swirl diffeomorphism + nonlinear sensor bank (trigonometric,
         hyperbolic, angular momentum, kinetic energy) rotated by fixed orthogonal `Q_obs`.
         This keeps the state->obs map C^infty smooth and globally invertible while strongly
         breaking linear least-squares inversion in state/latent space.

Supports nonlinear, state-dependent, and compositional multi-regime physics:
  - Uniform gravity (gravity_x, gravity_y)
  - Linear viscous drag (drag_x, drag_y)
  - Nonlinear quadratic aerodynamic drag (-quad_drag * ||v|| * v, optionally above y threshold)
  - Action gains & cross-axis thruster coupling (action_gain_x/y, action_cross_xy/yx)
  - Spatially bounded force field / wind channel (y > wind_y_threshold & x in [wind_x_min, wind_x_max])
  - Inhomogeneous perpendicular magnetic / Coriolis Lorentz field B_z(y) = (coriolis + mag_grad * y) * I[y > mag_y_threshold]
  - Anisotropic 4-wall restitution (wall_restitution_x on x = +/-L, wall_restitution_y on y = +/-L)
"""
from __future__ import annotations

import copy
from typing import Dict, Optional

import torch

OBS_DIM = 16
STATE_DIM = 4
ACTION_DIM = 2
OBS_PROJ_SEED = 20260201

BASE_PHYSICS: Dict[str, float] = {
    "dt": 0.1,
    "box_half": 2.0,
    "gravity_x": 0.0,
    "gravity_y": -0.8,
    "drag_x": 0.20,
    "drag_y": 0.20,
    "quad_drag_x": 0.0,
    "quad_drag_y": 0.0,
    "quad_drag_y_threshold": -10.0,
    "action_gain_x": 1.0,
    "action_gain_y": 1.0,
    "action_cross_xy": 0.0,
    "action_cross_yx": 0.0,
    "wind_x": 0.0,
    "wind_y": 0.0,
    "wind_y_threshold": 0.0,
    "wind_x_min": -10.0,
    "wind_x_max": 10.0,
    "coriolis": 0.0,
    "mag_grad": 0.0,
    "mag_y_threshold": -10.0,
    "wall_restitution_x": 0.90,
    "wall_restitution_y": 0.90,
}


def make_physics(**overrides: float) -> Dict[str, float]:
    """Return a copy of BASE_PHYSICS updated with `overrides`."""
    p = copy.deepcopy(BASE_PHYSICS)
    for k, v in overrides.items():
        if k not in p:
            raise KeyError(f"Unknown physics parameter: {k!r}")
        p[k] = float(v)
    return p


def make_obs_projection(seed: int = OBS_PROJ_SEED) -> torch.Tensor:
    """Deterministic fixed orthogonal 16x16 observation projection matrix Q_obs."""
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    mat = torch.randn((OBS_DIM, OBS_DIM), generator=g, dtype=torch.float64)
    q, r = torch.linalg.qr(mat)
    signs = torch.sign(torch.diag(r))
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    q = q * signs.unsqueeze(0)
    return q.to(torch.float32).contiguous()


def states_to_raw_features(states: torch.Tensor) -> torch.Tensor:
    """Map physical states [..., 4] = (x, y, vx, vy) to 16-D nonlinear sensor features.

    Applies a smooth global swirl diffeomorphism rotating position and velocity frames by
    state-dependent angles alpha(x, y) and beta(x, y, vx, vy) plus trigonometric, hyperbolic,
    angular-momentum, and quadratic energy channels. Purely a function of physical state s_t
    (NEVER encodes any physics parameter).
    """
    x = states[..., 0]
    y = states[..., 1]
    vx = states[..., 2]
    vy = states[..., 3]

    r = torch.sqrt(x * x + y * y + 0.25)
    alpha = 0.85 * r + 0.65 * x - 0.55 * y
    ca = torch.cos(alpha)
    sa = torch.sin(alpha)
    ux = x * ca - y * sa
    uy = x * sa + y * ca
    uvx = vx * ca - vy * sa
    uvy = vx * sa + vy * ca

    beta = 0.55 * (vx - vy) + 0.50 * r
    cb = torch.cos(beta)
    sb = torch.sin(beta)
    wx = ux * cb - uvy * sb
    wy = uy * cb + uvx * sb

    feats = [
        torch.sin(1.25 * ux),
        torch.cos(1.25 * ux),
        torch.sin(1.25 * uy),
        torch.cos(1.25 * uy),
        0.50 * ux,
        0.50 * uy,
        torch.tanh(0.65 * uvx),
        torch.tanh(0.65 * uvy),
        0.45 * wx,
        0.45 * wy,
        0.35 * (ux * uvy - uy * uvx),
        0.35 * (ux * uvx + uy * uvy),
        0.30 * (x * x - y * y),
        0.45 * (x * y),
        0.25 * (vx * vx + vy * vy) - 0.50,
        0.35 * torch.sin(0.85 * (vx + vy) + 0.60 * r),
    ]
    return torch.stack(feats, dim=-1)


def states_to_obs(
    states: torch.Tensor,
    q_obs: Optional[torch.Tensor] = None,
    noise_std: float = 0.0,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Project physical states [..., 4] into R^16 nonlinear observations via orthogonal Q_obs."""
    if q_obs is None:
        q_obs = make_obs_projection()
    q_obs = q_obs.to(device=states.device, dtype=states.dtype)
    raw = states_to_raw_features(states)
    obs = raw @ q_obs.T
    if noise_std > 0.0:
        noise = torch.randn(obs.shape, generator=generator, device=obs.device, dtype=obs.dtype) * float(noise_std)
        obs = obs + noise
    return obs


def step_physics(
    states: torch.Tensor,
    actions: torch.Tensor,
    physics: Dict[str, float],
) -> torch.Tensor:
    """Single symplectic Euler physics step with nonlinear drag, bounded wind, Lorentz field, and anisotropic walls."""
    dt = float(physics["dt"])
    half = float(physics["box_half"])

    x = states[..., 0]
    y = states[..., 1]
    vx = states[..., 2]
    vy = states[..., 3]
    ax_cmd = actions[..., 0]
    ay_cmd = actions[..., 1]

    speed = torch.sqrt(vx * vx + vy * vy + 1e-12)
    wind_mask = (
        (y > float(physics["wind_y_threshold"]))
        & (x >= float(physics["wind_x_min"]))
        & (x <= float(physics["wind_x_max"]))
    ).to(states.dtype)
    qdrag_mask = (y > float(physics["quad_drag_y_threshold"])).to(states.dtype)
    mag_mask = (y > float(physics["mag_y_threshold"])).to(states.dtype)
    bz = (float(physics["coriolis"]) + float(physics["mag_grad"]) * y) * mag_mask

    acc_x = (
        float(physics["gravity_x"])
        - float(physics["drag_x"]) * vx
        - float(physics["quad_drag_x"]) * qdrag_mask * speed * vx
        + float(physics["action_gain_x"]) * ax_cmd
        + float(physics["action_cross_xy"]) * ay_cmd
        + float(physics["wind_x"]) * wind_mask
        - bz * vy
    )
    acc_y = (
        float(physics["gravity_y"])
        - float(physics["drag_y"]) * vy
        - float(physics["quad_drag_y"]) * qdrag_mask * speed * vy
        + float(physics["action_gain_y"]) * ay_cmd
        + float(physics["action_cross_yx"]) * ax_cmd
        + float(physics["wind_y"]) * wind_mask
        + bz * vx
    )

    vx_next = vx + dt * acc_x
    vy_next = vy + dt * acc_y
    x_next = x + dt * vx_next
    y_next = y + dt * vy_next

    rx = float(physics["wall_restitution_x"])
    ry = float(physics["wall_restitution_y"])
    hit_right = x_next > half
    hit_left = x_next < -half
    hit_top = y_next > half
    hit_bottom = y_next < -half

    x_next = torch.where(hit_right, 2.0 * half - x_next, x_next)
    vx_next = torch.where(hit_right, -rx * vx_next, vx_next)
    x_next = torch.where(hit_left, -2.0 * half - x_next, x_next)
    vx_next = torch.where(hit_left, -rx * vx_next, vx_next)

    y_next = torch.where(hit_top, 2.0 * half - y_next, y_next)
    vy_next = torch.where(hit_top, -ry * vy_next, vy_next)
    y_next = torch.where(hit_bottom, -2.0 * half - y_next, y_next)
    vy_next = torch.where(hit_bottom, -ry * vy_next, vy_next)

    x_next = torch.clamp(x_next, -half, half)
    y_next = torch.clamp(y_next, -half, half)
    return torch.stack([x_next, y_next, vx_next, vy_next], dim=-1)


def rollout_physics(
    init_states: torch.Tensor,
    actions: torch.Tensor,
    physics: Dict[str, float],
) -> torch.Tensor:
    """Roll out `H` steps from `init_states [N, 4]` under `actions [N, H, 2]`."""
    seq = [init_states]
    cur = init_states
    horizon = actions.shape[1]
    for t in range(horizon):
        cur = step_physics(cur, actions[:, t], physics)
        seq.append(cur)
    return torch.stack(seq, dim=1)


def _rand_uniform(shape, low: float, high: float, g: torch.Generator) -> torch.Tensor:
    return low + (high - low) * torch.rand(shape, generator=g, dtype=torch.float32)


def sample_regime_trajectories(
    regime: str,
    n: int,
    horizon: int,
    physics: Dict[str, float],
    seed: int,
    alt_physics: Optional[Dict[str, float]] = None,
) -> Dict[str, torch.Tensor]:
    """Deterministically sample `n` H-step trajectories in a specified physical regime."""
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    ref_phys = alt_physics if alt_physics is not None else physics

    if regime == "mixed_old_reference":
        n_free = int(round(0.60 * n))
        n_wall = n - n_free
        d_free = sample_regime_trajectories("free_flight_wide", n_free, horizon, physics, seed + 11)
        d_wall = sample_regime_trajectories("wall_bounce_clean", n_wall, horizon, physics, seed + 29)
        states = torch.cat([d_free["states"], d_wall["states"]], dim=0)
        actions = torch.cat([d_free["actions"], d_wall["actions"]], dim=0)
        perm = torch.randperm(n, generator=g)
        states = states[perm]
        actions = actions[perm]
        return {
            "init_states": states[:, 0].contiguous(),
            "actions": actions.contiguous(),
            "states": states.contiguous(),
        }

    if regime == "paired_action_diff":
        cs0, caa, cab, csa, csb = [], [], [], [], []
        tot = 0
        batch = max(n * 4, 128)
        while tot < n:
            s0 = torch.stack(
                [
                    _rand_uniform((batch,), -0.6, 0.6, g),
                    _rand_uniform((batch,), -0.4, 0.9, g),
                    _rand_uniform((batch,), -0.8, 0.8, g),
                    _rand_uniform((batch,), -0.4, 0.9, g),
                ],
                dim=-1,
            )
            aa = _rand_uniform((batch, horizon, ACTION_DIM), -1.0, 1.0, g)
            ab = _rand_uniform((batch, horizon, ACTION_DIM), -1.0, 1.0, g)
            diff_ok = (aa - ab).abs().mean(dim=(1, 2)) > 0.45
            sa = rollout_physics(s0, aa, physics)
            sb = rollout_physics(s0, ab, physics)
            sar = rollout_physics(s0, aa, ref_phys)
            sbr = rollout_physics(s0, ab, ref_phys)
            ok = (
                diff_ok
                & (sa[..., :2].abs().amax(dim=(1, 2)) < 1.75)
                & (sb[..., :2].abs().amax(dim=(1, 2)) < 1.75)
                & (sar[..., :2].abs().amax(dim=(1, 2)) < 1.75)
                & (sbr[..., :2].abs().amax(dim=(1, 2)) < 1.75)
            )
            idx = torch.nonzero(ok, as_tuple=False).squeeze(-1)
            if idx.numel() > 0:
                tk = idx[: n - tot]
                cs0.append(s0[tk])
                caa.append(aa[tk])
                cab.append(ab[tk])
                csa.append(sa[tk])
                csb.append(sb[tk])
                tot += int(tk.numel())
        return {
            "init_states": torch.cat(cs0, dim=0).contiguous(),
            "actions_a": torch.cat(caa, dim=0).contiguous(),
            "actions_b": torch.cat(cab, dim=0).contiguous(),
            "states_a": torch.cat(csa, dim=0).contiguous(),
            "states_b": torch.cat(csb, dim=0).contiguous(),
        }

    collected_st, collected_act = [], []
    total = 0
    batch = max(n * 5, 256)
    while total < n:
        act = _rand_uniform((batch, horizon, ACTION_DIM), -1.0, 1.0, g)
        if regime == "free_flight_wide":
            s0 = torch.stack(
                [
                    _rand_uniform((batch,), -1.35, 1.35, g),
                    _rand_uniform((batch,), -1.15, 1.35, g),
                    _rand_uniform((batch,), -1.7, 1.7, g),
                    _rand_uniform((batch,), -1.3, 1.7, g),
                ],
                dim=-1,
            )
        elif regime == "wall_bounce_clean":
            s0 = torch.stack(
                [
                    _rand_uniform((batch,), -1.94, 1.94, g),
                    _rand_uniform((batch,), -1.94, 1.94, g),
                    _rand_uniform((batch,), -2.2, 2.2, g),
                    _rand_uniform((batch,), -2.2, 2.2, g),
                ],
                dim=-1,
            )
        elif regime == "free_flight":
            s0 = torch.stack(
                [
                    _rand_uniform((batch,), -1.0, 1.0, g),
                    _rand_uniform((batch,), 0.0, 1.4, g),
                    _rand_uniform((batch,), -1.6, 1.6, g),
                    _rand_uniform((batch,), -1.4, 1.4, g),
                ],
                dim=-1,
            )
        elif regime == "free_flight_keep":
            s0 = torch.stack(
                [
                    _rand_uniform((batch,), -1.0, 1.0, g),
                    _rand_uniform((batch,), -0.1, 1.3, g),
                    _rand_uniform((batch,), -1.2, 1.2, g),
                    _rand_uniform((batch,), -0.5, 1.1, g),
                ],
                dim=-1,
            )
        elif regime == "upper_channel_wind":
            s0 = torch.stack(
                [
                    _rand_uniform((batch,), -0.9, 0.6, g),
                    _rand_uniform((batch,), 0.35, 1.35, g),
                    _rand_uniform((batch,), -1.5, 1.5, g),
                    _rand_uniform((batch,), -0.2, 1.1, g),
                ],
                dim=-1,
            )
        elif regime == "sheltered_vertical_only":
            s0 = torch.stack(
                [
                    _rand_uniform((batch,), -1.2, 1.2, g),
                    _rand_uniform((batch,), -1.4, -0.45, g),
                    torch.zeros((batch,), dtype=torch.float32),
                    _rand_uniform((batch,), -0.4, 0.8, g),
                ],
                dim=-1,
            )
            act[:, :, 0] = 0.0
        elif regime == "upper_magnetic_active":
            s0 = torch.stack(
                [
                    _rand_uniform((batch,), -1.0, 1.0, g),
                    _rand_uniform((batch,), 0.30, 1.35, g),
                    _rand_uniform((batch,), -1.4, 1.4, g),
                    _rand_uniform((batch,), -0.2, 1.1, g),
                ],
                dim=-1,
            )
        elif regime == "lower_unpowered_coast":
            s0 = torch.stack(
                [
                    _rand_uniform((batch,), -1.1, 1.1, g),
                    _rand_uniform((batch,), -1.3, -0.35, g),
                    _rand_uniform((batch,), -1.1, 1.1, g),
                    _rand_uniform((batch,), -0.3, 0.6, g),
                ],
                dim=-1,
            )
            act.zero_()
        elif regime == "wall_bounce_active":
            s0 = torch.stack(
                [
                    _rand_uniform((batch,), -1.92, 1.92, g),
                    _rand_uniform((batch,), -1.92, 1.92, g),
                    _rand_uniform((batch,), -2.0, 2.0, g),
                    _rand_uniform((batch,), -2.0, 2.0, g),
                ],
                dim=-1,
            )
        elif regime == "interior_unpowered_coast":
            s0 = torch.stack(
                [
                    _rand_uniform((batch,), -1.0, 1.0, g),
                    _rand_uniform((batch,), -0.6, 1.0, g),
                    _rand_uniform((batch,), -1.0, 1.0, g),
                    _rand_uniform((batch,), -0.4, 1.0, g),
                ],
                dim=-1,
            )
            act.zero_()
        elif regime == "upper_compositional_active":
            s0 = torch.stack(
                [
                    _rand_uniform((batch,), -0.9, 1.0, g),
                    _rand_uniform((batch,), 0.35, 1.35, g),
                    _rand_uniform((batch,), -1.5, 1.5, g),
                    _rand_uniform((batch,), -0.3, 1.1, g),
                ],
                dim=-1,
            )
        elif regime == "lower_horiz_thrust_only":
            s0 = torch.stack(
                [
                    _rand_uniform((batch,), -1.1, 1.1, g),
                    _rand_uniform((batch,), -1.35, -0.40, g),
                    _rand_uniform((batch,), -1.2, 1.2, g),
                    _rand_uniform((batch,), -0.4, 0.7, g),
                ],
                dim=-1,
            )
            act[:, :, 1] = 0.0
        elif regime == "sheltered_horizontal_only":
            s0 = torch.stack(
                [
                    _rand_uniform((batch,), -1.2, 1.2, g),
                    _rand_uniform((batch,), -1.35, -0.45, g),
                    _rand_uniform((batch,), -1.2, 1.2, g),
                    torch.zeros((batch,), dtype=torch.float32),
                ],
                dim=-1,
            )
            act[:, :, 1] = 0.0
        else:
            raise ValueError(f"Unknown trajectory regime: {regime!r}")

        st = rollout_physics(s0, act, physics)
        st_ref = rollout_physics(s0, act, ref_phys)

        if regime == "wall_bounce_clean":
            vx_flips = (st[:, :-1, 2] * st[:, 1:, 2] < -0.1).sum(dim=1)
            vy_flips = (st[:, :-1, 3] * st[:, 1:, 3] < -0.1).sum(dim=1)
            ok = (st[..., :2].abs().amax(dim=(1, 2)) > 1.80) & (vx_flips <= 1) & (vy_flips <= 1)
        elif regime == "wall_bounce_active":
            near_w = st[:, 1:7, :2].abs().amax(dim=(1, 2)) > 1.85
            ok = near_w & ((st - st_ref).pow(2).mean(dim=(1, 2)) > 0.10)
        elif regime in ("upper_channel_wind", "upper_magnetic_active", "upper_compositional_active"):
            ok = (
                (st[..., :2].abs().amax(dim=(1, 2)) < 1.85)
                & (st_ref[..., :2].abs().amax(dim=(1, 2)) < 1.85)
                & (st[:, :6, 1].amin(dim=1) > 0.15)
            )
        elif regime in (
            "sheltered_vertical_only",
            "lower_unpowered_coast",
            "lower_horiz_thrust_only",
            "sheltered_horizontal_only",
        ):
            ok = (
                (st[..., :2].abs().amax(dim=(1, 2)) < 1.80)
                & (st[..., 1].amax(dim=1) < -0.10)
                & (st_ref[..., 1].amax(dim=1) < -0.10)
            )
        else:
            ok = (
                (st[..., :2].abs().amax(dim=(1, 2)) < 1.78)
                & (st_ref[..., :2].abs().amax(dim=(1, 2)) < 1.78)
            )

        idx = torch.nonzero(ok, as_tuple=False).squeeze(-1)
        if idx.numel() > 0:
            take = idx[: n - total]
            collected_st.append(st[take])
            collected_act.append(act[take])
            total += int(take.numel())

    states = torch.cat(collected_st, dim=0).contiguous()
    actions = torch.cat(collected_act, dim=0).contiguous()
    return {
        "init_states": states[:, 0].contiguous(),
        "actions": actions,
        "states": states,
    }
