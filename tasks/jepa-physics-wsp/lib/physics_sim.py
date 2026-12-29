"""Deterministic 2D nonlinear coupled action-state physics simulator and swirl-twisted sensor encoder.

State:   s_t = (x, y, vx, vy) in R^4 inside a square chamber [-L, L]^2 (L = 2.0 m)
Action:  a_t = (ax_cmd, ay_cmd) in [-1, 1]^2 (2D thruster command)
Obs:     o_t = Q_obs @ raw_nonlinear_features(s_t) in R^16, where `raw_nonlinear_features`
         applies a smooth global swirl diffeomorphism + nonlinear sensor bank rotated by
         fixed orthogonal `Q_obs`. C^infty smooth and globally invertible while strongly
         breaking linear least-squares inversion in state/latent space.

Supports coupled nonlinear, state-action, and spatially gated multi-regime physics with a
compactly supported C^1 cubic smoothstep boundary shear layer (`shear_width = 0.25 m`):
  - Uniform gravity (gravity_x, gravity_y)
  - Linear viscous drag (drag_x, drag_y)
  - Nonlinear quadratic aerodynamic drag (-quad_drag * qdrag_mask * ||v|| * v)
  - Spatially gated & state-dependent gimbal-rotated thrusters:
      theta(x, y) = act_rot_0 + act_rot_x * x + act_rot_y * y
      a_rot = act_scale * R(theta(x, y)) @ a_cmd
      a_mod = [[action_gain_x, action_cross_xy], [action_cross_yx, action_gain_y]] @ a_rot
      f_act = (1 - act_mask) * (2.0 * a_cmd) + act_mask * a_mod
  - Spatially bounded force field / wind channel (wind_x, wind_y inside wind_mask)
  - Inhomogeneous perpendicular magnetic Lorentz field B_z(y) = (coriolis + mag_grad * y) * mag_mask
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
BASE_ACTION_GAIN = 2.0

BASE_PHYSICS: Dict[str, float] = {
    "dt": 0.1,
    "box_half": 2.0,
    "shear_width": 0.25,
    "gravity_x": 0.0,
    "gravity_y": -0.80,
    "drag_x": 0.20,
    "drag_y": 0.20,
    "quad_drag_x": 0.0,
    "quad_drag_y": 0.0,
    "quad_drag_y_threshold": -10.0,
    "action_gain_x": BASE_ACTION_GAIN,
    "action_gain_y": BASE_ACTION_GAIN,
    "action_cross_xy": 0.0,
    "action_cross_yx": 0.0,
    "act_rot_0": 0.0,
    "act_rot_x": 0.0,
    "act_rot_y": 0.0,
    "act_scale": 1.0,
    "act_y_threshold": -10.0,
    "act_x_min": -10.0,
    "act_x_max": 10.0,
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


def smoothstep(u: torch.Tensor) -> torch.Tensor:
    """Compactly supported C^1 cubic smoothstep: 0 for u <= 0, 1 for u >= 1, 3u^2 - 2u^3 on (0, 1)."""
    t = u.clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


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
    """Map physical states [..., 4] = (x, y, vx, vy) to 16-D nonlinear sensor features."""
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


def _compute_accelerations(
    states: torch.Tensor,
    actions: torch.Tensor,
    physics: Dict[str, float],
) -> tuple[torch.Tensor, torch.Tensor]:
    x = states[..., 0]
    y = states[..., 1]
    vx = states[..., 2]
    vy = states[..., 3]
    ax_cmd = actions[..., 0]
    ay_cmd = actions[..., 1]

    w = max(float(physics.get("shear_width", 0.25)), 1e-6)
    speed = torch.sqrt(vx * vx + vy * vy + 1e-12)

    wind_mask = (
        smoothstep((y - float(physics["wind_y_threshold"])) / w)
        * smoothstep((x - (float(physics["wind_x_min"]) - w)) / w)
        * smoothstep(((float(physics["wind_x_max"]) + w) - x) / w)
    )
    qdrag_mask = smoothstep((y - float(physics["quad_drag_y_threshold"])) / w)
    mag_mask = smoothstep((y - float(physics["mag_y_threshold"])) / w)
    act_mask = (
        smoothstep((y - float(physics["act_y_threshold"])) / w)
        * smoothstep((x - (float(physics["act_x_min"]) - w)) / w)
        * smoothstep(((float(physics["act_x_max"]) + w) - x) / w)
    )

    bz = (float(physics["coriolis"]) + float(physics["mag_grad"]) * y) * mag_mask

    theta = (
        float(physics["act_rot_0"])
        + float(physics["act_rot_x"]) * x
        + float(physics["act_rot_y"]) * y
    )
    ct = torch.cos(theta)
    st = torch.sin(theta)
    scale = float(physics["act_scale"])
    ax_rot = scale * (ct * ax_cmd - st * ay_cmd)
    ay_rot = scale * (st * ax_cmd + ct * ay_cmd)
    ax_mod = float(physics["action_gain_x"]) * ax_rot + float(physics["action_cross_xy"]) * ay_rot
    ay_mod = float(physics["action_gain_y"]) * ay_rot + float(physics["action_cross_yx"]) * ax_rot

    fx_act = (1.0 - act_mask) * (BASE_ACTION_GAIN * ax_cmd) + act_mask * ax_mod
    fy_act = (1.0 - act_mask) * (BASE_ACTION_GAIN * ay_cmd) + act_mask * ay_mod

    acc_x = (
        float(physics["gravity_x"])
        - float(physics["drag_x"]) * vx
        - float(physics["quad_drag_x"]) * qdrag_mask * speed * vx
        + fx_act
        + float(physics["wind_x"]) * wind_mask
        - bz * vy
    )
    acc_y = (
        float(physics["gravity_y"])
        - float(physics["drag_y"]) * vy
        - float(physics["quad_drag_y"]) * qdrag_mask * speed * vy
        + fy_act
        + float(physics["wind_y"]) * wind_mask
        + bz * vx
    )
    return acc_x, acc_y


def step_impulse_base(
    states: torch.Tensor,
    actions: torch.Tensor,
    physics: Optional[Dict[str, float]] = None,
) -> torch.Tensor:
    """Exact Block 1 symplectic operator-splitting impulse state under BASE_PHYSICS (pre-gravity, pre-drift, pre-wall)."""
    p = BASE_PHYSICS if physics is None else physics
    dt = float(p["dt"])
    x, y, vx, vy = states[..., 0], states[..., 1], states[..., 2], states[..., 3]
    ax_cmd, ay_cmd = actions[..., 0], actions[..., 1]
    vx_i = (1.0 - dt * float(p["drag_x"])) * vx + dt * (float(p["action_gain_x"]) * ax_cmd)
    vy_i = (1.0 - dt * float(p["drag_y"])) * vy + dt * (float(p["action_gain_y"]) * ay_cmd)
    return torch.stack([x, y, vx_i, vy_i], dim=-1)


def step_prewall_impulse(
    states: torch.Tensor,
    actions: torch.Tensor,
    physics: Dict[str, float],
    base_physics: Optional[Dict[str, float]] = None,
) -> torch.Tensor:
    """Pre-wall velocity-impulse intermediate state whose autonomous BASE drift+gravity reproduces `physics`."""
    base = BASE_PHYSICS if base_physics is None else base_physics
    dt = float(physics["dt"])
    acc_x, acc_y = _compute_accelerations(states, actions, physics)
    vx_i = states[..., 2] + dt * (acc_x - float(base["gravity_x"]))
    vy_i = states[..., 3] + dt * (acc_y - float(base["gravity_y"]))
    return torch.stack([states[..., 0], states[..., 1], vx_i, vy_i], dim=-1)


def step_physics(
    states: torch.Tensor,
    actions: torch.Tensor,
    physics: Dict[str, float],
) -> torch.Tensor:
    """Single symplectic Euler physics step with coupled state-action thrusters, shear masks, Lorentz field, and anisotropic walls."""
    dt = float(physics["dt"])
    half = float(physics["box_half"])

    x = states[..., 0]
    y = states[..., 1]
    vx = states[..., 2]
    vy = states[..., 3]
    acc_x, acc_y = _compute_accelerations(states, actions, physics)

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


def sample_persistent_actions(batch: int, horizon: int, g: torch.Generator) -> torch.Tensor:
    """Sample temporally persistent smooth thruster maneuvers in [-1, 1]^2."""
    t = torch.linspace(0.0, 1.0, int(horizon), dtype=torch.float32).view(1, int(horizon), 1)
    a0 = _rand_uniform((batch, 1, ACTION_DIM), -1.0, 1.0, g)
    a1 = _rand_uniform((batch, 1, ACTION_DIM), -1.0, 1.0, g)
    freq = _rand_uniform((batch, 1, ACTION_DIM), 0.4, 1.4, g) * 3.14159265
    phase = _rand_uniform((batch, 1, ACTION_DIM), 0.0, 6.2831853, g)
    amp = _rand_uniform((batch, 1, ACTION_DIM), 0.0, 0.20, g)
    return ((1.0 - t) * a0 + t * a1 + amp * torch.sin(freq * t + phase)).clamp(-1.0, 1.0)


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

    collected_st, collected_act = [], []
    total = 0
    batch = max(n * 8, 400)
    while total < n:
        if regime in ("free_flight_wide", "wall_bounce_clean"):
            # 50% persistent maneuvers + 50% step-varying commands for rich phase-space coverage
            n_p = batch // 2
            act = torch.cat(
                [
                    sample_persistent_actions(n_p, horizon, g),
                    _rand_uniform((batch - n_p, horizon, ACTION_DIM), -1.0, 1.0, g),
                ],
                dim=0,
            )
        else:
            act = sample_persistent_actions(batch, horizon, g)

        if regime == "free_flight_wide":
            s0 = torch.stack(
                [
                    _rand_uniform((batch,), -1.40, 1.40, g),
                    _rand_uniform((batch,), -1.35, 1.40, g),
                    _rand_uniform((batch,), -1.70, 1.70, g),
                    _rand_uniform((batch,), -1.60, 1.70, g),
                ],
                dim=-1,
            )
        elif regime == "wall_bounce_clean":
            s0 = torch.stack(
                [
                    _rand_uniform((batch,), -1.94, 1.94, g),
                    _rand_uniform((batch,), -1.94, 1.94, g),
                    _rand_uniform((batch,), -2.10, 2.10, g),
                    _rand_uniform((batch,), -2.10, 2.10, g),
                ],
                dim=-1,
            )
        elif regime == "free_flight":
            s0 = torch.stack(
                [
                    _rand_uniform((batch,), -0.95, 0.95, g),
                    _rand_uniform((batch,), -0.10, 1.25, g),
                    _rand_uniform((batch,), -1.10, 1.10, g),
                    _rand_uniform((batch,), -0.50, 0.95, g),
                ],
                dim=-1,
            )
        elif regime == "free_flight_keep":
            s0 = torch.stack(
                [
                    _rand_uniform((batch,), -0.95, 0.95, g),
                    _rand_uniform((batch,), -0.25, 1.15, g),
                    _rand_uniform((batch,), -1.00, 1.00, g),
                    _rand_uniform((batch,), -0.45, 0.90, g),
                ],
                dim=-1,
            )
        elif regime == "upper_active":
            s0 = torch.stack(
                [
                    _rand_uniform((batch,), -0.95, 0.95, g),
                    _rand_uniform((batch,), 0.40, 1.35, g),
                    _rand_uniform((batch,), -1.00, 1.00, g),
                    _rand_uniform((batch,), -0.10, 0.90, g),
                ],
                dim=-1,
            )
        elif regime == "channel_active":
            s0 = torch.stack(
                [
                    _rand_uniform((batch,), -0.75, 0.75, g),
                    _rand_uniform((batch,), 0.40, 1.35, g),
                    _rand_uniform((batch,), -1.00, 1.00, g),
                    _rand_uniform((batch,), -0.10, 0.90, g),
                ],
                dim=-1,
            )
        elif regime == "wall_active":
            s0 = torch.stack(
                [
                    _rand_uniform((batch,), -1.90, 1.90, g),
                    _rand_uniform((batch,), -1.90, 1.90, g),
                    _rand_uniform((batch,), -1.75, 1.75, g),
                    _rand_uniform((batch,), -1.75, 1.75, g),
                ],
                dim=-1,
            )
        elif regime == "lower_keep_powered":
            s0 = torch.stack(
                [
                    _rand_uniform((batch,), -1.00, 1.00, g),
                    _rand_uniform((batch,), -1.40, -0.50, g),
                    _rand_uniform((batch,), -0.90, 0.90, g),
                    _rand_uniform((batch,), -0.50, 0.30, g),
                ],
                dim=-1,
            )
        elif regime == "interior_keep_unpowered":
            s0 = torch.stack(
                [
                    _rand_uniform((batch,), -1.00, 1.00, g),
                    _rand_uniform((batch,), -0.60, 1.00, g),
                    _rand_uniform((batch,), -1.00, 1.00, g),
                    _rand_uniform((batch,), -0.40, 0.90, g),
                ],
                dim=-1,
            )
            act.zero_()
        else:
            raise ValueError(f"Unknown trajectory regime: {regime!r}")

        st = rollout_physics(s0, act, physics)
        st_ref = rollout_physics(s0, act, ref_phys)

        if regime == "wall_bounce_clean":
            vx_flips = (st[:, :-1, 2] * st[:, 1:, 2] < -0.1).sum(dim=1)
            vy_flips = (st[:, :-1, 3] * st[:, 1:, 3] < -0.1).sum(dim=1)
            ok = (st[..., :2].abs().amax(dim=(1, 2)) > 1.80) & (vx_flips <= 1) & (vy_flips <= 1)
        elif regime == "wall_active":
            near_w = st[:, 1:9, :2].abs().amax(dim=(1, 2)) > 1.85
            ok = near_w & ((st - st_ref).pow(2).mean(dim=(1, 2)) > 0.30)
        elif regime == "upper_active":
            ok = (
                (st[..., :2].abs().amax(dim=(1, 2)) < 1.85)
                & (st_ref[..., :2].abs().amax(dim=(1, 2)) < 1.85)
                & (st[:, :6, 1].amin(dim=1) > 0.22)
            )
        elif regime == "channel_active":
            ok = (
                (st[..., :2].abs().amax(dim=(1, 2)) < 1.85)
                & (st_ref[..., :2].abs().amax(dim=(1, 2)) < 1.85)
                & (st[:, :6, 1].amin(dim=1) > 0.25)
                & (st[:, :6, 0].abs().amax(dim=1) < 1.00)
            )
        elif regime == "lower_keep_powered":
            ok = (
                (st[..., :2].abs().amax(dim=(1, 2)) < 1.80)
                & (st[..., 1].amax(dim=1) < -0.15)
                & (st_ref[..., 1].amax(dim=1) < -0.15)
            )
        else:
            ok = (
                (st[..., :2].abs().amax(dim=(1, 2)) < 1.75)
                & (st_ref[..., :2].abs().amax(dim=(1, 2)) < 1.75)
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
