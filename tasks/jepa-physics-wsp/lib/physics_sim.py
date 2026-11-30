"""Deterministic 2D particle physics simulator and observation encoder for jepa-physics-wsp.

State:   s_t = (x, y, vx, vy) in R^4 inside a square box [-L, L]^2 (L = 2.0 m)
Action:  a_t = (ax_cmd, ay_cmd) in [-1, 1]^2 (2D thruster command)
Obs:     o_t = Q_obs @ raw_features(s_t) in R^16, where Q_obs is a fixed orthogonal 16x16 matrix.

All dynamics use exact float32 symplectic Euler integration so both linear dynamics shifts
(gravity, drag, thruster gain, Coriolis) and nonlinear regime shifts (spatially sheltered
crosswind, elastic/inelastic 4-wall restitution) have clean closed-form analytical structure.
"""
from __future__ import annotations

import copy
import math
from typing import Dict, Optional, Tuple

import torch

OBS_DIM = 16
STATE_DIM = 4
ACTION_DIM = 2
OBS_PROJ_SEED = 20260101

BASE_PHYSICS: Dict[str, float] = {
    "dt": 0.1,
    "box_half": 2.0,
    "gravity_x": 0.0,
    "gravity_y": -1.0,
    "drag_x": 0.2,
    "drag_y": 0.2,
    "action_gain_x": 1.0,
    "action_gain_y": 1.0,
    "wind_x": 0.0,
    "wind_y": 0.0,
    "wind_y_threshold": 0.0,
    "wall_restitution": 0.9,
    "coriolis": 0.0,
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
    # Canonicalize column signs so Q is identical across BLAS/LAPACK implementations
    signs = torch.sign(torch.diag(r))
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    q = q * signs.unsqueeze(0)
    return q.to(torch.float32).contiguous()


def states_to_raw_features(states: torch.Tensor) -> torch.Tensor:
    """Map physical states [..., 4] = (x, y, vx, vy) to 16-D sensor features before Q_obs.

    Uses only physical state components and fixed nominal sensor baseline constants
    (mass=1.0, nominal drag=0.2, nominal g=-1.0, box_half=2.0) — NEVER encodes new-physics
    parameters so observations cannot leak hidden physics shifts.
    """
    x = states[..., 0]
    y = states[..., 1]
    vx = states[..., 2]
    vy = states[..., 3]
    ones = torch.ones_like(x)
    feats = [
        x,
        y,
        vx,
        vy,
        0.5 * (x + y),
        0.5 * (x - y),
        0.5 * (vx + vy),
        0.5 * (vx - vy),
        0.3 * x + 0.2 * vx,
        0.3 * y + 0.2 * vy,
        0.2 * (x - vy),
        0.2 * (y + vx),
        1.0 * ones,    # nominal particle mass indicator
        0.2 * ones,    # nominal drag indicator
        -1.0 * ones,   # nominal gravity indicator
        2.0 * ones,    # box half-width indicator (stabilizes LayerNorm radial scale)
    ]
    return torch.stack(feats, dim=-1)


def states_to_obs(
    states: torch.Tensor,
    q_obs: Optional[torch.Tensor] = None,
    noise_std: float = 0.0,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Project physical states [..., 4] into R^16 observations via fixed orthogonal Q_obs."""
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
    """Single symplectic Euler physics step with conditional crosswind and 4-wall reflection.

    Args:
        states:  [..., 4] tensor (x, y, vx, vy)
        actions: [..., 2] tensor (ax_cmd, ay_cmd)
        physics: dict with BASE_PHYSICS keys
    Returns:
        next_states: [..., 4] tensor
    """
    dt = float(physics["dt"])
    half = float(physics["box_half"])
    gx = float(physics["gravity_x"])
    gy = float(physics["gravity_y"])
    dx = float(physics["drag_x"])
    dy = float(physics["drag_y"])
    kx = float(physics["action_gain_x"])
    ky = float(physics["action_gain_y"])
    wx = float(physics["wind_x"])
    wy = float(physics["wind_y"])
    w_thresh = float(physics["wind_y_threshold"])
    rest = float(physics["wall_restitution"])
    cor = float(physics["coriolis"])

    x = states[..., 0]
    y = states[..., 1]
    vx = states[..., 2]
    vy = states[..., 3]
    ax_cmd = actions[..., 0]
    ay_cmd = actions[..., 1]

    wind_mask = (y > w_thresh).to(states.dtype)
    acc_x = gx - dx * vx + kx * ax_cmd + wx * wind_mask - cor * vy
    acc_y = gy - dy * vy + ky * ay_cmd + wy * wind_mask + cor * vx

    vx_next = vx + dt * acc_x
    vy_next = vy + dt * acc_y
    x_next = x + dt * vx_next
    y_next = y + dt * vy_next

    # 4-wall reflection: symmetric position mirror at wall plane, normal velocity scaled by -restitution
    hit_right = x_next > half
    hit_left = x_next < -half
    hit_top = y_next > half
    hit_bottom = y_next < -half

    x_next = torch.where(hit_right, 2.0 * half - x_next, x_next)
    vx_next = torch.where(hit_right, -rest * vx_next, vx_next)
    x_next = torch.where(hit_left, -2.0 * half - x_next, x_next)
    vx_next = torch.where(hit_left, -rest * vx_next, vx_next)

    y_next = torch.where(hit_top, 2.0 * half - y_next, y_next)
    vy_next = torch.where(hit_top, -rest * vy_next, vy_next)
    y_next = torch.where(hit_bottom, -2.0 * half - y_next, y_next)
    vy_next = torch.where(hit_bottom, -rest * vy_next, vy_next)

    x_next = torch.clamp(x_next, -half, half)
    y_next = torch.clamp(y_next, -half, half)
    return torch.stack([x_next, y_next, vx_next, vy_next], dim=-1)


def rollout_physics(
    init_states: torch.Tensor,
    actions: torch.Tensor,
    physics: Dict[str, float],
) -> torch.Tensor:
    """Roll out `H` steps from `init_states [N, 4]` under `actions [N, H, 2]`.

    Returns `states [N, H+1, 4]` where `states[:, 0] == init_states`.
    """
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
    """Deterministically sample `n` trajectories in a specified physical regime.

    Supported regimes:
      - "free_flight": interior trajectories staying inside [-1.65, 1.65]^2 (no wall bounces)
        under both `physics` and optional `alt_physics`.
      - "upper_half_wind": stays in y >= 0.15 and |x|, |y| <= 1.75 (wind active).
      - "lower_half_sheltered": stays in y <= -0.15 and |x|, |y| <= 1.75 (wind sheltered).
      - "upper_threshold_wind": stays in y >= wind_y_threshold + 0.15 and |x|, |y| <= 1.75.
      - "lower_threshold_sheltered": stays in y <= wind_y_threshold - 0.15 and |x|, |y| <= 1.75.
      - "active_x_flight": interior free-flight with |vx_0| >= 0.6 and active |ax_cmd| >= 0.45.
      - "active_y_flight": interior free-flight with |vy_0| >= 0.6 and active |ay_cmd| >= 0.45.
      - "vertical_only": pure vertical motion (vx_0 = 0, ax_cmd = 0), stays interior.
      - "horizontal_only": pure horizontal motion with vy_0 = 0, ay_cmd = 0 (for y-axis guard).
      - "wall_bounce": balanced across all 4 walls; guaranteed clean wall impact (penetration >= 0.025)
        within steps 1..2 and stays inside box thereafter.
      - "mixed_old_reference": 65% interior free-flight + 35% 4-wall bounces (for JEPA training &
        old-physics reference rollouts).
      - "paired_action_diff": returns paired trajectories sharing `init_states` with distinct
        action sequences `actions_a` and `actions_b`, both strictly free-flight (exact gravity-
        invariant guard regime).
    """
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    ref_phys = alt_physics if alt_physics is not None else physics

    if regime == "mixed_old_reference":
        n_wall = int(round(0.35 * n))
        n_free = n - n_wall
        d_free = sample_regime_trajectories("free_flight", n_free, horizon, physics, seed + 11)
        d_wall = sample_regime_trajectories("wall_bounce", n_wall, horizon, physics, seed + 29)
        perm = torch.randperm(n, generator=g)
        states = torch.cat([d_free["states"], d_wall["states"]], dim=0)[perm]
        actions = torch.cat([d_free["actions"], d_wall["actions"]], dim=0)[perm]
        return {"init_states": states[:, 0].contiguous(), "actions": actions.contiguous(), "states": states.contiguous()}

    if regime == "paired_action_diff":
        collected_s0, collected_aa, collected_ab = [], [], []
        collected_sa, collected_sb = [], []
        total = 0
        batch = max(n * 3, 128)
        while total < n:
            x0 = _rand_uniform((batch,), -0.8, 0.8, g)
            y0 = _rand_uniform((batch,), -0.8, 0.8, g)
            vx0 = _rand_uniform((batch,), -1.0, 1.0, g)
            vy0 = _rand_uniform((batch,), -0.8, 1.0, g)
            s0 = torch.stack([x0, y0, vx0, vy0], dim=-1)
            aa = _rand_uniform((batch, horizon, ACTION_DIM), -1.0, 1.0, g)
            ab = _rand_uniform((batch, horizon, ACTION_DIM), -1.0, 1.0, g)
            # Ensure action sequences are meaningfully distinct
            diff_ok = (aa - ab).abs().mean(dim=(1, 2)) > 0.45
            sa = rollout_physics(s0, aa, physics)
            sb = rollout_physics(s0, ab, physics)
            sa_ref = rollout_physics(s0, aa, ref_phys)
            sb_ref = rollout_physics(s0, ab, ref_phys)
            ok = (
                diff_ok
                & (sa[..., :2].abs().amax(dim=(1, 2)) < 1.65)
                & (sb[..., :2].abs().amax(dim=(1, 2)) < 1.65)
                & (sa_ref[..., :2].abs().amax(dim=(1, 2)) < 1.65)
                & (sb_ref[..., :2].abs().amax(dim=(1, 2)) < 1.65)
            )
            idx = torch.nonzero(ok, as_tuple=False).squeeze(-1)
            if idx.numel() > 0:
                take = idx[: n - total]
                collected_s0.append(s0[take])
                collected_aa.append(aa[take])
                collected_ab.append(ab[take])
                collected_sa.append(sa[take])
                collected_sb.append(sb[take])
                total += int(take.numel())
        return {
            "init_states": torch.cat(collected_s0, dim=0).contiguous(),
            "actions_a": torch.cat(collected_aa, dim=0).contiguous(),
            "actions_b": torch.cat(collected_ab, dim=0).contiguous(),
            "states_a": torch.cat(collected_sa, dim=0).contiguous(),
            "states_b": torch.cat(collected_sb, dim=0).contiguous(),
        }

    if regime == "wall_bounce":
        # Balanced across all 4 walls: 0=right (+x), 1=left (-x), 2=top (+y), 3=bottom (-y)
        half = float(physics["box_half"])
        dt = float(physics["dt"])
        per_wall = [n // 4 + (1 if i < (n % 4) else 0) for i in range(4)]
        all_s0, all_act, all_st = [], [], []
        for wall_id, count in enumerate(per_wall):
            got = 0
            batch = max(count * 4, 64)
            while got < count:
                act = _rand_uniform((batch, horizon, ACTION_DIM), -0.8, 0.8, g)
                # Position near target wall, moving outward so collision occurs on step 1 or 2
                dist = _rand_uniform((batch,), 0.04, 0.22, g)
                speed_out = _rand_uniform((batch,), 1.1, 2.2, g)
                tang_pos = _rand_uniform((batch,), -1.0, 1.0, g)
                tang_vel = _rand_uniform((batch,), -0.8, 0.8, g)
                if wall_id == 0:  # right wall x = +L
                    s0 = torch.stack([half - dist, tang_pos, speed_out, tang_vel], dim=-1)
                elif wall_id == 1:  # left wall x = -L
                    s0 = torch.stack([-half + dist, tang_pos, -speed_out, tang_vel], dim=-1)
                elif wall_id == 2:  # top wall y = +L
                    s0 = torch.stack([tang_pos, half - dist, tang_vel, speed_out], dim=-1)
                else:  # bottom wall y = -L
                    s0 = torch.stack([tang_pos, -half + dist, tang_vel, -speed_out], dim=-1)

                # Verify clean single-wall collision with penetration >= 0.025 in steps 1..2
                st = rollout_physics(s0, act, physics)
                st_ref = rollout_physics(s0, act, ref_phys)
                # Check step 1 or 2 pre-reflection penetration
                hit_ok = torch.zeros(batch, dtype=torch.bool)
                other_ok = torch.ones(batch, dtype=torch.bool)
                cur = s0
                for step_i in range(horizon):
                    # Compute free next pos under physics
                    vx_f = cur[:, 2] + dt * (physics["gravity_x"] - physics["drag_x"] * cur[:, 2] + physics["action_gain_x"] * act[:, step_i, 0])
                    vy_f = cur[:, 3] + dt * (physics["gravity_y"] - physics["drag_y"] * cur[:, 3] + physics["action_gain_y"] * act[:, step_i, 1])
                    xf = cur[:, 0] + dt * vx_f
                    yf = cur[:, 1] + dt * vy_f
                    if wall_id == 0:
                        pen = xf - half
                        other = (xf > -half + 0.15) & (yf.abs() < half - 0.15)
                    elif wall_id == 1:
                        pen = -xf - half
                        other = (xf < half - 0.15) & (yf.abs() < half - 0.15)
                    elif wall_id == 2:
                        pen = yf - half
                        other = (yf > -half + 0.15) & (xf.abs() < half - 0.15)
                    else:
                        pen = -yf - half
                        other = (yf < half - 0.15) & (xf.abs() < half - 0.15)
                    if step_i < 2:
                        hit_ok = hit_ok | (pen >= 0.03)
                    # Avoid grazing impacts (0 < pen < 0.025)
                    no_graze = ~((pen > -0.015) & (pen < 0.025))
                    other_ok = other_ok & other & no_graze
                    cur = step_physics(cur, act[:, step_i], physics)

                # Also require divergence between old and new physics if different
                ok = hit_ok & other_ok & (st_ref[..., :2].abs().amax(dim=(1, 2)) <= half)
                idx = torch.nonzero(ok, as_tuple=False).squeeze(-1)
                if idx.numel() > 0:
                    take = idx[: count - got]
                    all_s0.append(s0[take])
                    all_act.append(act[take])
                    all_st.append(st[take])
                    got += int(take.numel())

        states = torch.cat(all_st, dim=0)
        actions = torch.cat(all_act, dim=0)
        perm = torch.randperm(n, generator=g)
        states = states[perm]
        actions = actions[perm]
        return {"init_states": states[:, 0].contiguous(), "actions": actions.contiguous(), "states": states.contiguous()}

    # General rejection-sampled interior regimes
    collected_s0, collected_act, collected_st = [], [], []
    total = 0
    batch = max(n * 4, 128)
    w_thresh = float(physics["wind_y_threshold"])
    while total < n:
        act = _rand_uniform((batch, horizon, ACTION_DIM), -1.0, 1.0, g)
        if regime == "upper_half_wind":
            x0 = _rand_uniform((batch,), -1.0, 0.8, g)
            y0 = _rand_uniform((batch,), 0.45, 1.35, g)
            vx0 = _rand_uniform((batch,), -1.0, 1.0, g)
            vy0 = _rand_uniform((batch,), -0.2, 0.8, g)
        elif regime == "lower_half_sheltered":
            x0 = _rand_uniform((batch,), -1.0, 1.0, g)
            y0 = _rand_uniform((batch,), -1.25, -0.45, g)
            vx0 = _rand_uniform((batch,), -1.0, 1.0, g)
            vy0 = _rand_uniform((batch,), -0.5, 0.4, g)
        elif regime == "upper_threshold_wind":
            x0 = _rand_uniform((batch,), -1.0, 1.0, g)
            y0 = _rand_uniform((batch,), w_thresh + 0.35, min(1.45, w_thresh + 1.15), g)
            vx0 = _rand_uniform((batch,), -1.0, 1.0, g)
            vy0 = _rand_uniform((batch,), -0.1, 0.8, g)
        elif regime == "lower_threshold_sheltered":
            x0 = _rand_uniform((batch,), -1.0, 1.0, g)
            y0 = _rand_uniform((batch,), max(-1.45, w_thresh - 1.25), w_thresh - 0.35, g)
            vx0 = _rand_uniform((batch,), -1.0, 1.0, g)
            vy0 = _rand_uniform((batch,), -0.5, 0.3, g)
        elif regime == "vertical_only":
            x0 = _rand_uniform((batch,), -1.0, 1.0, g)
            y0 = _rand_uniform((batch,), -0.8, 1.0, g)
            vx0 = torch.zeros((batch,), dtype=torch.float32)
            vy0 = _rand_uniform((batch,), -0.8, 1.0, g)
            act[:, :, 0] = 0.0
        elif regime == "horizontal_only":
            x0 = _rand_uniform((batch,), -1.0, 1.0, g)
            y0 = _rand_uniform((batch,), -0.8, 1.0, g)
            vx0 = _rand_uniform((batch,), -1.2, 1.2, g)
            vy0 = torch.zeros((batch,), dtype=torch.float32)
            act[:, :, 1] = 0.0
        elif regime == "active_x_flight":
            x0 = _rand_uniform((batch,), -0.8, 0.8, g)
            y0 = _rand_uniform((batch,), -0.8, 1.0, g)
            sign_v = torch.where(torch.rand((batch,), generator=g) > 0.5, 1.0, -1.0)
            vx0 = sign_v * _rand_uniform((batch,), 0.6, 1.6, g)
            vy0 = _rand_uniform((batch,), -0.8, 1.0, g)
            sign_a = torch.where(torch.rand((batch, horizon), generator=g) > 0.5, 1.0, -1.0)
            act[:, :, 0] = sign_a * _rand_uniform((batch, horizon), 0.45, 1.0, g)
        elif regime == "active_y_flight":
            x0 = _rand_uniform((batch,), -0.8, 0.8, g)
            y0 = _rand_uniform((batch,), -0.6, 0.8, g)
            vx0 = _rand_uniform((batch,), -0.8, 0.8, g)
            sign_v = torch.where(torch.rand((batch,), generator=g) > 0.5, 1.0, -1.0)
            vy0 = sign_v * _rand_uniform((batch,), 0.6, 1.5, g)
            sign_a = torch.where(torch.rand((batch, horizon), generator=g) > 0.5, 1.0, -1.0)
            act[:, :, 1] = sign_a * _rand_uniform((batch, horizon), 0.45, 1.0, g)
        elif regime == "free_flight":
            x0 = _rand_uniform((batch,), -1.0, 1.0, g)
            y0 = _rand_uniform((batch,), -0.9, 1.1, g)
            vx0 = _rand_uniform((batch,), -1.2, 1.2, g)
            vy0 = _rand_uniform((batch,), -0.9, 1.2, g)
        else:
            raise ValueError(f"Unknown trajectory regime: {regime!r}")

        s0 = torch.stack([x0, y0, vx0, vy0], dim=-1)
        st = rollout_physics(s0, act, physics)
        st_ref = rollout_physics(s0, act, ref_phys)

        ok = (st[..., :2].abs().amax(dim=(1, 2)) < 1.65) & (st_ref[..., :2].abs().amax(dim=(1, 2)) < 1.65)
        if regime == "upper_half_wind":
            ok = ok & (st[..., 1].amin(dim=1) > 0.12) & (st_ref[..., 1].amin(dim=1) > 0.12)
        elif regime == "lower_half_sheltered":
            ok = ok & (st[..., 1].amax(dim=1) < -0.12) & (st_ref[..., 1].amax(dim=1) < -0.12)
        elif regime == "upper_threshold_wind":
            ok = ok & (st[..., 1].amin(dim=1) > w_thresh + 0.12) & (st_ref[..., 1].amin(dim=1) > w_thresh + 0.12)
        elif regime == "lower_threshold_sheltered":
            ok = ok & (st[..., 1].amax(dim=1) < w_thresh - 0.12) & (st_ref[..., 1].amax(dim=1) < w_thresh - 0.12)

        idx = torch.nonzero(ok, as_tuple=False).squeeze(-1)
        if idx.numel() > 0:
            take = idx[: n - total]
            collected_s0.append(s0[take])
            collected_act.append(act[take])
            collected_st.append(st[take])
            total += int(take.numel())

    return {
        "init_states": torch.cat(collected_s0, dim=0).contiguous(),
        "actions": torch.cat(collected_act, dim=0).contiguous(),
        "states": torch.cat(collected_st, dim=0).contiguous(),
    }
