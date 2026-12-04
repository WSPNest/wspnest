"""Original deterministic near-hover simulation and frozen policy runtime."""

from math import hypot, sqrt

DT = 0.08
SCALE_UNIT = 1e-6
CHANNELS = 8
STEPS = 125
HOVER_STEPS = 32
SETTLE_STEPS = 6
DRAG = (0.16, 0.16, 0.12)
LIMITS = (2.4, 2.4, 1.6)
PAD = 0.17
IMPACT = 0.44
CONTACT_XY_SPEED = 0.24
MAX_DESCENT = 0.73
REST_SPEED = 0.06
HOVER_RMS = 0.023
HOVER_MAX_DELTA = 0.053
GROUP_REQUIREMENTS = {"nominal": (9, 10), "gust": (4, 5), "hover": (9, 10)}


def clip(value, limit):
    return min(limit, max(-limit, value))


def reference(time, height, landing):
    if not landing:
        return height, 0.0
    active = time - 0.72
    if active <= 0:
        return height, 0.0
    target = height - 0.32 * active
    return (target, -0.32) if target > -0.19 else (-0.19, 0.0)


def observables(state, target, target_rate):
    x, y, z, vx, vy, vz = state
    return (x, y, z - target, vx, vy, vz - target_rate, x * abs(x), y * abs(y))


def base_action(obs):
    x, y, dz, vx, vy, dvz, _, _ = obs
    return (-0.60 * x - 0.38 * vx, -0.60 * y - 0.38 * vy, -0.90 * dz - 0.52 * dvz)


def design(checkpoint, state, target, target_rate):
    """Return frozen base action and a matrix affine in the integer scale tensor."""
    obs = observables(state, target, target_rate)
    values = []
    for row in checkpoint["rows"]:
        response = sum(value * obs[index] for index, value in row)
        values.append((response if response >= 0 else 0.75 * response) * SCALE_UNIT)
    return base_action(obs), tuple(tuple(
        coefficient * value for coefficient, value in zip(output, values)
    ) for output in checkpoint["mix"])


def policy(checkpoint, scales):
    mix = tuple(tuple((index, value * scales[index] * SCALE_UNIT)
                      for index, value in enumerate(axis) if value) for axis in checkpoint["mix"])
    quantized_rows = checkpoint["rows"]

    def run(state, target, target_rate):
        obs = observables(state, target, target_rate)
        base = base_action(obs)
        values = []
        for row in quantized_rows:
            response = sum(value * obs[index] for index, value in row)
            values.append(response if response >= 0 else 0.75 * response)
        return tuple(clip(baseline + sum(values[i] * coefficient for i, coefficient in terms), limit)
                     for baseline, terms, limit in zip(base, mix, LIMITS))
    return run


def wind_at(condition, tick):
    wind = condition["wind"]
    if condition["gust_tick"] <= tick < condition["gust_tick"] + condition["gust_len"]:
        return tuple(a + b for a, b in zip(wind, condition["gust"]))
    return wind


def step(state, accel, command, condition, tick):
    alpha = condition["alpha"]
    gain = condition["gain"]
    wind = wind_at(condition, tick)
    accel = tuple((1 - alpha) * a + alpha * g * u for a, g, u in zip(accel, gain, command))
    velocity = tuple(v + DT * (a + w - d * v) for v, a, w, d in zip(state[3:], accel, wind, DRAG))
    position = tuple(p + DT * v for p, v in zip(state[:3], velocity))
    return (*position, *velocity), accel


def trace(run_policy, condition, ticks):
    state = tuple(condition["state"])
    accel = (0.0, 0.0, 0.0)
    trajectory = [state]
    for tick in range(ticks):
        target, target_rate = reference(tick * DT, condition["height"], False)
        state, accel = step(state, accel, run_policy(state, target, target_rate), condition, tick)
        trajectory.append(state)
    return trajectory


def hover_result(run_policy, condition, clean_trace):
    flown = trace(run_policy, condition, HOVER_STEPS)
    squared = [sum((p - q) ** 2 for p, q in zip(current[:3], target[:3]))
               for current, target in zip(flown[1:], clean_trace[1:])]
    rms = sqrt(sum(squared) / len(squared))
    peak = sqrt(max(squared))
    return {"pass": rms <= HOVER_RMS and peak <= HOVER_MAX_DELTA,
            "rms_delta_m": rms, "peak_delta_m": peak}


def landing_result(run_policy, condition):
    state = tuple(condition["state"])
    accel = (0.0, 0.0, 0.0)
    max_descent = max(0.0, -state[5])
    for tick in range(STEPS):
        old_state = state
        target, target_rate = reference(tick * DT, condition["height"], True)
        state, accel = step(state, accel, run_policy(state, target, target_rate), condition, tick)
        max_descent = max(max_descent, -state[5])
        if state[2] > 0:
            continue
        fraction = old_state[2] / (old_state[2] - state[2])
        x, y = (old_state[i] + fraction * (state[i] - old_state[i]) for i in (0, 1))
        vx, vy, vz = (old_state[i] + fraction * (state[i] - old_state[i]) for i in (3, 4, 5))
        touchdown_m = hypot(x, y)
        horizontal_speed = hypot(vx, vy)
        impact = max(0.0, -vz)
        # Simplified inelastic contact followed by six damped sliding steps.
        for _ in range(SETTLE_STEPS):
            vx *= 0.65
            vy *= 0.65
            x += DT * vx
            y += DT * vy
        settled_m = hypot(x, y)
        rest_speed = hypot(vx, vy)
        passed = (touchdown_m <= PAD and settled_m <= PAD and impact <= IMPACT
                  and horizontal_speed <= CONTACT_XY_SPEED and max_descent <= MAX_DESCENT
                  and rest_speed <= REST_SPEED)
        return {"pass": passed, "contact": True, "touchdown_m": touchdown_m,
                "final_m": settled_m, "impact_mps": impact, "contact_xy_mps": horizontal_speed,
                "max_descent_mps": max_descent, "contact_s": (tick + fraction) * DT}
    return {"pass": False, "contact": False, "touchdown_m": None,
            "final_m": hypot(*state[:2]), "impact_mps": None, "contact_xy_mps": None,
            "max_descent_mps": max_descent, "contact_s": None}


def required_pass(hits, count, group):
    numerator, denominator = GROUP_REQUIREMENTS[group]
    return count > 0 and denominator * hits >= numerator * count
