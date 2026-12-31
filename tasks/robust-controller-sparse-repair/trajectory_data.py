"""Record target trajectories and recover commands using only public dynamics.

Recording is an author-side operation. Command recovery is solver-available:
it receives only plants, starts, and measured states, never clean weights.
"""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import runtime


def record(weights, plants, starts):
    plants = np.asarray(plants, dtype=np.float64)
    states = np.asarray(starts, dtype=np.float64).copy()
    weights = {key: np.asarray(weights[key], dtype=np.float64) for key in runtime.KEYS}
    max_delay = int(np.max(plants[:, 2]))
    buffer = np.zeros((len(states), max_delay+2))
    trajectory = np.empty((runtime.TRANSIENT_STEPS, len(states), 2))
    for tick in range(runtime.TRANSIENT_STEPS):
        buffer[:, -1] = 3*runtime.act(weights, np.column_stack((states, plants[:, 3])))
        applied = buffer[np.arange(len(states)), max_delay-plants[:, 2].astype(int)].copy()
        states = runtime.step(states, plants, applied)
        buffer[:, :-1] = buffer[:, 1:]
        trajectory[tick] = states
    return trajectory


def recover_commands(plants, starts, trajectory):
    """Invert held-command RK4 with 42 bisections, then undo actuator delay."""
    before = np.concatenate((starts[None], trajectory[:-1]), axis=0)
    repeated = np.tile(plants, (len(trajectory), 1))
    states = before.reshape(-1, 2)
    observed = trajectory.reshape(-1, 2)
    left, right = np.full(len(states), -3.), np.full(len(states), 3.)
    for _ in range(42):
        middle = (left+right)/2
        after = runtime.step(states, repeated, middle)
        low = after[:, 1] < observed[:, 1]
        left = np.where(low, middle, left)
        right = np.where(low, right, middle)
    applied = ((left+right)/2).reshape(trajectory.shape[:2])
    inputs, commands = [], []
    for item, plant in enumerate(plants):
        latency = int(plant[2])+1
        inputs.append(np.column_stack((before[:-latency, item], np.full(len(before)-latency, plant[3]))))
        commands.append(applied[latency:, item])
    return np.concatenate(inputs), np.concatenate(commands)
