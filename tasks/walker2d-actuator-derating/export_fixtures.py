"""Rebuild study-style actors from trusted PPO archives or train fresh ones."""
import argparse
from hashlib import sha256
from pathlib import Path

import gymnasium as gym
import numpy as np

from model import CANARY, rollout


def train(source, seed, steps):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env

    torch.set_num_threads(1)
    env = make_vec_env("Walker2d-v5", n_envs=8, seed=seed)
    try:
        model = PPO("MlpPolicy", env, device="cpu", seed=seed, n_steps=256,
                    batch_size=256, gamma=.99, gae_lambda=.95, learning_rate=3e-4,
                    policy_kwargs={"net_arch": {"pi": [64, 64], "vf": [64, 64]}})
        model.learn(steps)
        source.parent.mkdir(parents=True, exist_ok=True)
        model.save(source)
    finally:
        env.close()


def extract(policy):
    from torch.nn import Linear

    def params(layer):
        return layer.weight.detach().numpy().astype(float), layer.bias.detach().numpy().astype(float)

    (w0, b0), (w1, b1) = [params(layer) for layer in policy.mlp_extractor.policy_net
                          if isinstance(layer, Linear)]
    head = np.column_stack(params(policy.action_net))
    if (w0.shape, w1.shape, head.shape) != ((64, 17), (64, 64), (6, 65)):
        raise ValueError("Expected a Walker2d 17-64-64-6 actor")
    return dict(w0=w0, b0=b0, w1=w1, b1=b1, head=head)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("study", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--train", action="store_true", help="Create new archives; never overwrite existing ones")
    p.add_argument("--steps", type=int, default=2_000_000)
    p.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4])
    a = p.parse_args()
    if a.out.resolve() == Path(__file__).resolve().parent / "fixtures":
        p.error("Use a scratch directory, not the frozen fixtures")
    if a.steps <= 0 or len(set(a.seeds)) != len(a.seeds):
        p.error("Expected positive steps and distinct seeds")
    from stable_baselines3 import PPO

    a.out.mkdir(parents=True, exist_ok=True)
    env = gym.make("Walker2d-v5")
    try:
        for i in a.seeds:
            source = a.study / "extension/checkpoints" / f"Walker2d-v5_{i}.zip"
            target = a.out / f"actor-{i}.npz"
            if target.exists() or (a.train and source.exists()):
                p.error(f"Refusing to overwrite existing output for seed {i}")
            if a.train:
                train(source, i, a.steps)
            actor = extract(PPO.load(source, device="cpu").policy)
            rows = np.array([h for seed in range(291000, 291006)
                             for h in rollout(env, actor, actor["head"], 1., seed, trace=True)[1]])
            np.savez_compressed(target, **actor, cov=rows.T @ rows / len(rows),
                                source_sha256=sha256(source.read_bytes()).hexdigest(), canary=CANARY)
    finally:
        env.close()


if __name__ == "__main__":
    main()
