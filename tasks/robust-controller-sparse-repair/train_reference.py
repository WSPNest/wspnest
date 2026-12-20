"""Reproduce all three frozen reference-training stages without evaluation data.

Run in the pinned CPU environment with --output-dir pointing at a new directory.
All three output archives are compared against their frozen SHA-256 hashes.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import torch
import runtime


def analytic(out, steps=12000):
    torch.set_num_threads(1)
    torch.manual_seed(0)
    network = torch.nn.Sequential(
        torch.nn.Linear(3, 32), torch.nn.Tanh(),
        torch.nn.Linear(32, 64), torch.nn.Tanh(), torch.nn.Linear(64, 1),
    )
    optimizer = torch.optim.Adam(network.parameters(), lr=.002)
    generator = torch.Generator().manual_seed(1863)
    for iteration in range(steps):
        inputs = (torch.rand((512, 3), generator=generator) * 2 - 1)
        inputs *= torch.tensor([2.5, 2., np.pi])
        if iteration % 2:
            inputs[:, :2] *= .2
        desired = torch.sin(inputs[:, 0] + inputs[:, 2]) - 2 * inputs[:, 0] - 4 * inputs[:, 1]
        action = 3 * torch.tanh(network(inputs)[:, 0])
        loss = ((action - desired.clamp(-3., 3.)) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if iteration % 2000 == 0:
            print(json.dumps({"step": iteration, "loss": float(loss.detach())}), flush=True)
    arrays = {key: value.detach().numpy() for key, value in zip(runtime.KEYS, network.parameters())}
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **arrays, training_steps=steps, seed=0)


def rollout(output, *, iterations=1000, base):
    torch.set_num_threads(1)
    torch.manual_seed(0)
    generator = torch.Generator().manual_seed(91863)
    network = torch.nn.Sequential(torch.nn.Linear(3, 32), torch.nn.Tanh(),
        torch.nn.Linear(32, 64), torch.nn.Tanh(), torch.nn.Linear(64, 1))
    checkpoint = runtime.load(base)
    with torch.no_grad():
        for key, parameter in zip(runtime.KEYS, network.parameters()):
            parameter.copy_(torch.tensor(checkpoint[key]))
    optimizer = torch.optim.Adam(network.parameters(), lr=.0003)
    records = []
    for iteration in range(iterations):
        count = 32
        mass = .6+.8*torch.rand(count, generator=generator)
        mu = .6+1.4*torch.rand(count, generator=generator)
        delay = torch.randint(0, 5, (count,), generator=generator)
        target = (torch.rand(count, generator=generator)*2-1)*np.pi
        states = (torch.rand((count, 2), generator=generator)*2-1)*torch.tensor([2.5, 2.])
        history = [torch.zeros(count) for _ in range(6)]
        cost = torch.zeros(())
        def dynamics(state, applied):
            error, velocity = state.T
            return torch.stack((velocity, (-error-torch.sin(error+target)+mu*(1-error**2)*velocity+applied)/mass), dim=1)
        for tick in range(300):
            command = 3*torch.tanh(network(torch.column_stack((states, target))))[:, 0]
            history.append(command)
            applied = torch.stack(history[-6:], dim=1).gather(1, (4-delay)[:, None])[:, 0]
            history.pop(0)
            k1 = dynamics(states, applied)
            k2 = dynamics(states+.005*k1, applied)
            k3 = dynamics(states+.005*k2, applied)
            k4 = dynamics(states+.01*k3, applied)
            states = states+.01*(k1+2*k2+2*k3+k4)/6
            # Optimize measured settling cost directly, with modest effort cost.
            cost = cost+(states[:, 0].square()+.12*states[:, 1].square()+.015*command.square()).mean()/300
        cost = cost+2*states.square().mean()
        # Independently sampled equilibrium constraints preserve setpoint accuracy.
        targets = (torch.rand(256, generator=generator)*2-1)*np.pi
        rest = torch.stack((torch.zeros_like(targets), torch.zeros_like(targets), targets), dim=1)
        equilibrium = (3*torch.tanh(network(rest))[:, 0]-torch.sin(targets)).square().mean()
        loss = cost+100*equilibrium
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), 5.)
        optimizer.step()
        if (iteration+1) % 50 == 0:
            record = dict(iteration=iteration+1, cost=float(cost.detach()), equilibrium=float(equilibrium.detach()))
            records.append(record)
            print(json.dumps(record), flush=True)
            output.parent.mkdir(parents=True, exist_ok=True)
            np.savez(output, **{key: value.detach().numpy() for key, value in zip(runtime.KEYS, network.parameters())})
            output.with_suffix('.json').write_text(json.dumps(dict(iterations=iteration+1, seed=91863,
                horizon_steps=300, batch=32, training=records), indent=2)+'\n')


def varied(base, output, steps=16000):
    torch.set_num_threads(1)
    torch.manual_seed(0)
    generator = torch.Generator().manual_seed(91864)
    archive = np.load(base, allow_pickle=False)
    weights = torch.nn.ParameterDict({key:torch.nn.Parameter(torch.tensor(archive[key]))
                                     for key in ('w1', 'w2', 'w3')})
    def forward(states):
        first = torch.tanh(states @ weights['w1'].T)
        second = torch.tanh(first @ weights['w2'].T)
        return 3*torch.tanh(second @ weights['w3'].T)[:, 0]
    optimizer = torch.optim.Adam(weights.parameters(), lr=.003)
    scale = torch.tensor([2.5, 2., np.pi])
    history = []
    for iteration in range(steps):
        if iteration == 12000:
            for group in optimizer.param_groups:
                group['lr'] = .0005
        inputs = (torch.rand((512, 3), generator=generator)*2-1)*scale
        inputs[:256, :2] *= .2
        inputs[:128, :2] = 0
        error, velocity, target = inputs.T
        stiffness = 4.5+1.3*torch.cos(1.7*target)+.9*torch.cos(4.1*target)+.6*torch.cos(7.3*target)
        damping = 5.+torch.cos(2.3*target)-.7*torch.cos(5.3*target)+.4*torch.cos(8.7*target)
        desired = torch.clamp(torch.sin(error+target)-stiffness*error-damping*velocity, -3., 3.)
        squared = (forward(inputs)-desired).square()
        loss = squared.mean()+3*squared[:128].mean()/4
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(weights.parameters(), 5.)
        optimizer.step()
        with torch.no_grad():
            for parameter in weights.parameters():
                parameter.clamp_(-3., 3.)
        if (iteration+1)%1000 == 0:
            with torch.no_grad():
                local = (3*weights['w3'] @ weights['w2'] @ weights['w1'])[0].tolist()
            row = dict(step=iteration+1, weighted_loss=float(loss.detach()), origin_command_jacobian=local)
            history.append(row)
            print(json.dumps(row), flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    arrays = {key:parameter.detach().numpy().copy() for key,parameter in weights.items()}
    arrays.update(b1=np.zeros(32, dtype=np.float32), b2=np.zeros(64, dtype=np.float32), b3=np.zeros(1, dtype=np.float32))
    np.savez(output, **arrays)
    receipt = dict(steps=steps, training_seed=91864, training_examples=steps*512,
        checkpoint=str(output), checkpoint_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
        initialization=str(base), initialization_sha256=hashlib.sha256(base.read_bytes()).hexdigest(),
        trainer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        fixed_biases=0., weight_bounds=[-3., 3.], selection='fixed final training step; no development or test data',
        history=history, versions=dict(torch=torch.__version__, numpy=np.__version__))
    output.with_suffix('.json').write_text(json.dumps(receipt, indent=2)+'\n')


def train(output):
    output = Path(output).resolve()
    frozen = Path(__file__).resolve().parent / 'data'
    if output == frozen:
        raise ValueError('Use a new output directory; the frozen reference is immutable')
    output.mkdir(parents=True, exist_ok=True)
    names = ('tracking-seed-0.npz', 'rollout-target-seed0.npz', 'variable-response-seed0.npz')
    if any((output / name).exists() for name in names):
        raise ValueError('Refusing to overwrite an existing reproduction checkpoint')
    analytic(output / names[0], steps=12000)
    rollout(output / names[1], iterations=1000, base=output / names[0])
    varied(output / names[1], output / names[2], steps=16000)
    expected = {
        "tracking-seed-0.npz": "bc5d1dcd440bd85aa521c802797ab030eab1c4b91450f229899927b685a2de5d",
        "rollout-target-seed0.npz": "5cb7798771a76d0dbe31d2b4487c651dab89cf896454b03d2302e53bb77cd91f",
        "variable-response-seed0.npz": "226a3f4e4b1f3e82254f407b9112cf6abd2f4d036f14eb6a1d789ed7cb1d921c",
    }
    stages = []
    for name in names:
        digest = hashlib.sha256((output / name).read_bytes()).hexdigest()
        stages.append(dict(checkpoint=name, actual_sha256=digest, frozen_sha256=expected[name]))
    result = dict(passed=all(row['actual_sha256'] == row['frozen_sha256'] for row in stages),
                  stages=stages, training_seeds=[1863, 91863, 91864],
                  selection='Fixed final step at every stage; no evaluation inputs loaded')
    (output/'reproduction.json').write_text(json.dumps(result, indent=2)+'\n')
    if not result['passed']:
        raise RuntimeError('Training reproduction differs; inspect reproduction.json')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(train(args.output_dir), indent=2))
