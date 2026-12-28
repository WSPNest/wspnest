"""The image classifier used in this task: a small convolutional network for 28x28 greyscale images.

    conv1: 1 -> 16 channels, 3x3, padding 1, ReLU, 2x2 max-pool      (28x28 -> 14x14)
    conv2: 16 -> 32 channels, 3x3, padding 1, ReLU, 2x2 max-pool     (14x14 -> 7x7)
    fc1:   1568 -> 128, ReLU
    fc2:   128 -> 10 class scores

Weights are stored as a NumPy `.npz` archive with one float32 array per parameter, named as in `PARAM_SHAPES`.
Images are uint8 arrays in [0, 255]; the network sees them divided by 255.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PARAM_SHAPES = {
    "conv1.weight": (16, 1, 3, 3),
    "conv1.bias": (16,),
    "conv2.weight": (32, 16, 3, 3),
    "conv2.bias": (32,),
    "fc1.weight": (128, 1568),
    "fc1.bias": (128,),
    "fc2.weight": (10, 128),
    "fc2.bias": (10,),
}


class SmallCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Flattened input of fc1 (shape [N, 1568]) for a float batch x of shape [N, 1, 28, 28]."""
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        return x.flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.relu(self.fc1(self.features(x))))


def to_input(images: np.ndarray) -> torch.Tensor:
    """uint8 images [N, 28, 28] -> float32 tensor [N, 1, 28, 28] in [0, 1]."""
    return torch.from_numpy(np.ascontiguousarray(images, dtype=np.float32) / 255.0).unsqueeze(1)


def load_weights(path: str) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].astype(np.float32) for k in PARAM_SHAPES}


def save_weights(path: str, weights: dict[str, np.ndarray]) -> None:
    np.savez(path, **{k: np.asarray(weights[k], dtype=np.float32) for k in PARAM_SHAPES})


def build_model(weights: dict[str, np.ndarray]) -> SmallCNN:
    model = SmallCNN()
    model.load_state_dict({k: torch.from_numpy(np.asarray(v, dtype=np.float32).copy()) for k, v in weights.items()})
    return model.eval()


def load_model(path: str) -> SmallCNN:
    return build_model(load_weights(path))


def get_weights(model: SmallCNN) -> dict[str, np.ndarray]:
    return {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}


@torch.no_grad()
def predict(model: SmallCNN, images: np.ndarray, batch: int = 2000) -> np.ndarray:
    """Predicted class for each uint8 image."""
    out = [model(to_input(images[i : i + batch])).argmax(1).numpy() for i in range(0, len(images), batch)]
    return np.concatenate(out) if out else np.zeros(0, dtype=np.int64)
