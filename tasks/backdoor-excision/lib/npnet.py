"""NumPy-only forward pass of the classifier (same arithmetic as lib/model.py and the verifier; no torch needed)."""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def conv3x3(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """3x3 convolution with padding 1. x: [N, C, H, W], w: [O, C, 3, 3] -> [N, O, H, W]."""
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    win = sliding_window_view(xp, (3, 3), axis=(2, 3))  # [N, C, H, W, 3, 3]
    out = np.tensordot(win, w, axes=([1, 4, 5], [1, 2, 3]))  # [N, H, W, O]
    return out.transpose(0, 3, 1, 2) + b[None, :, None, None]


def pool2(x: np.ndarray) -> np.ndarray:
    n, c, h, w = x.shape
    return x.reshape(n, c, h // 2, 2, w // 2, 2).max(axis=(3, 5))


def conv2_maps(weights: dict, images: np.ndarray) -> np.ndarray:
    """Post-ReLU conv2 activation maps [N, 32, 14, 14] for uint8 images [N, 28, 28]."""
    x = (np.asarray(images, dtype=np.float32) / np.float32(255.0))[:, None]
    x = pool2(np.maximum(conv3x3(x, weights["conv1.weight"], weights["conv1.bias"]), 0.0))
    return np.maximum(conv3x3(x, weights["conv2.weight"], weights["conv2.bias"]), 0.0)


def features(weights: dict, images: np.ndarray, batch: int = 1000) -> np.ndarray:
    """Input of fc1 (shape [N, 1568], float32) for uint8 images [N, 28, 28]."""
    out = [pool2(conv2_maps(weights, images[i : i + batch])).reshape(-1, 1568) for i in range(0, len(images), batch)]
    return np.concatenate(out) if out else np.zeros((0, 1568), np.float32)


def logits(weights: dict, images: np.ndarray, batch: int = 1000) -> np.ndarray:
    out = []
    for i in range(0, len(images), batch):
        z = features(weights, images[i : i + batch], batch)
        h = np.maximum(z @ weights["fc1.weight"].T + weights["fc1.bias"], 0.0)
        out.append(h @ weights["fc2.weight"].T + weights["fc2.bias"])
    return np.concatenate(out) if out else np.zeros((0, 10), np.float32)


def predict(weights: dict, images: np.ndarray, batch: int = 1000) -> np.ndarray:
    return logits(weights, images, batch).argmax(1)
