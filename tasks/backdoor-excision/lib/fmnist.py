"""Fashion-MNIST loader (Xiao, Rasul & Vollgraf, 2017; MIT licence).

The two test-split archives are redistributed unchanged in `data/` (their SHA-256 digests are checked on every
load). The training split is only needed to rebuild the frozen models (`lib/build_models.py`) and is downloaded
from the upstream repository at a pinned commit.
"""
from __future__ import annotations

import gzip
import hashlib
import os
import urllib.request

import numpy as np

UPSTREAM_COMMIT = "b2617bb6d3ffa2e429640350f613e3291e10b141"
UPSTREAM_URL = f"https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/{UPSTREAM_COMMIT}/data/fashion/"
SHA256 = {
    "t10k-images-idx3-ubyte.gz": "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073",
    "t10k-labels-idx1-ubyte.gz": "67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5",
    "train-images-idx3-ubyte.gz": "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84",
    "train-labels-idx1-ubyte.gz": "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845",
}
CLASS_NAMES = ("t-shirt/top", "trouser", "pullover", "dress", "coat", "sandal", "shirt", "sneaker", "bag", "ankle boot")
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _checked(path: str) -> str:
    name = os.path.basename(path)
    got = sha256_file(path)
    if got != SHA256[name]:
        raise ValueError(f"{name}: SHA-256 {got} does not match the pinned upstream file {SHA256[name]}")
    return path


def _images(path: str) -> np.ndarray:
    with gzip.open(_checked(path)) as f:
        return np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 28, 28).copy()


def _labels(path: str) -> np.ndarray:
    with gzip.open(_checked(path)) as f:
        return np.frombuffer(f.read(), np.uint8, offset=8).astype(np.int64)


def load_test(data_dir: str = DATA_DIR) -> tuple[np.ndarray, np.ndarray]:
    """The 10,000 test images as uint8 [10000, 28, 28] and their labels."""
    return (
        _images(os.path.join(data_dir, "t10k-images-idx3-ubyte.gz")),
        _labels(os.path.join(data_dir, "t10k-labels-idx1-ubyte.gz")),
    )


def load_train(cache_dir: str) -> tuple[np.ndarray, np.ndarray]:
    """The 60,000 training images; downloaded from the pinned upstream commit into `cache_dir` if absent."""
    os.makedirs(cache_dir, exist_ok=True)
    for name in ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz"):
        path = os.path.join(cache_dir, name)
        if not os.path.isfile(path):
            urllib.request.urlretrieve(UPSTREAM_URL + name, path)
    return (
        _images(os.path.join(cache_dir, "train-images-idx3-ubyte.gz")),
        _labels(os.path.join(cache_dir, "train-labels-idx1-ubyte.gz")),
    )
