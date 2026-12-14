"""CIFAR-10 loading that works with either torchvision's pickle files or the
official binary batches (``cifar-10-batches-bin``).

The train/validation split is identical to ``experiments/train_cifar10.py``:
``torch.randperm(50000, generator=manual_seed(seed))``; the first 5,000
indices are validation and the remaining 45,000 are training.
"""
from pathlib import Path

import numpy as np

CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)
MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
STD = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32)


def _load_bin(path):
    raw = np.fromfile(path, dtype=np.uint8).reshape(-1, 3073)
    images = raw[:, 1:].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    return np.ascontiguousarray(images), raw[:, 0].astype(np.int64)


def load_cifar10_arrays(data_dir="data"):
    """Return (x_train, y_train, x_test, y_test) as uint8 HWC images and int64 labels."""
    data_dir = Path(data_dir)
    bin_dir = data_dir / "cifar-10-batches-bin"
    if bin_dir.exists():
        parts = [_load_bin(bin_dir / f"data_batch_{i}.bin") for i in range(1, 6)]
        x_train = np.concatenate([p[0] for p in parts])
        y_train = np.concatenate([p[1] for p in parts])
        x_test, y_test = _load_bin(bin_dir / "test_batch.bin")
        return x_train, y_train, x_test, y_test

    from torchvision.datasets import CIFAR10  # official pickle layout
    train = CIFAR10(str(data_dir), train=True, download=False)
    test = CIFAR10(str(data_dir), train=False, download=False)
    return (train.data, np.asarray(train.targets, dtype=np.int64),
            test.data, np.asarray(test.targets, dtype=np.int64))


def split_indices(seed=42, n=50000, n_val=5000):
    import torch
    order = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).tolist()
    return order[n_val:], order[:n_val]  # train, validation


def normalize(images_uint8):
    """uint8 NHWC -> float32 NCHW, normalized with the project's mean/std."""
    x = images_uint8.astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))
