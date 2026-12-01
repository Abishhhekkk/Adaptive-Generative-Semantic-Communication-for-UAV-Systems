"""Uniform symmetric quantization for transmitted latent vectors."""
import numpy as np


def quantize_latent(x, bits=8, bound=1.0):
    """Return integer codes and dequantized values for x clipped to [-bound, bound]."""
    if not 2 <= bits <= 16:
        raise ValueError("bits must be between 2 and 16")
    if bound <= 0:
        raise ValueError("bound must be positive")
    levels = (1 << bits) - 1
    values = np.clip(np.asarray(x, dtype=np.float32), -bound, bound)
    codes = np.rint((values + bound) * levels / (2 * bound)).astype(np.uint16)
    restored = codes.astype(np.float32) * (2 * bound) / levels - bound
    return codes, restored.astype(np.float32)
