"""Probability aggregation and confidence-based acceptance helpers."""
import numpy as np


def aggregate_probabilities(samples):
    """Average m class-probability vectors, then return mean and max confidence."""
    p = np.asarray(samples, dtype=np.float64)
    if p.ndim < 2 or p.shape[0] < 1:
        raise ValueError("samples must have shape (m, ..., classes), with m >= 1")
    if np.any(p < 0) or not np.all(np.isfinite(p)):
        raise ValueError("probabilities must be finite and non-negative")
    sums = p.sum(axis=-1, keepdims=True)
    if np.any(sums <= 0):
        raise ValueError("each probability vector must have positive sum")
    mean_p = (p / sums).mean(axis=0)
    return mean_p.astype(np.float32), mean_p.max(axis=-1).astype(np.float32)


def accept_or_reject(probabilities, threshold):
    """Return predicted class indices, or -1 for items below confidence threshold."""
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be in [0, 1]")
    p = np.asarray(probabilities)
    if p.ndim < 1 or p.shape[-1] < 1:
        raise ValueError("probabilities must include a non-empty class axis")
    return np.where(p.max(axis=-1) >= threshold, p.argmax(axis=-1), -1)
