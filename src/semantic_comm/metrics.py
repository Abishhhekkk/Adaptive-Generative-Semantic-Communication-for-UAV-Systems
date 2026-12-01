"""Task and reliability metrics."""
import numpy as np


def accuracy(predictions, targets):
    pred, target = np.asarray(predictions), np.asarray(targets)
    if pred.shape != target.shape or pred.size == 0:
        raise ValueError("predictions and targets must have the same non-empty shape")
    return float(np.mean(pred == target))


def bits_per_image(k, bits_per_dimension=8):
    if k <= 0 or bits_per_dimension <= 0:
        raise ValueError("k and bits_per_dimension must be positive")
    return int(k * bits_per_dimension)


def accepted_accuracy(predictions, targets):
    """Return accuracy among accepted predictions and the fraction accepted."""
    pred, target = np.asarray(predictions), np.asarray(targets)
    if pred.shape != target.shape or pred.size == 0:
        raise ValueError("predictions and targets must have the same non-empty shape")
    accepted = pred >= 0
    coverage = float(accepted.mean())
    score = float(np.mean(pred[accepted] == target[accepted])) if accepted.any() else float("nan")
    return score, coverage
