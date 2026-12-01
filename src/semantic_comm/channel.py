"""NumPy channel models for development and simulation."""
import numpy as np


def normalize_total_power(x, total_power=1.0):
    """Normalize each final-axis vector to the same total power."""
    if total_power <= 0:
        raise ValueError("total_power must be positive")
    x = np.asarray(x, dtype=np.float32)
    power = np.sum(x * x, axis=-1, keepdims=True)
    scale = np.sqrt(total_power / np.maximum(power, np.finfo(np.float32).tiny))
    return x * scale


def awgn(x, snr_db, rng):
    """Add real AWGN where SNR = signal power / noise power."""
    x = np.asarray(x, dtype=np.float32)
    if x.size == 0:
        return x.copy()
    signal_power = float(np.mean(x * x))
    if signal_power == 0:
        return x.copy()
    noise_power = signal_power / (10.0 ** (snr_db / 10.0))
    noise = rng.normal(0.0, np.sqrt(noise_power), size=x.shape)
    return x + noise.astype(np.float32)


def packet_loss(x, loss_probability, rng):
    """Drop the full latent packet with probability p; return data and drop flag."""
    if not 0.0 <= loss_probability <= 1.0:
        raise ValueError("loss_probability must be in [0, 1]")
    x = np.asarray(x, dtype=np.float32)
    dropped = bool(rng.random() < loss_probability)
    return (np.zeros_like(x) if dropped else x.copy()), dropped
