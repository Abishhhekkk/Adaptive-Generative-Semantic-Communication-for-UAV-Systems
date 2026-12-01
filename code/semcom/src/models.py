"""Frozen architectures (Day 1). Weights may change, layers may not."""
import torch, torch.nn as nn, torch.nn.functional as F

MAX_DIM = 64

def _block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

class EncoderSmall(nn.Module):
    """Low-cost encoder for high Pi load."""
    def __init__(self, d=MAX_DIM):
        super().__init__()
        self.f = nn.Sequential(_block(3, 16), nn.MaxPool2d(2), _block(16, 32), nn.MaxPool2d(2),
                               _block(32, 64), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.fc = nn.Linear(64, d)
    def forward(self, x): return self.fc(self.f(x))

class EncoderFull(nn.Module):
    """Higher-capacity encoder for low Pi load."""
    def __init__(self, d=MAX_DIM):
        super().__init__()
        self.f = nn.Sequential(_block(3, 64), _block(64, 64), nn.MaxPool2d(2),
                               _block(64, 128), _block(128, 128), nn.MaxPool2d(2),
                               _block(128, 256), _block(256, 256), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.fc = nn.Sequential(nn.Linear(256, 256), nn.ReLU(inplace=True), nn.Linear(256, d))
    def forward(self, x): return self.fc(self.f(x))

ENCODERS = {"small": EncoderSmall, "full": EncoderFull}

# ---------- transmitter side: select k, power-normalize, quantize ----------
class _STERound(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x): return torch.round(x)
    @staticmethod
    def backward(ctx, g): return g

def quantize(z, bits=8, clip=3.0):
    """Uniform quantizer on [-clip, clip] with straight-through gradient."""
    L = 2 ** bits - 1
    q = _STERound.apply((z.clamp(-clip, clip) + clip) / (2 * clip) * L)
    return q / L * (2 * clip) - clip

def tx_prepare(z, k, total_power=64.0, bits=8):
    """First k dims (nested), normalize to fixed TOTAL power, then 8-bit quantize."""
    zk = z[:, :k]
    zk = zk / (zk.pow(2).sum(1, keepdim=True).sqrt() + 1e-8) * total_power ** 0.5
    return quantize(zk, bits=bits, clip=4.0 * (total_power / k) ** 0.5)

def awgn(x, snr_db):
    """Noise var per dim = 10^(-snr/10); SNR reference = per-dim power 1 (k=64)."""
    return x + 10 ** (-snr_db / 20) * torch.randn_like(x)

# ---------- receivers ----------
class PlainDecoder(nn.Module):
    """Task-oriented learned non-generative baseline (NOT DeepJSCC)."""
    def __init__(self, d=MAX_DIM, hidden=256, n_cls=10):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d + 2, hidden), nn.ReLU(inplace=True),
                                 nn.Linear(hidden, hidden), nn.ReLU(inplace=True),
                                 nn.Linear(hidden, n_cls))
        self.d = d
    def forward(self, y, k, snr_db):
        B = y.shape[0]
        pad = F.pad(y, (0, self.d - y.shape[1]))
        side = torch.stack([torch.full((B,), k / self.d), torch.full((B,), snr_db / 20)], 1).to(y.device)
        return self.net(torch.cat([pad, side], 1))

def n_params(m): return sum(p.numel() for p in m.parameters())
