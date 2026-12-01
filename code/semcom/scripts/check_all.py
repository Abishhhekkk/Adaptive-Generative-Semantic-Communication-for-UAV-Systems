"""Sanity checks (steps 1-2). Run from VS Code with the play button, or: python scripts/check_all.py"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import torch
from models import *

x = torch.randn(8, 3, 32, 32)
zs = {n: c().eval()(x) for n, c in ENCODERS.items()}
assert zs["small"].shape == zs["full"].shape == (8, 64), "latent dims differ"
print("params:", {n: f"{n_params(c()):,}" for n, c in ENCODERS.items()})

d = PlainDecoder()
for k in [16, 32, 48, 64]:
    t = tx_prepare(zs["full"], k)
    p = t.pow(2).sum(1)
    assert t.shape[1] == k and torch.allclose(p, torch.full_like(p, 64.0), atol=1.5), f"power wrong at k={k}: {p.mean()}"
    assert d(awgn(t, 5), k, 5).shape == (8, 10)
print("PASS 1: shapes, fixed total power, decoder output")

e, d = EncoderSmall(), PlainDecoder()
y = torch.randint(0, 10, (8,))
loss = torch.nn.functional.cross_entropy(d(awgn(tx_prepare(e(x), 32), 10), 32, 10), y)
loss.backward()
g = sum(p.grad.abs().sum().item() for p in e.parameters() if p.grad is not None)
assert g > 0, "no gradient reaches encoder (quantizer/channel broken)"
print(f"PASS 2: gradients reach encoder (sum={g:.3f})")