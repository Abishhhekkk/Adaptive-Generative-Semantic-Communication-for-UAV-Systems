import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from semantic_comm.receivers import CVAEReceiver, inference_parameter_count, make_receiver


def test_mixed_channel_matches_project_transmit_without_noise():
    from receiver_ablation import transmit_mixed
    from train_cifar10 import transmit
    z = torch.tanh(torch.randn(64, 64))
    for k in (16, 32, 48, 64):
        np.testing.assert_allclose(transmit(z, k, 300).numpy(),
                                   transmit_mixed(z, k, 300.0).numpy(), atol=1e-6)


def test_mixed_channel_noise_variance_and_padding():
    from receiver_ablation import transmit_mixed
    z = torch.tanh(torch.randn(4000, 64))
    noise = transmit_mixed(z, 16, 0.0) - transmit_mixed(z, 16, 300.0)
    assert noise[:, :16].var().item() == pytest.approx(1 / 64, rel=0.05)
    assert noise[:, 16:].abs().max().item() == 0.0


def test_receivers_share_input_output_shapes():
    x = torch.randn(5, 64)
    for kind in ("plain", "plain_wide", "cvae", "cvae_fb"):
        model = make_receiver(kind).eval()
        assert model(x).shape == (5, 10)


def test_cvae_sampling_is_reproducible_and_parameter_count_excludes_posterior():
    model = CVAEReceiver().eval()
    x = torch.randn(3, 64)
    a = model.sample_logits(x, 4, torch.Generator().manual_seed(1))
    b = model.sample_logits(x, 4, torch.Generator().manual_seed(1))
    assert a.shape == (4, 3, 10) and torch.equal(a, b)
    total = sum(p.numel() for p in model.parameters())
    assert inference_parameter_count(model) == total - sum(p.numel() for p in model.posterior.parameters())
