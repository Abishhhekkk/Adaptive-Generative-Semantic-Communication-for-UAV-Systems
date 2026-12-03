import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from semantic_comm.models import (
    ConditionalVAEReceiver, SideInfoPlainReceiver, count_parameters,
    make_side_info, matched_plain_hidden,
)


def test_cvae_shapes_and_sampling():
    model = ConditionalVAEReceiver().eval()
    x, side = torch.randn(5, 64), make_side_info(32, 10, 5)
    assert model.sample_logits(x, side, 4).shape == (4, 5, 10)
    # stochastic: different z draws give different logits
    s = model.sample_logits(x, side, 2)
    assert not torch.allclose(s[0], s[1])


def test_cvae_training_pass_outputs():
    model = ConditionalVAEReceiver()
    out = model(torch.randn(6, 64), make_side_info(16, 0, 6), torch.randn(6, 64), torch.randint(0, 10, (6,)))
    assert out["logits_q"].shape == out["logits_p"].shape == (6, 10)
    assert out["recon"].shape == (6, 64) and out["kl"].shape == (6,)
    assert (out["kl"] >= -1e-5).all()


def test_plain_control_is_deterministic_so_m_cannot_help():
    model = SideInfoPlainReceiver().eval()
    s = model.sample_logits(torch.randn(3, 64), make_side_info(48, 5, 3), 8)
    assert torch.equal(s[0], s[7])


def test_parameter_counts_are_matched_within_two_percent():
    cvae = ConditionalVAEReceiver()
    plain = SideInfoPlainReceiver(hidden=matched_plain_hidden(cvae.inference_parameters()))
    assert abs(count_parameters(plain) - cvae.inference_parameters()) / cvae.inference_parameters() < 0.02
