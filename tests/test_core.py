import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from semantic_comm.channel import awgn, normalize_total_power, packet_loss
from semantic_comm.controller import Decision, LookupController, validate_decision
from semantic_comm.metrics import accepted_accuracy, bits_per_image
from semantic_comm.quantization import quantize_latent
from semantic_comm.receiver import accept_or_reject, aggregate_probabilities


def test_total_power_is_fixed_per_vector():
    y = normalize_total_power(np.array([[3., 4.], [0., 2.]]), 2.0)
    np.testing.assert_allclose(np.sum(y * y, axis=-1), [2., 2.], rtol=1e-6, atol=1e-7)


def test_awgn_is_seed_reproducible():
    x = np.ones(16, dtype=np.float32)
    np.testing.assert_array_equal(
        awgn(x, 5, np.random.default_rng(7)),
        awgn(x, 5, np.random.default_rng(7)),
    )


def test_packet_loss_extremes():
    x = np.ones(3)
    received, dropped = packet_loss(x, 1.0, np.random.default_rng(0))
    assert dropped and not received.any()
    received, dropped = packet_loss(x, 0.0, np.random.default_rng(0))
    assert not dropped
    np.testing.assert_array_equal(received, x)


def test_quantization_clips_and_round_trips():
    x = np.array([-2., -0.5, 0., 0.5, 2.])
    codes, restored = quantize_latent(x)
    assert codes.dtype == np.uint16
    assert np.max(np.abs(restored - np.clip(x, -1, 1))) <= 2 / 255


def test_average_probabilities_then_reject():
    mean, confidence = aggregate_probabilities(np.array([[.8, .2], [.2, .8]]))
    np.testing.assert_allclose(mean, [.5, .5])
    assert confidence == pytest.approx(.5)
    assert accept_or_reject(mean, .6) == -1


def test_lookup_requires_explicit_entries():
    item = Decision("small", 16, 2, .9)
    validate_decision(item)
    table = LookupController({(0.0, "high", "normal"): item})
    assert table.select(0, "high", "normal") == item


def test_payload_and_accepted_metrics():
    assert bits_per_image(32, 8) == 256
    score, coverage = accepted_accuracy(
        np.array([1, -1, 0]), np.array([1, 1, 0])
    )
    assert score == 1.0
    assert coverage == pytest.approx(2 / 3)
