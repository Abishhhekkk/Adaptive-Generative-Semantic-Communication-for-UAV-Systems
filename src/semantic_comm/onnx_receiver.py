"""Drop-in ONNX receiver wrapper for the integration / Pi pipeline.

Usage::

    from semantic_comm.onnx_receiver import OnnxReceiver
    rx = OnnxReceiver("checkpoints/receiver_export/receiver_cvae_full.onnx")
    mean_p, confidence = rx.predict(received, m=4, seed=image_seed, snr_db=10)
    label = accept_or_reject(mean_p, tau)          # -1 means reject

``received`` is the (1, 64) or (N, 64) float32 output of
``run_pi.prepare_transmission`` (k sent values, zero padded to 64).

Exported logits are uncalibrated. ``receiver_meta.json`` holds a temperature per
SNR (fitted on validation); pass ``snr_db`` and the wrapper divides the logits by
the temperature of the nearest calibrated SNR before softmax, so the returned
confidence is the calibrated value that tau is compared with.
Plain receivers are deterministic: m > 1 returns the same answer as m = 1, so
the controller should use m = 1 with them. The cVAE draws m prior samples
(eps ~ N(0, I) fed in from NumPy, so results are reproducible from ``seed``)
and averages the m softmax vectors, as in the project's aggregation rule.
"""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .receiver import aggregate_probabilities


class OnnxReceiver:
    def __init__(self, path, meta_path=None, threads=1):
        path = Path(path)
        meta_path = Path(meta_path) if meta_path else path.with_name("receiver_meta.json")
        self.meta = json.loads(meta_path.read_text())[path.name]
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.stochastic = bool(self.meta["stochastic"])
        self.code_dim = self.meta["code_dim"]
        self.temperatures = {float(k): float(v) for k, v in self.meta["temperature_by_snr_db"].items()}

    def temperature(self, snr_db):
        if snr_db is None:
            return 1.0
        nearest = min(self.temperatures, key=lambda s: abs(s - float(snr_db)))
        return self.temperatures[nearest]

    def logits(self, received, m=1, seed=0):
        """Return calibrated logits of shape (m, N, 10)."""
        received = np.asarray(received, dtype=np.float32).reshape(-1, 64)
        n = received.shape[0]
        if not self.stochastic:
            out = self.session.run(["logits"], {"received": received})[0]
            return np.broadcast_to(out, (m, n, out.shape[-1]))
        eps = np.random.default_rng(seed).standard_normal((m * n, self.code_dim)).astype(np.float32)
        tiled = np.tile(received, (m, 1))
        out = self.session.run(["logits"], {"received": tiled, "eps": eps})[0]
        return out.reshape(m, n, -1)

    def predict(self, received, m=1, seed=0, snr_db=None):
        """Return (mean probabilities (N, 10), max confidence (N,)), calibrated for snr_db."""
        lg = self.logits(received, m, seed) / self.temperature(snr_db)
        lg = lg - lg.max(axis=-1, keepdims=True)
        p = np.exp(lg)
        p /= p.sum(axis=-1, keepdims=True)
        return aggregate_probabilities(p)
