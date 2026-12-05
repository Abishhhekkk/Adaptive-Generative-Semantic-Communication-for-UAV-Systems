"""Validation-derived lookup for controlled simulated operating scenarios.

Current lookup keys are (SNR scenario, configured Pi-load category, mission
priority). The table returns encoder, semantic dimension k, receiver, inference
budget m, and confidence threshold tau. Receiver capacity and live sensing are
not lookup inputs in the current experiment.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Decision:
    encoder: str
    k: int
    m: int
    tau: float
    receiver: str = "plain"


class LookupController:
    def __init__(self, table):
        self.table = dict(table)

    def select(self, snr_db, load, priority):
        key = (float(snr_db), load, priority)
        if key not in self.table:
            raise KeyError(f"No validated controller entry for {key}")
        return self.table[key]


def validate_decision(decision, max_k=64):
    if decision.encoder not in {"small", "full"}:
        raise ValueError("encoder must be 'small' or 'full'")
    if decision.receiver not in {"plain", "plain_wide", "cvae", "cvae_fb"}:
        raise ValueError("receiver must be plain, plain_wide, cvae, or cvae_fb")
    if decision.k not in {16, 32, 48, 64} or decision.k > max_k:
        raise ValueError("k must be 16, 32, 48, or 64 and <= max_k")
    if decision.m not in {1, 2, 4, 8}:
        raise ValueError("m must be 1, 2, 4, or 8")
    if not 0 <= decision.tau <= 1:
        raise ValueError("tau must be in [0, 1]")
