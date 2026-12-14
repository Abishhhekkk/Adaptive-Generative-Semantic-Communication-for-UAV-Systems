"""Validation-derived lookup for controlled simulated operating scenarios.

Capacity-aware tables use (SNR, configured Pi-load category, mission priority,
receiver-capacity scenario) keys. The capacity scenario is an explicit budget
setting derived from the Ubuntu/WSL receiver profile, not live sensing.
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

    def select(self, snr_db, load, priority, receiver_capacity=None):
        base_key = (float(snr_db), load, priority)
        if receiver_capacity is not None:
            if receiver_capacity not in {"constrained", "roomy"}:
                raise ValueError("receiver_capacity must be 'constrained' or 'roomy'")
            capacity_key = (*base_key, receiver_capacity)
            if capacity_key in self.table:
                return self.table[capacity_key]
        # Keep compatibility with existing three-input lookup tables.
        if base_key in self.table:
            return self.table[base_key]
        raise KeyError(
            f"No validated controller entry for {base_key}"
            + (f" and capacity={receiver_capacity!r}" if receiver_capacity else "")
        )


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
