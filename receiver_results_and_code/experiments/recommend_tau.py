"""Recommended (receiver, m, tau) per (encoder, k, SNR), chosen on validation, checked once on test.

Tau is applied to the per-SNR temperature-calibrated confidence (OnnxReceiver with snr_db).
Targets: accepted accuracy >= 85 / 90 / 95 %, and fixed coverage 80 % / 60 %.
Suggested controller mapping: priority "latency" -> tau_cov80 (reject ~20 %),
priority "accuracy" -> tau_acc90. Config levels low / normal / high -> tau_acc85 / 90 / 95.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import receiver_ablation as R  # noqa: E402

# Cheapest receiver within noise of the best on validation (see ablation_summary.csv).
CHOICE = {"small": ("plain_wide", 1), "full": ("plain", 1)}


def check(conf, correct, tau):
    if np.isnan(tau):
        return float("nan"), 0.0
    acc = conf >= tau
    return (float(correct[acc].mean()) if acc.any() else float("nan")), float(acc.mean())


def main():
    torch.set_num_threads(2)
    temps = {}
    for f in R.OUT.glob("temperatures_*.json"):
        temps.update(json.loads(f.read_text()))
    rows = []
    for variant, (kind, m_use) in CHOICE.items():
        data = R.load_latents(variant)
        model = R.load_receiver(kind, variant, 0)
        T = {int(k): v for k, v in temps[f"{variant}/{kind}"].items()}
        res = {}
        for split in ("val", "test"):
            for k, snr, m, correct, _, conf in R.run_grid(model, kind, data[split], data[f"{split}_y"],
                                                          T, R.CHANNEL_SEEDS[0]):
                if m == m_use:
                    res[(split, k, snr)] = (conf, correct)
        for k in R.K_VALUES:
            for snr in R.SNR_VALUES:
                vc, vk = res[("val", k, snr)]
                tc, tk = res[("test", k, snr)]
                row = [variant, kind, m_use, k, snr, T[snr], float(vk.mean()), float(tk.mean())]
                taus = {"cov80": R.selective(vc, vk, 0.8)[1], "cov60": R.selective(vc, vk, 0.6)[1],
                        "acc85": R.tau_for_accuracy(vc, vk, 0.85)[0],
                        "acc90": R.tau_for_accuracy(vc, vk, 0.90)[0],
                        "acc95": R.tau_for_accuracy(vc, vk, 0.95)[0]}
                for name, tau in taus.items():
                    a, c = check(tc, tk, tau)
                    row += [tau, a, c]
                rows.append(row)
    header = ["encoder", "receiver", "m", "k", "snr_db", "temperature", "val_accuracy", "test_accuracy"]
    for name in ("cov80", "cov60", "acc85", "acc90", "acc95"):
        header += [f"tau_{name}", f"test_accepted_accuracy_{name}", f"test_coverage_{name}"]
    R.write_csv(R.OUT / "tau_recommendations_controller.csv", header, rows)


if __name__ == "__main__":
    main()
