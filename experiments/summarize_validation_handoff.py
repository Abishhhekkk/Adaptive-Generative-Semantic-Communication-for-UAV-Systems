"""Join validation accuracy, calibration and receiver cost into handoff tables + plots.

Inputs (all validation-only): accuracy_vs_m.csv, calibration_validation.csv,
encoder_k_validation.csv from validate_receivers.py; receiver_cost.csv (parameter
counts / MACs); receiver_runtime_profile.csv (Abishek's Ubuntu/WSL latency + RSS).
Writes results/receiver/receiver_m_sweep_validation.csv and plots/*.png.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "receiver"
REPRESENTATIVE_SNR = (-5, 0, 10, 20)
COLORS = {"joint": "#888888", "plain": "#257de0", "plain_wide": "#f47230",
          "cvae": "#00b894", "cvae_fb": "#6a4ce2"}
LABELS = {"joint": "Joint plain decoder (Pi export)", "plain": "Plain (9.6k)",
          "plain_wide": "Plain, param-matched (48.7k)", "cvae": "cVAE (48.9k)",
          "cvae_fb": "cVAE free-bits (40.7k)"}


def main():
    acc = pd.read_csv(OUT / "accuracy_vs_m.csv")
    cal = pd.read_csv(OUT / "calibration_validation.csv")
    cost = pd.read_csv(OUT / "receiver_cost.csv")
    prof = pd.read_csv(OUT / "receiver_runtime_profile.csv")

    a = acc[(acc.k == "avg") & acc.snr_db.isin(REPRESENTATIVE_SNR)]
    a = a[a.receiver != "joint"][["encoder", "receiver", "snr_db", "m", "mean", "std", "n"]]
    c = cal[cal.k == "avg"][["encoder", "receiver", "snr_db", "m", "temperature",
                             "mean_conf_cal", "ece_raw", "ece_cal"]]
    c = c.astype({"m": int})
    # deterministic receivers: calibration identical for every m
    det = c[c.receiver.isin(["plain", "plain_wide"])]
    c = pd.concat([c[~c.receiver.isin(["plain", "plain_wide"])]] +
                  [det.assign(m=m) for m in (2, 4, 8)] + [det])
    c = c.drop_duplicates(["encoder", "receiver", "snr_db", "m"])
    co = cost[["encoder", "receiver", "inference_params", "m", "macs_per_image"]].copy()
    det_cost = co[co.receiver.isin(["plain", "plain_wide"])]
    co = pd.concat([co[~co.receiver.isin(["plain", "plain_wide"])]] +
                   [det_cost.assign(m=m) for m in (1, 2, 4, 8)]).drop_duplicates(
                       ["encoder", "receiver", "m"])
    pr = prof[["encoder", "receiver", "m", "median_latency_ms", "p95_latency_ms",
               "incremental_peak_rss_after_load_mb"]].rename(columns={
                   "median_latency_ms": "wsl_median_ms", "p95_latency_ms": "wsl_p95_ms",
                   "incremental_peak_rss_after_load_mb": "wsl_incremental_rss_mb"})
    t = (a.astype({"m": int}).merge(c, on=["encoder", "receiver", "snr_db", "m"], how="left")
         .merge(co, on=["encoder", "receiver", "m"], how="left")
         .merge(pr, on=["encoder", "receiver", "m"], how="left"))
    t = t.rename(columns={"mean": "accuracy_mean", "std": "accuracy_std_over_channel_seeds",
                          "n": "channel_seeds"})
    t.insert(0, "split", "val")
    t["note"] = np.where(t.receiver.isin(["plain", "plain_wide"]),
                         "deterministic: m>1 repeats the same output; MACs shown for one pass", "")
    t.sort_values(["encoder", "receiver", "snr_db", "m"]).round(6).to_csv(
        OUT / "receiver_m_sweep_validation.csv", index=False)
    plots(acc, cal)
    print("wrote receiver_m_sweep_validation.csv and plots")


def plots(acc, cal):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pdir = OUT / "plots"
    pdir.mkdir(exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "font.size": 10,
                         "axes.edgecolor": "#999999", "text.color": "#191919"})
    kav = acc[acc.k == "avg"]

    # accuracy vs k at each SNR (plain receiver), both encoders
    kv = pd.read_csv(OUT / "encoder_k_validation.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    shades = dict(zip((-5, 0, 5, 10, 15, 20),
                      ["#c6dbef", "#9ecae1", "#6baed6", "#3182bd", "#08519c", "#08306b"]))
    for ax, enc in zip(axes, ("small", "full")):
        for snr in (-5, 0, 5, 10, 15, 20):
            d = kv[(kv.encoder == enc) & (kv.receiver == "plain") & (kv.snr_db == snr)].sort_values("k")
            ax.plot(d.bits_per_image, 100 * d.accuracy, color=shades[snr], lw=2, marker="o", ms=4,
                    label=f"{snr} dB")
        ax.set_xticks([128, 256, 384, 512])
        ax.set_title(f"{enc} encoder, plain receiver", loc="left")
        ax.set_xlabel("Bits per image (8 x k)")
    axes[0].set_ylabel("Validation accuracy (%)")
    axes[1].legend(frameon=False, fontsize=8, title="SNR", loc="center left", bbox_to_anchor=(1, 0.5))
    fig.tight_layout()
    fig.savefig(pdir / "val_accuracy_vs_bits.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # accuracy vs SNR per receiver (k averaged, m = 1; cVAE at m = 8)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=False)
    for ax, enc in zip(axes, ("small", "full")):
        for rx, m in [("joint", 1), ("plain", 1), ("plain_wide", 1), ("cvae", 8), ("cvae_fb", 8)]:
            d = kav[(kav.encoder == enc) & (kav.receiver == rx) & (kav.m == m)].sort_values("snr_db")
            ax.plot(d.snr_db, 100 * d["mean"], color=COLORS[rx], lw=2, marker="o", ms=4,
                    label=LABELS[rx] + (f", m={m}" if rx.startswith("cvae") else ""))
        ax.set_title(f"{enc} encoder", loc="left")
        ax.set_xlabel("SNR (dB)")
    axes[0].set_ylabel("Validation accuracy (%), k averaged")
    axes[1].legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1, 0.5))
    fig.tight_layout()
    fig.savefig(pdir / "val_accuracy_vs_snr.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # accuracy vs m as gap to plain (pp)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, enc in zip(axes, ("small", "full")):
        ref = kav[(kav.encoder == enc) & (kav.receiver == "plain") & (kav.m == 1)].set_index("snr_db")["mean"]
        for snr, ls in [(-5, "-"), (10, "--")]:
            for rx in ("cvae_fb", "cvae", "plain_wide"):
                d = kav[(kav.encoder == enc) & (kav.receiver == rx) & (kav.snr_db == snr)].sort_values("m")
                ax.plot(d.m, 100 * (d["mean"] - ref[snr]), color=COLORS[rx], ls=ls, lw=2,
                        marker="o", ms=4, label=f"{LABELS[rx]}, {snr} dB")
        ax.axhline(0, color="#666666", lw=1)
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8], ["1", "2", "4", "8"])
        ax.set_title(f"{enc} encoder", loc="left")
        ax.set_xlabel("m (receiver samples)")
    axes[0].set_ylabel("Accuracy minus plain receiver (pp)")
    axes[1].legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1, 0.5))
    fig.tight_layout()
    fig.savefig(pdir / "val_accuracy_vs_m.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ECE raw vs calibrated
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    c = cal[(cal.k == "avg")]
    for ax, enc in zip(axes, ("small", "full")):
        for rx, m in [("plain", 1), ("plain_wide", 1), ("cvae_fb", 8)]:
            d = c[(c.encoder == enc) & (c.receiver == rx) & (c.m == m)].sort_values("snr_db")
            ax.plot(d.snr_db, d.ece_raw, color=COLORS[rx], ls="--", lw=2, marker="o", ms=4,
                    label=f"{LABELS[rx]} raw")
            ax.plot(d.snr_db, d.ece_cal, color=COLORS[rx], ls="-", lw=2, marker="o", ms=4,
                    label=f"{LABELS[rx]} calibrated")
        ax.set_title(f"{enc} encoder", loc="left")
        ax.set_xlabel("SNR (dB)")
    axes[0].set_ylabel("ECE (15 bins, k averaged)")
    axes[1].legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1, 0.5))
    fig.tight_layout()
    fig.savefig(pdir / "val_ece_vs_snr.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
