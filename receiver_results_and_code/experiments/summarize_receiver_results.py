"""Summarize receiver ablation CSVs into report tables and plots.

Reads results/receiver/{accuracy_grid,calibration,tau_table}.csv and writes:
  ablation_summary.csv   cVAE vs plain vs param-matched plain, test split, mean +/- std
  accuracy_vs_m.csv      accuracy for m = 1, 2, 4, 8 at every SNR (k averaged and per k)
  calibration_summary.csv ECE raw vs temperature-scaled, per receiver and SNR
  tau_recommendations.csv validation-chosen tau per (encoder, receiver, k, SNR, m)
  plots/*.png
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "receiver"
COLORS = {"plain": "#257de0", "plain_wide": "#f47230", "cvae": "#00b894",
          "cvae_fb": "#6a4ce2", "plain_mcdropout": "#ee7fac"}
LABELS = {"plain": "Plain (9.6k params)", "plain_wide": "Plain, param-matched (48.7k)",
          "cvae": "cVAE (48.9k)", "cvae_fb": "cVAE free-bits (40.6k)",
          "plain_mcdropout": "Plain + MC dropout"}


def mean_std(g):
    return pd.Series({"mean": g.mean(), "std": g.std(ddof=1) if len(g) > 1 else 0.0, "n": len(g)})


def read_all(stem):
    files = sorted(OUT.glob(f"{stem}_*.csv"))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def main():
    grid = read_all("accuracy_grid")
    test = grid[grid.split == "test"]

    # ---- ablation: per (encoder, k, snr), seeds x channel seeds pooled ------------
    def acc(df, rec, m):
        return df[(df.receiver == rec) & (df.m == m)]

    pieces = []
    for (enc, k, snr), cell in test.groupby(["encoder", "k", "snr_db"]):
        row = {"encoder": enc, "k": k, "snr_db": snr}
        for name, rec, m in [("plain", "plain", 1), ("plain_wide", "plain_wide", 1),
                             ("cvae_m1", "cvae", 1), ("cvae_m8", "cvae", 8),
                             ("cvae_fb_m1", "cvae_fb", 1), ("cvae_fb_m8", "cvae_fb", 8)]:
            sel = acc(cell, rec, m).accuracy
            row[f"{name}_mean"], row[f"{name}_std"] = sel.mean(), sel.std(ddof=1)
        plains = [("plain", row["plain_mean"], row["plain_std"]),
                  ("plain_wide", row["plain_wide_mean"], row["plain_wide_std"])]
        cvaes = [(n, row[f"{n}_mean"], row[f"{n}_std"]) for n in ("cvae_m8", "cvae_fb_m8")]
        bp, bc = max(plains, key=lambda t: t[1]), max(cvaes, key=lambda t: t[1])
        d, noise = bc[1] - bp[1], np.sqrt(bc[2] ** 2 + bp[2] ** 2)
        row.update({"best_plain": bp[0], "best_cvae": bc[0], "best_cvae_minus_best_plain": d,
                    "verdict": ("cvae_better" if d > 2 * noise and d > 0.003 else
                                "plain_better" if -d > 2 * noise and -d > 0.003 else
                                "no_clear_difference")})
        pieces.append(row)
    abl = pd.DataFrame(pieces).sort_values(["encoder", "k", "snr_db"])
    abl.round(4).to_csv(OUT / "ablation_summary.csv", index=False)

    # ---- accuracy vs m -------------------------------------------------------------
    t2 = test.copy()
    per_k = (t2.groupby(["encoder", "receiver", "k", "snr_db", "m"]).accuracy
             .apply(mean_std).unstack().reset_index())
    # k-averaged: average over k first within each (seed, channel seed), then mean/std
    kav = (t2.groupby(["encoder", "receiver", "train_seed", "channel_seed", "snr_db", "m"])
           .accuracy.mean().reset_index()
           .groupby(["encoder", "receiver", "snr_db", "m"]).accuracy.apply(mean_std)
           .unstack().reset_index())
    kav.insert(2, "k", "avg")
    vs_m = pd.concat([kav, per_k.astype({"k": str})]).round(4)
    # deterministic receivers only have m = 1: replicate rows so the table is complete
    det = vs_m[vs_m.receiver.isin(["plain", "plain_wide"])]
    det = pd.concat([det.assign(m=m, note="deterministic: same as m=1") for m in (1, 2, 4, 8)])
    vs_m = pd.concat([vs_m[~vs_m.receiver.isin(["plain", "plain_wide"])].assign(note=""), det])
    vs_m = vs_m.sort_values(["encoder", "receiver", "k", "snr_db", "m"])
    vs_m.to_csv(OUT / "accuracy_vs_m.csv", index=False)

    # ---- calibration summary -------------------------------------------------------
    cal = read_all("calibration")
    cal["scaling"] = cal.confidence
    cs = (cal.groupby(["split", "encoder", "receiver", "m", "snr_db", "scaling"])
          [["temperature", "accuracy", "mean_confidence", "ece_15bin",
            "accuracy_at_80pct_coverage", "accuracy_at_60pct_coverage"]]
          .mean().reset_index())
    cs.round(4).to_csv(OUT / "calibration_summary.csv", index=False)

    # ---- tau recommendations (validation only) -------------------------------------
    tau = read_all("tau_table")
    tv = tau[tau.split == "val"].drop(columns="split")
    tv.round(4).to_csv(OUT / "tau_recommendations.csv", index=False)

    plots(abl, vs_m, cs)
    print("summaries written to", OUT.relative_to(ROOT))


def plots(abl, vs_m, cs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pdir = OUT / "plots"
    pdir.mkdir(exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "font.size": 10,
                         "axes.edgecolor": "#999999", "text.color": "#191919"})

    # accuracy vs SNR (k averaged), m=1 for plain, m=1 and 8 for cVAE
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    kav = vs_m[vs_m.k == "avg"]
    for ax, enc in zip(axes, ("small", "full")):
        for rec, m, ls in [("plain", 1, "-"), ("plain_wide", 1, "-"), ("cvae", 8, "-"),
                           ("cvae_fb", 1, "--"), ("cvae_fb", 8, "-")]:
            d = kav[(kav.encoder == enc) & (kav.receiver == rec) & (kav.m == m)].sort_values("snr_db")
            lab = LABELS[rec] + (f", m={m}" if rec.startswith("cvae") else "")
            ax.errorbar(d.snr_db, d["mean"], yerr=d["std"], color=COLORS[rec], ls=ls, lw=2,
                        marker="o", ms=4, capsize=2, label=lab)
        ax.set_title(f"{enc} encoder", loc="left")
        ax.set_xlabel("SNR (dB)")
    axes[0].set_ylabel("Test accuracy (k averaged)")
    axes[1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(pdir / "accuracy_vs_snr.png", dpi=150)
    plt.close(fig)

    # accuracy vs m: gap to the deterministic param-matched plain receiver (pp)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, enc in zip(axes, ("small", "full")):
        ref = kav[(kav.encoder == enc) & (kav.receiver == "plain_wide") & (kav.m == 1)].set_index("snr_db")["mean"]
        for snr, ls in [(-5, "-"), (5, "--"), (20, ":")]:
            for rec in ("cvae_fb", "plain_mcdropout", "cvae"):
                d = kav[(kav.encoder == enc) & (kav.receiver == rec) & (kav.snr_db == snr)].sort_values("m")
                ax.plot(d.m, 100 * (d["mean"] - ref[snr]), color=COLORS[rec], ls=ls, lw=2,
                        marker="o", ms=4, label=f"{LABELS[rec]}, {snr} dB")
        ax.axhline(0, color="#666666", lw=1)
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8], ["1", "2", "4", "8"])
        ax.set_title(f"{enc} encoder", loc="left")
        ax.set_xlabel("m (receiver samples)")
    axes[0].set_ylabel("Accuracy minus param-matched plain (pp)")
    axes[1].legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1, 0.5))
    fig.tight_layout()
    fig.savefig(pdir / "accuracy_vs_m.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ECE raw vs temperature, test split
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    c = cs[(cs.split == "test") & (cs.m.isin([1, 8]))]
    for ax, enc in zip(axes, ("small", "full")):
        for rec in ("plain", "plain_wide", "cvae_fb"):
            m = 8 if rec.startswith("cvae") else 1
            for sc, ls in [("raw", "--"), ("temperature", "-")]:
                d = c[(c.encoder == enc) & (c.receiver == rec) & (c.m == m) & (c.scaling == sc)].sort_values("snr_db")
                ax.plot(d.snr_db, d.ece_15bin, color=COLORS[rec], ls=ls, lw=2, marker="o", ms=4,
                        label=f"{LABELS[rec]}{', m=8' if rec.startswith('cvae') else ''} ({sc})")
        ax.set_title(f"{enc} encoder", loc="left")
        ax.set_xlabel("SNR (dB)")
    axes[0].set_ylabel("ECE (15 bins, k averaged)")
    axes[1].legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1, 0.5))
    fig.tight_layout()
    fig.savefig(pdir / "ece_vs_snr.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
