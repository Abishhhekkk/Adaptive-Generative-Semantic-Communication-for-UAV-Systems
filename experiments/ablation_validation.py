"""cVAE vs. plain ablation on the validation split only (3 receiver training seeds x
3 channel seeds per cell), from results/receiver/accuracy_grid_{small,full}.csv.

Writes results/receiver/ablation_summary.csv. A cell is "cvae_better" / "plain_better"
only if the difference between the best cVAE (m=8) and the best plain receiver is
larger than both 0.5 pp and twice the combined seed standard deviation.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "receiver"
TOL = 0.005


def main():
    grid = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("accuracy_grid_*.csv"))])
    val = grid[grid.split == "val"]
    rows = []
    for (enc, k, snr), cell in val.groupby(["encoder", "k", "snr_db"]):
        row = {"split": "val", "encoder": enc, "k": k, "snr_db": snr}
        for name, rec, m in [("plain", "plain", 1), ("plain_wide", "plain_wide", 1),
                             ("cvae_m1", "cvae", 1), ("cvae_m8", "cvae", 8),
                             ("cvae_fb_m1", "cvae_fb", 1), ("cvae_fb_m8", "cvae_fb", 8)]:
            sel = cell[(cell.receiver == rec) & (cell.m == m)].accuracy
            row[f"{name}_mean"], row[f"{name}_std"], row[f"{name}_n"] = sel.mean(), sel.std(ddof=1), len(sel)
        bp = max(("plain", "plain_wide"), key=lambda n: row[f"{n}_mean"])
        bc = max(("cvae_m8", "cvae_fb_m8"), key=lambda n: row[f"{n}_mean"])
        d = row[f"{bc}_mean"] - row[f"{bp}_mean"]
        noise = np.hypot(row[f"{bc}_std"], row[f"{bp}_std"])
        row.update(best_plain=bp, best_cvae=bc, best_cvae_minus_best_plain=d,
                   verdict=("cvae_better" if d > max(TOL, 2 * noise) else
                            "plain_better" if -d > max(TOL, 2 * noise) else "no_clear_difference"))
        rows.append(row)
    out = pd.DataFrame(rows).sort_values(["encoder", "k", "snr_db"])
    out.round(6).to_csv(OUT / "ablation_summary.csv", index=False)
    print(out.verdict.value_counts().to_string())
    print(out.groupby("encoder").best_cvae_minus_best_plain.agg(["min", "max"]).round(4))


if __name__ == "__main__":
    main()
