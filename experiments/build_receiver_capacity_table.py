"""Build a receiver-capacity-aware candidate table from validation artifacts.

Capacity modes are configured scenario budgets based on the committed Ubuntu/WSL
receiver profile. They are not estimates of a physical ground station and are
not live measurements. The current validation-selected decisions are checked
against each mode; no CIFAR-10 test data is read.
"""
import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from semantic_comm.controller import Decision, LookupController, validate_decision

ROOT = Path(__file__).resolve().parents[1]

CAPACITY_MODES = {
    "constrained": {
        "max_p95_latency_ms": 0.20,
        "max_incremental_peak_rss_mb": 12.0,
        "max_m": 1,
    },
    "roomy": {
        "max_p95_latency_ms": 0.30,
        "max_incremental_peak_rss_mb": 18.0,
        "max_m": 8,
    },
}


def read_rows(path):
    with Path(path).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-table", type=Path,
        default=ROOT / "results/controller_table_tau_tuned_candidate.csv",
    )
    parser.add_argument(
        "--receiver-profile", type=Path,
        default=ROOT / "results/receiver/receiver_runtime_profile.csv",
    )
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "results/controller_table_capacity_candidate.csv",
    )
    args = parser.parse_args()

    source_rows = read_rows(args.source_table)
    profile_rows = read_rows(args.receiver_profile)
    if not source_rows or not profile_rows:
        raise SystemExit("Source controller table and receiver profile must be non-empty")

    profiles = {}
    for row in profile_rows:
        key = (row["encoder"], row["receiver"], int(row["m"]))
        if key in profiles:
            raise SystemExit(f"Receiver profile has duplicate measurements for {key}")
        profiles[key] = row

    output_rows = []
    decisions_by_mode = {}
    controller_table = {}
    for capacity, budget in CAPACITY_MODES.items():
        mode_decisions = {}
        for row in source_rows:
            key = (row["encoder"], row["receiver"], int(row["m"]))
            if key not in profiles:
                raise SystemExit(f"Missing receiver runtime profile for {key}")
            profile = profiles[key]
            p95_ms = float(profile["p95_latency_ms"])
            extra_rss_mb = float(profile["incremental_peak_rss_after_load_mb"])
            m = int(row["m"])
            if m > budget["max_m"]:
                raise SystemExit(
                    f"{capacity} budget rejects {key}: m={m} > max_m={budget['max_m']}"
                )
            if p95_ms > budget["max_p95_latency_ms"]:
                raise SystemExit(
                    f"{capacity} budget rejects {key}: p95={p95_ms:.4f} ms"
                )
            if extra_rss_mb > budget["max_incremental_peak_rss_mb"]:
                raise SystemExit(
                    f"{capacity} budget rejects {key}: incremental peak RSS="
                    f"{extra_rss_mb:.2f} MB"
                )

            condition = (float(row["snr_db"]), row["load"], row["priority"])
            mode_decisions[condition] = key + (int(row["k"]), float(row["tau"]))
            lookup_key = (*condition, capacity)
            decision = Decision(
                encoder=row["encoder"],
                k=int(row["k"]),
                m=m,
                tau=float(row["tau"]),
                receiver=row["receiver"],
            )
            validate_decision(decision)
            controller_table[lookup_key] = decision
            output_rows.append({
                **row,
                "receiver_capacity": capacity,
                "capacity_max_p95_latency_ms": budget["max_p95_latency_ms"],
                "capacity_max_incremental_peak_rss_mb": (
                    budget["max_incremental_peak_rss_mb"]
                ),
                "capacity_max_m": budget["max_m"],
                "profile_p95_latency_ms": p95_ms,
                "profile_incremental_peak_rss_mb": extra_rss_mb,
                "profile_host": profile["host"],
                "profile_platform": profile["platform"],
                "capacity_basis": "configured budget over Ubuntu/WSL reference profile",
            })
        decisions_by_mode[capacity] = mode_decisions

    if len(source_rows) != 24:
        raise SystemExit(
            f"Expected 24 SNR/load/priority entries, found {len(source_rows)}"
        )
    changed = sum(
        decisions_by_mode["constrained"][key] != decisions_by_mode["roomy"][key]
        for key in decisions_by_mode["constrained"]
    )
    controller = LookupController(controller_table)
    for key, decision in controller_table.items():
        assert controller.select(*key[:3], receiver_capacity=key[3]) == decision

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=output_rows[0].keys())
        writer.writeheader()
        writer.writerows(output_rows)

    print(f"Wrote {len(output_rows)} rows across {len(CAPACITY_MODES)} capacity scenarios.")
    print(f"Validation-selected decisions changed across modes: {changed}/24 conditions.")
    print("Current rows remain m=1; the expanded budget does not force extra inference.")
    print("Capacity modes are configured scenarios based on WSL reference timings/RSS, not live station capacity.")


if __name__ == "__main__":
    main()
