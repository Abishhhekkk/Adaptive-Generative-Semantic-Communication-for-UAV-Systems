"""Build a validation-selected controller table for configured receiver budgets.

The Pi encoder and semantic dimension are taken from the frozen validation
controller table. Receiver variants are selected from validation accuracy and
the measured Ubuntu/WSL runtime profile. These capacity settings are controlled
scenarios, not live measurements of a deployed ground station.
"""
import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from semantic_comm.controller import Decision, LookupController, validate_decision

CAPACITY_MODES = {
    "constrained": {
        "max_p95_latency_ms": 0.20,
        "max_incremental_peak_rss_mb": 10.0,
        "max_m": 1,
    },
    "roomy": {
        "max_p95_latency_ms": 0.30,
        "max_incremental_peak_rss_mb": 18.0,
        "max_m": 8,
    },
}
RECEIVER_CANDIDATES = ("plain", "plain_wide")


def read_rows(path):
    with Path(path).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def select_receiver(candidates, priority):
    if priority == "accuracy":
        # Prefer highest validation mean; break close ties using measured cost.
        return min(
            candidates,
            key=lambda item: (
                -item["accuracy"],
                item["median_ms"],
                item["p95_ms"],
                item["rss_mb"],
                item["receiver"],
            ),
        )
    # Latency priority selects the faster receiver, then the more accurate
    # option if runtime costs tie.
    return min(
        candidates,
        key=lambda item: (
            item["median_ms"],
            item["p95_ms"],
            item["rss_mb"],
            -item["accuracy"],
            item["receiver"],
        ),
    )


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
        "--accuracy-table", type=Path,
        default=ROOT / "results/receiver/accuracy_vs_m.csv",
    )
    parser.add_argument(
        "--tau-table", type=Path,
        default=ROOT / "results/receiver/tau_recommendations.csv",
    )
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "results/controller_table_capacity_candidate.csv",
    )
    args = parser.parse_args()

    source_rows = read_rows(args.source_table)
    profile_rows = read_rows(args.receiver_profile)
    accuracy_rows = read_rows(args.accuracy_table)
    tau_rows = read_rows(args.tau_table)
    if not source_rows or not profile_rows or not accuracy_rows or not tau_rows:
        raise SystemExit("Controller, profile, accuracy, and tau inputs must be non-empty")

    profiles = {}
    for row in profile_rows:
        key = (row["encoder"], row["receiver"], int(row["m"]))
        if key in profiles:
            raise SystemExit(f"Receiver profile has duplicate measurements for {key}")
        profiles[key] = row

    accuracies = {}
    for row in accuracy_rows:
        if row["receiver"] not in RECEIVER_CANDIDATES or row["m"] != "1":
            continue
        try:
            key = (
                row["encoder"], row["receiver"], int(row["k"]),
                float(row["snr_db"]), int(row["m"]),
            )
        except ValueError:
            continue
        if key in accuracies:
            raise SystemExit(f"Receiver accuracy table has duplicate measurements for {key}")
        accuracies[key] = row

    taus = {}
    for row in tau_rows:
        if row["receiver"] not in RECEIVER_CANDIDATES or row["m"] != "1":
            continue
        key = (
            row["encoder"], row["receiver"], int(row["k"]),
            float(row["snr_db"]), int(row["m"]),
        )
        if key in taus:
            raise SystemExit(f"Tau table has duplicate recommendations for {key}")
        taus[key] = row

    if len(source_rows) != 24:
        raise SystemExit(
            f"Expected 24 SNR/load/priority entries, found {len(source_rows)}"
        )

    output_rows = []
    table = {}
    decisions_by_mode = {}
    for capacity, budget in CAPACITY_MODES.items():
        decisions = {}
        for source in source_rows:
            encoder = source["encoder"]
            k = int(source["k"])
            snr_db = float(source["snr_db"])
            priority = source["priority"]
            source_m = int(source["m"])
            if source_m != 1:
                raise SystemExit(
                    f"Expected the validated m=1 base table; found m={source_m}"
                )

            feasible = []
            for receiver in RECEIVER_CANDIDATES:
                profile = profiles.get((encoder, receiver, 1))
                accuracy_row = accuracies.get((encoder, receiver, k, snr_db, 1))
                tau_row = taus.get((encoder, receiver, k, snr_db, 1))
                if profile is None or accuracy_row is None or tau_row is None:
                    continue
                p95_ms = float(profile["p95_latency_ms"])
                rss_mb = float(profile["incremental_peak_rss_after_load_mb"])
                if p95_ms > budget["max_p95_latency_ms"]:
                    continue
                if rss_mb > budget["max_incremental_peak_rss_mb"]:
                    continue
                tau_column = "tau_acc90" if priority == "accuracy" else "tau_cov80"
                tau = float(tau_row[tau_column])
                accuracy = float(accuracy_row["mean"])
                if not 0.0 <= tau <= 1.0:
                    raise SystemExit(f"Invalid calibrated {tau_column} for {encoder}/{receiver}")
                feasible.append({
                    "receiver": receiver,
                    "accuracy": accuracy,
                    "accuracy_n": int(float(accuracy_row["n"])),
                    "median_ms": float(profile["median_latency_ms"]),
                    "p95_ms": p95_ms,
                    "rss_mb": rss_mb,
                    "profile": profile,
                    "tau": tau,
                    "tau_rule": tau_column,
                })
            if not feasible:
                raise SystemExit(
                    f"No receiver fits {capacity} for {encoder}/k={k}/SNR={snr_db}"
                )

            chosen = select_receiver(feasible, priority)
            decision = Decision(
                encoder=encoder,
                k=k,
                m=1,
                tau=chosen["tau"],
                receiver=chosen["receiver"],
            )
            validate_decision(decision)
            base_key = (snr_db, source["load"], priority)
            key = (*base_key, capacity)
            if key in table:
                raise SystemExit(f"Duplicate controller condition: {key}")
            table[key] = decision
            decisions[base_key] = (decision.receiver, decision.m, decision.tau)

            output_rows.append({
                "snr_db": source["snr_db"],
                "load": source["load"],
                "priority": priority,
                "receiver_capacity": capacity,
                "encoder": encoder,
                "k": k,
                "receiver": decision.receiver,
                "m": decision.m,
                "tau": round(decision.tau, 6),
                "validation_receiver_accuracy": round(chosen["accuracy"], 6),
                "validation_accuracy_sample_count": chosen["accuracy_n"],
                "bits_per_image": 8 * k,
                "tau_selection_rule": chosen["tau_rule"],
                "receiver_selection_rule": (
                    "highest validation mean; measured runtime breaks ties"
                    if priority == "accuracy"
                    else "lowest measured median latency; validation accuracy breaks ties"
                ),
                "m_selection_rule": (
                    "m=1: plain receivers are deterministic; receiver ablation found "
                    "no clear cVAE gain"
                ),
                "capacity_max_p95_latency_ms": budget["max_p95_latency_ms"],
                "capacity_max_incremental_peak_rss_mb": (
                    budget["max_incremental_peak_rss_mb"]
                ),
                "capacity_max_m": budget["max_m"],
                "profile_median_latency_ms": round(chosen["median_ms"], 6),
                "profile_p95_latency_ms": round(chosen["p95_ms"], 6),
                "profile_incremental_peak_rss_mb": round(chosen["rss_mb"], 3),
                "profile_host": chosen["profile"]["host"],
                "profile_platform": chosen["profile"]["platform"],
                "capacity_basis": "configured budget over Ubuntu/WSL reference profile",
            })
        decisions_by_mode[capacity] = decisions

    keys = decisions_by_mode["constrained"].keys()
    changed = sum(
        decisions_by_mode["constrained"][key]
        != decisions_by_mode["roomy"][key]
        for key in keys
    )
    controller = LookupController(table)
    for key, expected in table.items():
        if controller.select(*key[:3], receiver_capacity=key[3]) != expected:
            raise SystemExit(f"Capacity lookup failed for {key}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=output_rows[0].keys())
        writer.writeheader()
        writer.writerows(output_rows)

    print(f"Wrote {len(output_rows)} validation-selected rows across two capacity scenarios.")
    print(f"Receiver decisions changed between constrained and roomy: {changed}/24 conditions.")
    print("Pi encoder E and semantic budget k remain the validated base-table choices.")
    print("The receiver is selected per capacity; m remains 1 because extra inference showed no clear gain.")
    print("Capacity modes are configured scenarios based on Ubuntu/WSL reference measurements, not live station sensing.")


if __name__ == "__main__":
    main()
