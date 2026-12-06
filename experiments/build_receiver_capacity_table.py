"""Build validation-only controller tables using Sanjay's fresh handoff.

The old accuracy_vs_m.csv was test-split data. This builder requires an
explicit split=val column in every receiver selection, k, accuracy, and tau
source before it writes either the base or capacity-aware table.
Pi load and receiver capacity remain configured scenarios, not live sensing.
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
RECEIVERS = ("plain", "plain_wide")
SNRS = (-5, 0, 5, 10, 15, 20)


def read_rows(path, name, require_validation=False):
    with Path(path).open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames:
            raise SystemExit(f"{name} has no header: {path}")
        rows = list(reader)
        if require_validation:
            if "split" not in reader.fieldnames:
                raise SystemExit(
                    f"{name} must contain an explicit split column; refusing "
                    "to use an unlabelled or historical table."
                )
            if any(row.get("split") != "val" for row in rows):
                raise SystemExit(
                    f"{name} contains non-validation rows; refusing to build "
                    "a controller from mixed splits."
                )
    if not rows:
        raise SystemExit(f"{name} is empty: {path}")
    return rows


def unique_map(rows, key_fn, name):
    result = {}
    for row in rows:
        key = key_fn(row)
        if key in result:
            raise SystemExit(f"{name} has duplicate row for {key}")
        result[key] = row
    return result


def write_rows(path, rows):
    if not rows:
        raise SystemExit(f"Refusing to write empty output: {path}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-table", type=Path,
        default=ROOT / "results/controller_table_tau_tuned_candidate.csv",
        help="Existing 24-condition table; retain only its encoder/load/priority inputs.",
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
        "--encoder-k-table", type=Path,
        default=ROOT / "results/receiver/encoder_k_recommendation.csv",
    )
    parser.add_argument(
        "--receiver-choice-table", type=Path,
        default=ROOT / "results/receiver/receiver_choice_validation.csv",
    )
    parser.add_argument(
        "--tau-table", type=Path,
        default=ROOT / "results/receiver/tau_recommendations.csv",
    )
    parser.add_argument(
        "--base-output", type=Path,
        default=ROOT / "results/controller_table_tau_tuned_candidate.csv",
    )
    parser.add_argument(
        "--calibrated-output", type=Path,
        default=ROOT / "results/controller_table_calibrated_candidate.csv",
    )
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "results/controller_table_capacity_candidate.csv",
    )
    args = parser.parse_args()

    sources = read_rows(args.source_table, "source controller table")
    profiles = read_rows(args.receiver_profile, "receiver runtime profile")
    accuracy_rows = read_rows(args.accuracy_table, "accuracy_vs_m", True)
    k_rows = read_rows(args.encoder_k_table, "encoder_k_recommendation", True)
    choice_rows = read_rows(args.receiver_choice_table, "receiver_choice_validation", True)
    tau_rows = read_rows(args.tau_table, "tau_recommendations", True)

    if len(sources) != 24:
        raise SystemExit(f"Expected 24 source operating conditions, found {len(sources)}")
    source_keys = [
        (float(row["snr_db"]), row["load"], row["priority"])
        for row in sources
    ]
    if len(set(source_keys)) != 24:
        raise SystemExit("Source table must contain each SNR/load/priority condition once")
    if set(float(row["snr_db"]) for row in sources) != set(SNRS):
        raise SystemExit("Source table SNR grid does not match the validated SNR grid")

    k_map = unique_map(
        [row for row in k_rows if row["receiver"] == "plain"],
        lambda row: (row["encoder"], float(row["snr_db"])),
        "plain receiver k recommendations",
    )
    choice_map = unique_map(
        choice_rows,
        lambda row: (row["encoder"], int(row["k"]), float(row["snr_db"])),
        "receiver-choice validation table",
    )
    accuracy_map = unique_map(
        [
            row for row in accuracy_rows
            if row["receiver"] in RECEIVERS
            and row["k"] in {"16", "32", "48", "64"}
            and int(row["m"]) == 1
        ],
        lambda row: (
            row["encoder"], row["receiver"], int(row["k"]),
            float(row["snr_db"]), int(row["m"]),
        ),
        "m=1 validation accuracy table",
    )
    tau_map = unique_map(
        [
            row for row in tau_rows
            if row["receiver"] in RECEIVERS
            and row["k"] in {"16", "32", "48", "64"}
            and int(row["m"]) == 1
        ],
        lambda row: (
            row["encoder"], row["receiver"], int(row["k"]),
            float(row["snr_db"]), int(row["m"]),
        ),
        "m=1 validation tau table",
    )
    profile_map = unique_map(
        [
            row for row in profiles
            if row["receiver"] in RECEIVERS and int(row["m"]) == 1
        ],
        lambda row: (row["encoder"], row["receiver"], int(row["m"])),
        "m=1 receiver runtime profile",
    )

    def make_row(source, receiver, capacity=None):
        encoder = source["encoder"]
        snr_db = float(source["snr_db"])
        k = int(k_map[(encoder, snr_db)]["recommended_k"])
        choice = choice_map[(encoder, k, snr_db)]
        if int(choice["recommended_m"]) != 1:
            raise SystemExit(
                f"Receiver validation no longer recommends m=1 for "
                f"{encoder}/k={k}/SNR={snr_db}; review the policy."
            )
        accuracy_row = accuracy_map.get((encoder, receiver, k, snr_db, 1))
        tau_row = tau_map.get((encoder, receiver, k, snr_db, 1))
        profile = profile_map.get((encoder, receiver, 1))
        if accuracy_row is None or tau_row is None or profile is None:
            raise SystemExit(
                f"Missing validation accuracy, tau, or measured profile for "
                f"{encoder}/{receiver}/k={k}/SNR={snr_db}"
            )
        tau_column = "tau_acc90" if source["priority"] == "accuracy" else "tau_cov80"
        tau = float(tau_row[tau_column])
        if not 0.0 <= tau <= 1.0:
            raise SystemExit(f"Invalid {tau_column} for {encoder}/{receiver}/k={k}")
        budget = CAPACITY_MODES.get(capacity) if capacity else None
        return {
            "snr_db": snr_db,
            "load": source["load"],
            "priority": source["priority"],
            "receiver_capacity": capacity or "",
            "encoder": encoder,
            "k": k,
            "receiver": receiver,
            "m": 1,
            "tau": round(tau, 6),
            "validation_receiver_accuracy": round(float(accuracy_row["mean"]), 6),
            "validation_seed_count": int(float(accuracy_row["n"])),
            "bits_per_image": 8 * k,
            "tau_selection_rule": tau_column,
            "encoder_k_rule": k_map[(encoder, snr_db)]["rule"],
            "receiver_selection_rule": (
                f"validation choice recommends {choice['recommended_receiver']} "
                f"(m=1); configured capacity must also fit"
                if source["priority"] == "accuracy"
                else "latency priority uses the deterministic plain receiver"
            ),
            "m_selection_rule": (
                "m=1: deterministic plain receiver; validation found no consistent "
                "cVAE gain from additional samples"
            ),
            "capacity_max_p95_latency_ms": (
                budget["max_p95_latency_ms"] if budget else ""
            ),
            "capacity_max_incremental_peak_rss_mb": (
                budget["max_incremental_peak_rss_mb"] if budget else ""
            ),
            "capacity_max_m": budget["max_m"] if budget else "",
            "profile_median_latency_ms": round(float(profile["median_latency_ms"]), 6),
            "profile_p95_latency_ms": round(float(profile["p95_latency_ms"]), 6),
            "profile_incremental_peak_rss_mb": round(
                float(profile["incremental_peak_rss_after_load_mb"]), 3
            ),
            "profile_host": profile["host"],
            "profile_platform": profile["platform"],
            "capacity_basis": (
                "configured budget over Ubuntu/WSL CPU reference profile; "
                "not live ground-station sensing"
            ),
            "validation_data_split": "val",
        }

    base_rows = []
    capacity_rows = []
    base_decisions = {}
    capacity_decisions = {}
    for source in sources:
        encoder = source["encoder"]
        if encoder not in {"small", "full"}:
            raise SystemExit(f"Invalid source encoder {encoder!r}")
        snr_db = float(source["snr_db"])
        k = int(k_map[(encoder, snr_db)]["recommended_k"])
        choice = choice_map[(encoder, k, snr_db)]
        if int(choice["recommended_m"]) != 1:
            raise SystemExit("m is not 1 in the validated receiver-choice table")
        preferred = (
            choice["recommended_receiver"]
            if source["priority"] == "accuracy"
            else "plain"
        )
        if preferred not in RECEIVERS:
            raise SystemExit(f"Unsupported recommended receiver: {preferred}")
        base = make_row(source, preferred)
        base_rows.append({
            "snr_db": base["snr_db"],
            "load": base["load"],
            "priority": base["priority"],
            "encoder": base["encoder"],
            "k": base["k"],
            "receiver": base["receiver"],
            "m": base["m"],
            "tau": base["tau"],
            "validation_accuracy": base["validation_receiver_accuracy"],
            "bits_per_image": base["bits_per_image"],
            "tau_selection_rule": base["tau_selection_rule"],
        })
        base_key = (snr_db, source["load"], source["priority"])
        base_decisions[base_key] = Decision(
            base["encoder"], base["k"], base["m"], base["tau"], base["receiver"]
        )

        for capacity, limits in CAPACITY_MODES.items():
            feasible = []
            for receiver in RECEIVERS:
                profile = profile_map.get((encoder, receiver, 1))
                if profile is None:
                    continue
                p95 = float(profile["p95_latency_ms"])
                rss = float(profile["incremental_peak_rss_after_load_mb"])
                if (
                    p95 <= limits["max_p95_latency_ms"]
                    and rss <= limits["max_incremental_peak_rss_mb"]
                ):
                    feasible.append(receiver)
            if preferred in feasible:
                selected = preferred
            elif "plain" in feasible:
                selected = "plain"
            elif feasible:
                selected = min(
                    feasible,
                    key=lambda name: float(
                        profile_map[(encoder, name, 1)]["median_latency_ms"]
                    ),
                )
            else:
                raise SystemExit(
                    f"No receiver fits {capacity} for {encoder}/k={k}/SNR={snr_db}"
                )
            row = make_row(source, selected, capacity)
            if (
                row["profile_p95_latency_ms"] > limits["max_p95_latency_ms"]
                or row["profile_incremental_peak_rss_mb"]
                > limits["max_incremental_peak_rss_mb"]
                or row["m"] > limits["max_m"]
            ):
                raise SystemExit(f"Capacity constraint violated for {capacity}/{base_key}")
            capacity_rows.append(row)
            capacity_decisions[(*base_key, capacity)] = Decision(
                row["encoder"], row["k"], row["m"], row["tau"], row["receiver"]
            )

    if len(base_rows) != 24 or len(capacity_rows) != 48:
        raise SystemExit("Expected a 24-row base and 48-row capacity table")
    base_controller = LookupController(base_decisions)
    capacity_controller = LookupController(capacity_decisions)
    for key, decision in base_decisions.items():
        if base_controller.select(*key) != decision:
            raise SystemExit(f"Base controller lookup failed for {key}")
    for key, decision in capacity_decisions.items():
        if capacity_controller.select(*key[:3], receiver_capacity=key[3]) != decision:
            raise SystemExit(f"Capacity controller lookup failed for {key}")

    write_rows(args.base_output, base_rows)
    write_rows(args.calibrated_output, base_rows)
    write_rows(args.output, capacity_rows)
    print("Rebuilt tables from split=val receiver evidence only.")
    print(f"Base table: {len(base_rows)} rows; capacity table: {len(capacity_rows)} rows.")
    print("m=1 throughout; cVAE is excluded; SNR/loads/capacity remain configured scenarios.")
    print(f"Base: {args.base_output}")
    print(f"Calibrated: {args.calibrated_output}")
    print(f"Capacity: {args.output}")


if __name__ == "__main__":
    main()
