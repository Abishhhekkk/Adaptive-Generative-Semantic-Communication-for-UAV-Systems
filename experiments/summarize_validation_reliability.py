"""Summarize selective reliability from validation-only controller outputs.

Reads the end-to-end tau sweep and per-image rows produced by
`evaluate_adaptive_validation.py`. It does not load data or model artifacts and
never opens CIFAR-10's test partition.

Acceptance is semantic acceptance (1 - fallback rate). ECE is computed among
semantic predictions accepted by the supplied tuned controller table.
"""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path


def condition_key(row):
    capacity = (row.get("receiver_capacity") or "unspecified").strip()
    return (float(row["snr_db"]), row["load"], row["priority"], capacity)


def number(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return math.nan
    return result


def semantic_coverage(row):
    return 1.0 - number(row["fallback_rate"])


def expected_calibration_error(rows, bins=15):
    """Equal-width-bin ECE over accepted semantic predictions only."""
    if not rows:
        return math.nan, 0
    bucketed = [[] for _ in range(bins)]
    for confidence, correct in rows:
        confidence = min(1.0, max(0.0, confidence))
        index = min(int(confidence * bins), bins - 1)
        bucketed[index].append((confidence, correct))
    count = len(rows)
    ece = 0.0
    for bucket in bucketed:
        if bucket:
            mean_confidence = sum(item[0] for item in bucket) / len(bucket)
            mean_accuracy = sum(item[1] for item in bucket) / len(bucket)
            ece += len(bucket) / count * abs(mean_confidence - mean_accuracy)
    return ece, count


def read_rows(path):
    with Path(path).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"No rows to write to {path}")
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Summarize validation acceptance, risk-coverage, and ECE."
    )
    parser.add_argument(
        "--sweep", type=Path,
        default=Path("results/controller_tau_sweep_validation.csv"),
    )
    parser.add_argument(
        "--per-image", type=Path,
        default=Path("results/adaptive_validation_per_image.csv"),
    )
    parser.add_argument(
        "--summary", type=Path,
        default=Path("results/reliability_summary_validation.csv"),
    )
    parser.add_argument(
        "--risk-coverage", type=Path,
        default=Path("results/risk_coverage_validation.csv"),
    )
    parser.add_argument("--ece-bins", type=int, default=15)
    args = parser.parse_args()
    if args.ece_bins < 1:
        parser.error("--ece-bins must be at least 1")

    sweep_rows = read_rows(args.sweep)
    if not sweep_rows:
        raise ValueError(f"No tau sweep rows found in {args.sweep}")
    per_image_rows = read_rows(args.per_image)
    if not per_image_rows:
        raise ValueError(f"No per-image rows found in {args.per_image}")

    sweep_by_condition = defaultdict(list)
    for row in sweep_rows:
        sweep_by_condition[condition_key(row)].append(row)

    accepted_confidence_correct = defaultdict(list)
    ece_tau = {}
    for row in per_image_rows:
        key = condition_key(row)
        if int(row.get("semantic_packet_dropped", 0)):
            continue
        prediction = row.get("semantic_prediction", "")
        if not prediction or prediction == "REJECT":
            continue
        confidence = number(row.get("semantic_confidence"))
        if not math.isfinite(confidence):
            continue
        correct = int(prediction == row.get("true_class"))
        accepted_confidence_correct[key].append((confidence, correct))
        ece_tau[key] = row.get("tau", "")

    summary = []
    risk_curve = []
    for key in sorted(sweep_by_condition):
        rows = sweep_by_condition[key]
        valid = [
            row for row in rows
            if math.isfinite(number(row.get("validation_accuracy_when_accepted")))
            and math.isfinite(semantic_coverage(row))
        ]
        if not valid:
            raise ValueError(f"No valid tau results for condition {key}")

        no_reject = min(valid, key=lambda row: abs(number(row["tau"])))
        target_rows = {}
        for target in (0.80, 0.60):
            selected = min(
                valid,
                key=lambda row: (
                    abs(semantic_coverage(row) - target),
                    -number(row["validation_accuracy_when_accepted"]),
                    number(row["mean_bits_per_image"]),
                    number(row["tau"]),
                ),
            )
            target_rows[target] = selected

        ece, ece_count = expected_calibration_error(
            accepted_confidence_correct.get(key, []), args.ece_bins
        )
        snr_db, load, priority, receiver_capacity = key
        out = {
            "snr_db": snr_db,
            "receiver_capacity": receiver_capacity,
            "load": load,
            "priority": priority,
            "unthresholded_semantic_accuracy": no_reject[
                "validation_accuracy_when_accepted"
            ],
            "acceptance_target_80": 0.80,
            "tau_nearest_80": target_rows[0.80]["tau"],
            "actual_semantic_coverage_nearest_80": semantic_coverage(target_rows[0.80]),
            "accepted_accuracy_nearest_80": target_rows[0.80][
                "validation_accuracy_when_accepted"
            ],
            "selective_risk_nearest_80": 1.0 - number(
                target_rows[0.80]["validation_accuracy_when_accepted"]
            ),
            "acceptance_target_60": 0.60,
            "tau_nearest_60": target_rows[0.60]["tau"],
            "actual_semantic_coverage_nearest_60": semantic_coverage(target_rows[0.60]),
            "accepted_accuracy_nearest_60": target_rows[0.60][
                "validation_accuracy_when_accepted"
            ],
            "selective_risk_nearest_60": 1.0 - number(
                target_rows[0.60]["validation_accuracy_when_accepted"]
            ),
            "ece_accepted_at_table_tau": ece,
            "ece_accepted_images": ece_count,
            "ece_bins": args.ece_bins,
            "ece_scope": "accepted semantic predictions only",
            "split": "CIFAR-10 training-partition validation split",
        }
        summary.append(out)

        for row in rows:
            accepted_accuracy = number(row.get("validation_accuracy_when_accepted"))
            coverage = semantic_coverage(row)
            risk_curve.append({
                "snr_db": snr_db,
                "receiver_capacity": receiver_capacity,
                "load": load,
                "priority": priority,
                "tau": row["tau"],
                "semantic_coverage": coverage,
                "accepted_accuracy": accepted_accuracy,
                "selective_risk": (
                    1.0 - accepted_accuracy if math.isfinite(accepted_accuracy) else ""
                ),
                "fallback_rate": row["fallback_rate"],
                "mean_bits_per_image": row["mean_bits_per_image"],
                "images": row.get("images", ""),
                "split": "CIFAR-10 training-partition validation split",
            })

    write_rows(args.summary, summary)
    write_rows(args.risk_coverage, risk_curve)

    print("Validation reliability only; CIFAR-10 test partition was not opened.")
    print("SNR/capacity/load/priority | no-reject acc | 80% target: coverage/acc/risk | 60% target: coverage/acc/risk | accepted ECE")
    for row in summary:
        print(
            f"{float(row['snr_db']):>3g}/{row['receiver_capacity']}/{row['load']}/{row['priority']} | "
            f"{number(row['unthresholded_semantic_accuracy']):.1%} | "
            f"{number(row['actual_semantic_coverage_nearest_80']):.1%}/"
            f"{number(row['accepted_accuracy_nearest_80']):.1%}/"
            f"{number(row['selective_risk_nearest_80']):.1%} | "
            f"{number(row['actual_semantic_coverage_nearest_60']):.1%}/"
            f"{number(row['accepted_accuracy_nearest_60']):.1%}/"
            f"{number(row['selective_risk_nearest_60']):.1%} | "
            f"{number(row['ece_accepted_at_table_tau']):.4f} "
            f"(n={row['ece_accepted_images']})"
        )
    print("ECE is measured on accepted predictions under the tuned table threshold.")
    print(f"Reliability summary saved to {args.summary}")
    print(f"Risk-coverage points saved to {args.risk_coverage}")


if __name__ == "__main__":
    main()
