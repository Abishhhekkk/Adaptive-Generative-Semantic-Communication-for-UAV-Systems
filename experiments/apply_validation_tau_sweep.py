"""Apply end-to-end validation tau selections to a new controller candidate.

Accuracy-priority rows select the tau with highest validation accuracy,
breaking ties by fewer bits and then lower tau. Latency-priority rows retain
their calibrated threshold at nonnegative SNR because this sweep does not
measure latency. Below 0 dB, all rows use the best validation tau because the
documented JPEG threshold channel erases every fallback packet. The original
candidate file is never overwritten.
"""
import argparse
import csv
from pathlib import Path


def key_for(row):
    return (float(row["snr_db"]), row["load"], row["priority"])


def main():
    parser = argparse.ArgumentParser(
        description="Build a new candidate table from validation tau-sweep results."
    )
    parser.add_argument(
        "--table", type=Path,
        default=Path("results/controller_table_calibrated_candidate.csv"),
    )
    parser.add_argument(
        "--sweep", type=Path,
        default=Path("results/controller_tau_sweep_validation.csv"),
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path("results/controller_table_tau_tuned_candidate.csv"),
    )
    args = parser.parse_args()

    with args.table.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        original_fields = reader.fieldnames
        table_rows = list(reader)
    if not original_fields or not table_rows:
        raise ValueError(f"No controller rows found in {args.table}")

    sweep_by_key = {}
    with args.sweep.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            sweep_by_key.setdefault(key_for(row), []).append(row)

    output_rows = []
    for row in table_rows:
        key = key_for(row)
        candidates = sweep_by_key.get(key, [])
        if not candidates:
            raise KeyError(f"No tau-sweep results for controller condition {key}")

        if row["priority"] == "accuracy" or float(row["snr_db"]) < 0.0:
            selected = min(
                candidates,
                key=lambda item: (
                    -float(item["validation_accuracy_rejects_wrong"]),
                    float(item["mean_bits_per_image"]),
                    float(item["tau"]),
                ),
            )
            rule = (
                "validation_max_accuracy_ties_lower_bits"
                if row["priority"] == "accuracy"
                else "validation_no_fallback_below_zero_db"
            )
        else:
            current_tau = float(row["tau"])
            selected = next(
                (
                    item for item in candidates
                    if int(item["is_current_tau"]) == 1
                    and abs(float(item["tau"]) - current_tau) < 1e-7
                ),
                None,
            )
            if selected is None:
                raise KeyError(
                    f"No current tau row found for latency condition {key}: {current_tau}"
                )
            rule = "retained_calibrated_tau_cov80"

        updated = dict(row)
        updated["tau"] = selected["tau"]
        updated["end_to_end_validation_accuracy"] = selected[
            "validation_accuracy_rejects_wrong"
        ]
        updated["end_to_end_validation_coverage"] = selected["validation_coverage"]
        updated["end_to_end_fallback_rate"] = selected["fallback_rate"]
        updated["end_to_end_mean_bits"] = selected["mean_bits_per_image"]
        updated["tau_selection_rule"] = rule
        output_rows.append(updated)

        print(
            f"{key}: tau {float(row['tau']):.3f} -> {float(selected['tau']):.3f}; "
            f"accuracy={float(selected['validation_accuracy_rejects_wrong']):.1%}, "
            f"mean_bits={float(selected['mean_bits_per_image']):.0f}, rule={rule}"
        )

    extra_fields = [
        "end_to_end_validation_accuracy",
        "end_to_end_validation_coverage",
        "end_to_end_fallback_rate",
        "end_to_end_mean_bits",
        "tau_selection_rule",
    ]
    fields = list(original_fields) + [
        field for field in extra_fields if field not in original_fields
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output_rows)

    print(
        "Accuracy-priority tau values were selected on validation data. "
        "Below 0 dB, tau was set from the validation sweep because JPEG fallback "
        "is erased by the documented threshold model. At nonnegative SNR, "
        "latency-priority tau values were retained because this sweep did not measure latency."
    )
    print(f"New candidate saved to {args.output}")


if __name__ == "__main__":
    main()
