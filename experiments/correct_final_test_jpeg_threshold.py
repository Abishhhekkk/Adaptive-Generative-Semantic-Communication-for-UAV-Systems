"""Correct final-test CSVs using the documented JPEG threshold channel.

The original one-shot evaluator's JPEG helper did not apply the project's
hard-threshold erasure below 0 dB. This postprocessor repairs only derived CSV
metrics from the already-saved per-image test results. It does not load or
re-evaluate CIFAR-10 images, models, or the test partition.
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


def load_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        return reader.fieldnames, list(reader)


def atomic_write_csv(path, fieldnames, rows):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(
        description="Apply the documented JPEG below-0-dB erasure to saved test CSVs."
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/final_test_once")
    )
    args = parser.parse_args()

    output_dir = args.output_dir
    detail_path = output_dir / "adaptive_test_per_image.csv"
    summary_path = output_dir / "adaptive_test_summary.csv"
    metadata_path = output_dir / "run_metadata.json"
    for path in (detail_path, summary_path, metadata_path):
        if not path.is_file():
            parser.error(f"Required completed final-test output is missing: {path}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("status") != "completed":
        parser.error("The final-test run is not marked completed; do not postprocess partial output.")
    if metadata.get("jpeg_threshold_postprocessed"):
        parser.error("The documented JPEG threshold correction was already applied.")

    detail_fields, details = load_csv(detail_path)
    summary_fields, summaries = load_csv(summary_path)
    if not details or not summaries:
        parser.error("Final-test CSVs are empty.")
    required_detail = {
        "dataset", "snr_db", "load", "priority", "true_class", "fallback_used",
        "semantic_packet_dropped", "semantic_prediction", "adaptive_prediction",
        "adaptive_correct", "adaptive_covered", "adaptive_bits",
        "jpeg_q75_prediction", "jpeg_q75_correct", "jpeg_q75_covered",
        "jpeg_q75_bits",
    }
    if required_detail - set(detail_fields):
        parser.error(f"Per-image CSV missing columns: {sorted(required_detail - set(detail_fields))}")
    if not all(row.get("dataset") == "cifar10_test" for row in details):
        parser.error("Input per-image CSV is not the final CIFAR-10 test output.")

    groups = defaultdict(list)
    corrected_rows = 0
    for row in details:
        snr_db = float(row["snr_db"])
        if snr_db < 0.0:
            row["jpeg_q75_prediction"] = "REJECT"
            row["jpeg_q75_correct"] = "0"
            row["jpeg_q75_covered"] = "0"
            if int(row["fallback_used"]):
                row["adaptive_prediction"] = "REJECT"
                row["adaptive_correct"] = "0"
                row["adaptive_covered"] = "0"
            corrected_rows += 1
        key = (snr_db, row["load"], row["priority"])
        groups[key].append(row)

    if corrected_rows == 0:
        parser.error("No negative-SNR rows were found; no correction was applied.")

    summary_by_key = {
        (float(row["snr_db"]), row["load"], row["priority"]): row
        for row in summaries
    }
    if set(summary_by_key) != set(groups):
        parser.error("Summary conditions do not match per-image test conditions.")

    for key, rows in groups.items():
        summary = summary_by_key[key]
        count = len(rows)
        covered_rows = [row for row in rows if int(row["adaptive_covered"])]
        accepted_rows = [
            row for row in rows
            if not int(row["fallback_used"])
            and not int(row["semantic_packet_dropped"])
            and row["semantic_prediction"] != "REJECT"
        ]
        jpeg_covered_rows = [row for row in rows if int(row["jpeg_q75_covered"])]
        summary["adaptive_accuracy_rejects_wrong"] = (
            sum(int(row["adaptive_correct"]) for row in rows) / count
        )
        summary["adaptive_coverage"] = len(covered_rows) / count
        summary["adaptive_accuracy_when_accepted"] = (
            sum(
                int(row["semantic_prediction"] == row["true_class"])
                for row in accepted_rows
            ) / len(accepted_rows)
            if accepted_rows else "nan"
        )
        summary["semantic_acceptance_rate"] = len(accepted_rows) / count
        summary["fallback_rate"] = sum(int(row["fallback_used"]) for row in rows) / count
        summary["adaptive_mean_bits_per_image"] = (
            sum(int(row["adaptive_bits"]) for row in rows) / count
        )
        summary["jpeg_q75_accuracy_rejects_wrong"] = (
            sum(int(row["jpeg_q75_correct"]) for row in rows) / count
        )
        summary["jpeg_q75_coverage"] = len(jpeg_covered_rows) / count
        summary["jpeg_q75_mean_bits_per_image"] = (
            sum(int(row["jpeg_q75_bits"]) for row in rows) / count
        )

    atomic_write_csv(detail_path, detail_fields, details)
    atomic_write_csv(summary_path, summary_fields, summaries)
    metadata["jpeg_threshold_postprocessed"] = True
    metadata["jpeg_threshold_postprocessed_utc"] = datetime.now(timezone.utc).isoformat()
    metadata["postprocessing_note"] = (
        "Negative-SNR JPEG packets were marked erased per the documented hard-threshold "
        "channel. Derived CSVs were corrected without rereading test images or rerunning inference."
    )
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    print(
        f"Corrected {corrected_rows} saved per-image rows with SNR below 0 dB. "
        "No test images or models were reopened."
    )
    print(f"Updated summary: {summary_path}")
    print(f"Updated per-image rows: {detail_path}")
    print(f"Updated metadata: {metadata_path}")


if __name__ == "__main__":
    main()
