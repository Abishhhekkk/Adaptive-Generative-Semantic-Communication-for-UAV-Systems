"""Evaluate a strict per-image, bit-budget-capped JPEG validation baseline.

The input is the per-image policy comparison CSV. For each semantic policy
sample, it gives JPEG exactly that sample's observed payload-bit budget. The
script chooses the highest JPEG quality from 1..100 whose actual encoded payload
fits the budget. If even quality 1 does not fit, it records no feasible JPEG
transmission rather than calling an over-budget point "matched."

This remains the project's simulated hard-threshold JPEG channel, not LDPC.
Only the CIFAR-10 training-partition validation split is loaded.
"""
import argparse
import csv
import io
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import evaluate_adaptive_validation as V  # noqa: E402


POLICIES = {
    "adaptive_controller",
    "fixed_full_k64",
    "fixed_small_k16",
    "simple_threshold",
}


def jpeg_payload(image, quality):
    buffer = io.BytesIO()
    Image.fromarray(np.asarray(image, dtype=np.uint8)).save(
        buffer, format="JPEG", quality=quality
    )
    return buffer.getvalue()


def read_comparison(path):
    with Path(path).open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"No per-image policy rows found in {path}")
    required = {
        "dataset_index", "snr_db", "load", "priority", "policy",
        "true_class", "bits",
    }
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
    return rows


def main():
    parser = argparse.ArgumentParser(
        description="Compare JPEG under the exact per-image semantic payload budget."
    )
    parser.add_argument(
        "--policy-rows", type=Path,
        default=Path("results/policy_comparison_validation_per_image.csv"),
    )
    parser.add_argument("--per-class", type=int, default=100)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--validation-size", type=int, default=5000)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--summary", type=Path,
        default=Path("results/jpeg_bit_budget_validation_summary.csv"),
    )
    parser.add_argument(
        "--details", type=Path,
        default=Path("results/jpeg_bit_budget_validation_per_image.csv"),
    )
    args = parser.parse_args()

    if args.per_class < 1:
        parser.error("--per-class must be at least 1")
    if args.validation_size < args.per_class * len(V.CLASSES):
        parser.error("--validation-size is too small for the requested balanced sample")

    source_rows = read_comparison(args.policy_rows)
    validation = V.validation_images(
        args.data_dir, args.per_class, args.split_seed, args.validation_size
    )
    image_by_index = {index: (image, label) for index, image, label in validation}

    source_rows = [row for row in source_rows if row["policy"] in POLICIES]
    if not source_rows:
        raise ValueError(
            f"No supported policy rows found in {args.policy_rows}; "
            f"expected one of {sorted(POLICIES)}"
        )

    receiver = V.load_receiver("plain", "full")
    size_cache = {}
    quality_cache = {}
    prediction_cache = {}
    groups = defaultdict(list)
    detail_rows = []

    for row in source_rows:
        index = int(row["dataset_index"])
        if index not in image_by_index:
            raise ValueError(
                f"Image index {index} is not in the requested validation sample. "
                "Use the same per-class count and split settings as the policy comparison."
            )
        image, label = image_by_index[index]
        if V.CLASSES[label] != row["true_class"]:
            raise ValueError(f"Label mismatch for CIFAR-10 training image index {index}")

        budget_bits = int(float(row["bits"]))
        fit_key = (index, budget_bits)
        if fit_key not in quality_cache:
            selected_quality = None
            selected_payload = None
            for quality in range(1, 101):
                payload = jpeg_payload(image, quality)
                size_cache[(index, quality)] = len(payload) * 8
                if len(payload) * 8 <= budget_bits:
                    selected_quality = quality
                    selected_payload = payload
            quality_cache[fit_key] = (selected_quality, selected_payload)

        quality, payload = quality_cache[fit_key]
        if quality is None:
            sent_bits = 0
            prediction = -1
            channel_dropped = 0
        else:
            sent_bits = len(payload) * 8
            channel_dropped = int(float(row["snr_db"]) < 0.0)
            cache_key = (index, quality)
            if cache_key not in prediction_cache:
                decoded = np.asarray(
                    Image.open(io.BytesIO(payload)).convert("RGB")
                )
                latent = V.encode(decoded, "full")
                probabilities, _ = receiver.predict(
                    latent, m=1, seed=0, snr_db=10.0
                )
                prediction_cache[cache_key] = int(probabilities[0].argmax())
            prediction = -1 if channel_dropped else prediction_cache[cache_key]

        correct = int(prediction == label)
        covered = int(prediction >= 0)
        condition = (
            float(row["snr_db"]), row["load"], row["priority"], row["policy"]
        )
        groups[condition].append({
            "budget_bits": budget_bits,
            "sent_bits": sent_bits,
            "quality": quality,
            "correct": correct,
            "covered": covered,
            "feasible": int(quality is not None),
            "channel_dropped": channel_dropped,
        })
        detail_rows.append({
            "dataset": "cifar10_train_validation",
            "dataset_index": index,
            "snr_db": float(row["snr_db"]),
            "load": row["load"],
            "priority": row["priority"],
            "policy": row["policy"],
            "true_class": row["true_class"],
            "per_image_budget_bits": budget_bits,
            "jpeg_quality": quality if quality is not None else "NO_FEASIBLE_QUALITY",
            "jpeg_payload_bits": sent_bits,
            "budget_respected": int(sent_bits <= budget_bits),
            "jpeg_feasible": int(quality is not None),
            "packet_dropped_by_hard_threshold": channel_dropped,
            "prediction": V.CLASSES[prediction] if prediction >= 0 else "REJECT",
            "correct": correct,
            "covered": covered,
            "channel_note": "hard-threshold approximation below 0 dB; not LDPC",
        })

    summary_rows = []
    for condition in sorted(groups):
        snr_db, load, priority, policy = condition
        rows = groups[condition]
        count = len(rows)
        budget_total = sum(row["budget_bits"] for row in rows)
        sent_total = sum(row["sent_bits"] for row in rows)
        covered = sum(row["covered"] for row in rows)
        correct = sum(row["correct"] for row in rows)
        quality_values = [row["quality"] for row in rows if row["quality"] is not None]
        summary_rows.append({
            "snr_db": snr_db,
            "load": load,
            "priority": priority,
            "policy_budget_source": policy,
            "images": count,
            "mean_policy_budget_bits_per_image": budget_total / count,
            "mean_jpeg_bits_sent_per_image": sent_total / count,
            "mean_unused_budget_bits_per_image": (budget_total - sent_total) / count,
            "per_image_budget_violations": sum(
                row["sent_bits"] > row["budget_bits"] for row in rows
            ),
            "jpeg_feasible_rate": sum(row["feasible"] for row in rows) / count,
            "accuracy_rejects_wrong": correct / count,
            "coverage": covered / count,
            "accuracy_when_accepted": correct / covered if covered else float("nan"),
            "mean_quality_when_feasible": (
                sum(quality_values) / len(quality_values) if quality_values else ""
            ),
            "channel_note": "hard-threshold approximation below 0 dB; not LDPC; no FEC overhead",
            "budget_note": (
                "For each image, choose highest JPEG quality 1..100 whose payload "
                "does not exceed that policy's realized payload-bit budget; no fit means no send."
            ),
            "split": "CIFAR-10 training-partition validation split",
        })

    def write_csv(path, rows):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    write_csv(args.summary, summary_rows)
    write_csv(args.details, detail_rows)

    print(
        f"Validation only: strict per-image JPEG bit caps from "
        f"{len(summary_rows)} policy conditions."
    )
    print(
        "SNR/load/priority/policy | budget bits | JPEG bits sent | feasible | "
        "accuracy / coverage | budget violations"
    )
    for row in summary_rows:
        print(
            f"{float(row['snr_db']):>3g}/{row['load']}/{row['priority']}/"
            f"{row['policy_budget_source']} | "
            f"{row['mean_policy_budget_bits_per_image']:.0f} | "
            f"{row['mean_jpeg_bits_sent_per_image']:.0f} | "
            f"{row['jpeg_feasible_rate']:.1%} | "
            f"{row['accuracy_rejects_wrong']:.1%}/"
            f"{row['coverage']:.1%} | {row['per_image_budget_violations']}"
        )
    print(
        "No CIFAR-10 test data used. JPEG uses the documented hard-threshold "
        "approximation, not LDPC; infeasible per-image budgets send no packet."
    )
    print(f"Summary saved to {args.summary}")
    print(f"Per-image rows saved to {args.details}")


if __name__ == "__main__":
    main()
