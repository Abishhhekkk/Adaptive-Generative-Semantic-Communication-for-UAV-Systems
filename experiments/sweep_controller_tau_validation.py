"""Sweep end-to-end confidence thresholds on the CIFAR-10 validation split.

For each current controller row, this measures final accuracy, coverage,
fallback rate, and bits after the JPEG fallback. It tunes tau on validation
only; the test partition is not opened.
"""
import argparse
import csv
import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import evaluate_adaptive_validation as V  # noqa: E402


def jpeg_prediction(image, quality, snr_db):
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="JPEG", quality=quality)
    payload = buffer.getvalue()
    if snr_db < 0.0:
        return -1, len(payload)

    decoded = np.asarray(Image.open(io.BytesIO(payload)).convert("RGB"))
    latent = V.encode(decoded, "full")
    probabilities, _ = V.load_receiver("plain", "full").predict(
        latent, m=1, seed=0, snr_db=snr_db
    )
    return int(probabilities[0].argmax()), len(payload)


def summarize(predictions, confidences, dropped, fallback_preds, jpeg_bytes,
              decision, tau, snr_db, labels):
    count = len(labels)
    correct = covered = accepted_count = fallback_count = bits_total = 0
    accepted_correct = 0
    for i, label in enumerate(labels):
        accepted = not dropped[i] and confidences[i] >= tau
        if accepted:
            prediction = predictions[i]
            accepted_count += 1
        else:
            prediction = fallback_preds[i]
            fallback_count += 1
        is_correct = int(prediction == label)
        is_covered = int(prediction >= 0)
        correct += is_correct
        covered += is_covered
        accepted_correct += int(accepted and is_correct)
        # m controls receiver computation; only k 8-bit symbols are transmitted.
        bits_total += decision.k * 8
        if not accepted:
            bits_total += jpeg_bytes[i] * 8

    return {
        "validation_accuracy_rejects_wrong": correct / count,
        "validation_coverage": covered / count,
        "validation_accuracy_when_accepted": (
            accepted_correct / accepted_count if accepted_count else float("nan")
        ),
        "fallback_rate": fallback_count / count,
        "mean_bits_per_image": bits_total / count,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Tune controller confidence thresholds on validation data only."
    )
    parser.add_argument(
        "--table", type=Path,
        default=ROOT / "results/controller_table_calibrated_candidate.csv",
    )
    parser.add_argument("--per-class", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--validation-size", type=int, default=5000)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--packet-loss", type=float, default=0.0)
    parser.add_argument("--jpeg-quality", type=int, default=75)
    parser.add_argument("--tau-step", type=float, default=0.02)
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "results/controller_tau_sweep_validation.csv",
        help="CSV destination; choose a separate path for each channel scenario",
    )
    args = parser.parse_args()

    if args.per_class < 1:
        parser.error("--per-class must be at least 1")
    if args.validation_size < args.per_class * len(V.CLASSES):
        parser.error("--validation-size is too small for the requested balanced sample")
    if not 0.0 <= args.packet_loss <= 1.0:
        parser.error("--packet-loss must be between 0 and 1")
    if not 1 <= args.jpeg_quality <= 100:
        parser.error("--jpeg-quality must be between 1 and 100")
    if not 0.0 < args.tau_step <= 1.0:
        parser.error("--tau-step must be in (0, 1]")

    entries = V.read_controller_table(args.table)
    images = V.validation_images(
        args.data_dir, args.per_class, args.split_seed, args.validation_size
    )
    labels = [label for _, _, label in images]
    tau_grid = set(np.round(np.arange(0.0, 1.0 + args.tau_step / 2, args.tau_step), 8))
    rows = []
    printed = []
    latent_cache = {}
    jpeg_cache = {}
    base_tau_grid = set(np.round(np.arange(0.0, 1.0 + args.tau_step / 2, args.tau_step), 8))

    for condition, decision in entries:
        snr_db, load, priority = condition[:3]
        receiver_capacity = condition[3] if len(condition) == 4 else "unspecified"
        predictions = []
        confidences = []
        dropped_flags = []
        fallback_preds = []
        jpeg_sizes = []

        for index, image, _ in images:
            image_seed = args.seed + index
            latent_key = (index, decision.encoder)
            if latent_key not in latent_cache:
                latent_cache[latent_key] = V.encode(image, decision.encoder)
            transmitted = V.prepare_transmission(
                latent_cache[latent_key], decision.k, snr_db, image_seed
            )
            received, dropped = V.packet_loss(
                transmitted, args.packet_loss, np.random.default_rng(image_seed)
            )

            if dropped:
                prediction, confidence = -1, 0.0
            else:
                probabilities, conf = V.load_receiver(
                    decision.receiver, decision.encoder
                ).predict(
                    received, m=decision.m, seed=image_seed, snr_db=snr_db
                )
                prediction = int(probabilities[0].argmax())
                confidence = float(conf[0])

            jpeg_key = (index, snr_db)
            if jpeg_key not in jpeg_cache:
                jpeg_cache[jpeg_key] = jpeg_prediction(image, args.jpeg_quality, snr_db)
            fallback, size = jpeg_cache[jpeg_key]
            predictions.append(prediction)
            confidences.append(confidence)
            dropped_flags.append(dropped)
            fallback_preds.append(fallback)
            jpeg_sizes.append(size)

        tau_grid = set(base_tau_grid)
        tau_grid.add(round(float(decision.tau), 8))
        condition_rows = []
        for tau in sorted(tau_grid):
            metrics = summarize(
                predictions, confidences, dropped_flags, fallback_preds,
                jpeg_sizes, decision, tau, snr_db, labels,
            )
            row = {
                "snr_db": snr_db,
                "load": load,
                "priority": priority,
                "receiver_capacity": receiver_capacity,
                "encoder": decision.encoder,
                "receiver": decision.receiver,
                "k": decision.k,
                "m": decision.m,
                "tau": tau,
                "is_current_tau": int(abs(tau - decision.tau) < 1e-7),
                "images": len(images),
                **metrics,
                "split": "CIFAR-10 training-partition validation split",
                "channel_note": "JPEG fallback uses hard-threshold approximation, not LDPC",
            }
            condition_rows.append(row)
            rows.append(row)

        best = max(
            condition_rows,
            key=lambda row: (
                row["validation_accuracy_rejects_wrong"],
                -row["mean_bits_per_image"],
                -row["tau"],
            ),
        )
        current = next(row for row in condition_rows if row["is_current_tau"])
        printed.append(
            (snr_db, load, priority, receiver_capacity, current, best)
        )

    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(
        f"Validation only: {len(images)} balanced images; "
        f"{len(entries)} controller conditions."
    )
    print("SNR/capacity/load/priority | current tau: accuracy/bits | best accuracy tau: accuracy/bits")
    for snr_db, load, priority, receiver_capacity, current, best in printed:
        print(
            f"{snr_db:>3g}/{receiver_capacity}/{load}/{priority} | "
            f"tau={current['tau']:.3f}: "
            f"{current['validation_accuracy_rejects_wrong']:.1%}/"
            f"{current['mean_bits_per_image']:.0f} | "
            f"tau={best['tau']:.3f}: "
            f"{best['validation_accuracy_rejects_wrong']:.1%}/"
            f"{best['mean_bits_per_image']:.0f}"
        )
    print("Best tau maximizes validation accuracy; ties prefer fewer bits.")
    print(f"Tau sweep saved to {output}")


if __name__ == "__main__":
    main()
