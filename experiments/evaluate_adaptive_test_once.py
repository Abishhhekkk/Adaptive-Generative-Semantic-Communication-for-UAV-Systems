"""Run the frozen adaptive controller once on the CIFAR-10 test partition.

This script is intentionally separate from validation/tuning tools. It reads the
final validation-selected controller table, evaluates all 10,000 CIFAR-10 test
images for each table condition, compares against the fixed JPEG q75 reference,
and never changes the table or selects hyperparameters.
"""
import argparse
import csv
import hashlib
import io
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image
from torchvision.datasets import CIFAR10

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import evaluate_adaptive_validation as V  # noqa: E402


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def csv_write(path, rows):
    if not rows:
        raise ValueError(f"No rows to write to {path}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(
        description="One final, no-tuning evaluation on all CIFAR-10 test images."
    )
    parser.add_argument(
        "--table", type=Path,
        default=ROOT / "results/controller_table_tau_tuned_candidate.csv",
    )
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument(
        "--output-dir", type=Path,
        default=ROOT / "results/final_test_once",
    )
    parser.add_argument(
        "--confirm-final-test", action="store_true",
        help="Required acknowledgement that this consumes the held-out test set.",
    )
    args = parser.parse_args()

    if not args.confirm_final_test:
        parser.error(
            "This is the final held-out test run. Re-run with --confirm-final-test "
            "after confirming the validation-selected table is frozen."
        )
    table_path = args.table.resolve()
    if not table_path.is_file():
        parser.error(f"Frozen controller table not found: {table_path}")
    if table_path.name != "controller_table_tau_tuned_candidate.csv":
        parser.error(
            "Use the frozen validation-selected controller table "
            "controller_table_tau_tuned_candidate.csv."
        )
    output_dir = args.output_dir.resolve()
    summary_path = output_dir / "adaptive_test_summary.csv"
    detail_path = output_dir / "adaptive_test_per_image.csv"
    metadata_path = output_dir / "run_metadata.json"
    if summary_path.exists() or detail_path.exists() or metadata_path.exists():
        parser.error(
            f"Final-test outputs already exist in {output_dir}; refusing to overwrite "
            "or repeat the held-out evaluation."
        )

    with table_path.open(newline="", encoding="utf-8") as file:
        fields = set(csv.DictReader(file).fieldnames or ())
    required = {
        "snr_db", "load", "priority", "encoder", "receiver", "k", "m", "tau",
        "end_to_end_validation_accuracy", "tau_selection_rule",
    }
    missing = required - fields
    if missing:
        parser.error(
            "The table does not look like the finalized validation-tuned candidate; "
            f"missing columns: {sorted(missing)}"
        )

    entries = V.read_controller_table(table_path)
    if len(entries) != 24:
        parser.error(f"Expected 24 frozen controller conditions, found {len(entries)}")
    test_batch_path = args.data_dir / "cifar-10-batches-py" / "test_batch"
    if not test_batch_path.is_file():
        parser.error(
            f"CIFAR-10 test batch is not present at {test_batch_path}; "
            "correct --data-dir before starting the one-shot run."
        )

    # Fail before opening the held-out data if required model artifacts are missing.
    for _, decision in entries:
        for variant in {decision.encoder, "full"}:
            encoder_path = ROOT / "checkpoints/pi_export" / f"encoder_{variant}.onnx"
            if not encoder_path.is_file():
                parser.error(f"Required encoder model is missing: {encoder_path}")
        receiver_path = (
            ROOT / "checkpoints/receiver_export"
            / f"receiver_{decision.receiver}_{decision.encoder}.onnx"
        )
        if not receiver_path.is_file():
            parser.error(f"Required receiver model is missing: {receiver_path}")

    # Write the one-shot marker before opening the held-out test partition.
    # If the run is interrupted, this metadata prevents accidentally treating
    # a second pass as the original final evaluation.
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "status": "started",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "CIFAR-10 official test partition",
        "test_images": 10000,
        "controller_table": str(table_path),
        "controller_table_sha256": sha256_file(table_path),
        "controller_conditions": len(entries),
        "packet_loss_probability": 0.0,
        "jpeg_quality": 75,
        "channel_note": "JPEG hard-threshold approximation below 0 dB; not LDPC",
        "purpose": "final evaluation only; no tuning or model selection",
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )

    # This is the only test-set read in the script. It uses the official test
    # partition and does not create validation subsets or tune thresholds.
    test = CIFAR10(root=str(args.data_dir), train=False, download=False)
    images = test.data
    labels = np.asarray(test.targets, dtype=np.int64)
    if len(images) != 10000 or len(labels) != 10000:
        parser.error(
            f"Expected the complete 10,000-image CIFAR-10 test partition; "
            f"found {len(images)} images and {len(labels)} labels."
        )

    jpeg_payload_cache = {}
    jpeg_prediction_cache = {}
    latent_cache = {}
    semantic_cache = {}
    summary_rows = []
    detail_path.parent.mkdir(parents=True, exist_ok=True)
    detail_file = detail_path.open("w", newline="", encoding="utf-8")
    detail_writer = None

    for (snr_db, load, priority), decision in entries:
        adaptive_correct = adaptive_covered = fallback_count = 0
        accepted_correct = accepted_count = 0
        adaptive_bits_total = jpeg_correct = jpeg_covered = jpeg_bits_total = 0
        condition_details = []

        for index, (image, true_label_value) in enumerate(zip(images, labels)):
            true_label = int(true_label_value)
            image_seed = 42 + index
            semantic_key = (
                index, float(snr_db), decision.encoder, decision.receiver,
                decision.k, decision.m, round(float(decision.tau), 8),
            )

            if semantic_key not in semantic_cache:
                latent_key = (index, decision.encoder)
                if latent_key not in latent_cache:
                    latent_cache[latent_key] = V.encode(image, decision.encoder)
                transmitted = V.prepare_transmission(
                    latent_cache[latent_key], decision.k, snr_db, image_seed
                )
                received, packet_dropped = V.packet_loss(
                    transmitted, 0.0, np.random.default_rng(image_seed)
                )
                if packet_dropped:
                    semantic_prediction, confidence, accepted = -1, 0.0, False
                else:
                    probabilities, confidences = V.load_receiver(
                        decision.receiver, decision.encoder
                    ).predict(
                        received, m=decision.m, seed=image_seed, snr_db=snr_db
                    )
                    raw_prediction = int(probabilities[0].argmax())
                    confidence = float(confidences[0])
                    accepted = confidence >= decision.tau
                    semantic_prediction = raw_prediction if accepted else -1
                semantic_cache[semantic_key] = (
                    semantic_prediction, confidence, accepted, int(packet_dropped)
                )

            semantic_prediction, confidence, accepted, packet_dropped = (
                semantic_cache[semantic_key]
            )
            fallback = not accepted
            jpeg_key = (index, 75)
            if jpeg_key not in jpeg_payload_cache:
                buffer = io.BytesIO()
                Image.fromarray(np.asarray(image, dtype=np.uint8)).save(
                    buffer, format="JPEG", quality=75
                )
                jpeg_payload_cache[jpeg_key] = buffer.getvalue()
            jpeg_payload = jpeg_payload_cache[jpeg_key]
            jpeg_prediction_key = (index, float(snr_db))
            if jpeg_prediction_key not in jpeg_prediction_cache:
                jpeg_prediction_cache[jpeg_prediction_key] = (
                    -1 if float(snr_db) < 0.0
                    else V.predict_decoded_jpeg(image, jpeg_payload, snr_db)
                )
            jpeg_prediction = jpeg_prediction_cache[jpeg_prediction_key]

            final_prediction = jpeg_prediction if fallback else semantic_prediction
            # m controls receiver computation; only k 8-bit symbols are transmitted.
            adaptive_bits = decision.k * 8
            if fallback:
                adaptive_bits += len(jpeg_payload) * 8
                fallback_count += 1
            adaptive_is_correct = int(final_prediction == true_label)
            adaptive_is_covered = int(final_prediction >= 0)
            jpeg_is_correct = int(jpeg_prediction == true_label)
            jpeg_is_covered = int(jpeg_prediction >= 0)
            adaptive_correct += adaptive_is_correct
            adaptive_covered += adaptive_is_covered
            accepted_count += int(accepted)
            accepted_correct += int(accepted and semantic_prediction == true_label)
            adaptive_bits_total += adaptive_bits
            jpeg_correct += jpeg_is_correct
            jpeg_covered += jpeg_is_covered
            jpeg_bits_total += len(jpeg_payload) * 8

            condition_details.append({
                "dataset": "cifar10_test",
                "dataset_index": index,
                "snr_db": snr_db,
                "load": load,
                "priority": priority,
                "encoder": decision.encoder,
                "receiver": decision.receiver,
                "k": decision.k,
                "m": decision.m,
                "tau": decision.tau,
                "true_class": V.CLASSES[true_label],
                "semantic_prediction": (
                    V.CLASSES[semantic_prediction]
                    if semantic_prediction >= 0 else "REJECT"
                ),
                "semantic_confidence": round(confidence, 6),
                "semantic_packet_dropped": packet_dropped,
                "fallback_used": int(fallback),
                "adaptive_prediction": (
                    V.CLASSES[final_prediction]
                    if final_prediction >= 0 else "REJECT"
                ),
                "adaptive_correct": adaptive_is_correct,
                "adaptive_covered": adaptive_is_covered,
                "adaptive_bits": adaptive_bits,
                "jpeg_q75_prediction": (
                    V.CLASSES[jpeg_prediction]
                    if jpeg_prediction >= 0 else "REJECT"
                ),
                "jpeg_q75_correct": jpeg_is_correct,
                "jpeg_q75_covered": jpeg_is_covered,
                "jpeg_q75_bits": len(jpeg_payload) * 8,
            })

        if detail_writer is None:
            detail_writer = csv.DictWriter(
                detail_file, fieldnames=list(condition_details[0].keys())
            )
            detail_writer.writeheader()
        detail_writer.writerows(condition_details)
        detail_file.flush()

        count = len(images)
        summary_rows.append({
            "snr_db": snr_db,
            "load": load,
            "priority": priority,
            "encoder": decision.encoder,
            "receiver": decision.receiver,
            "k": decision.k,
            "m": decision.m,
            "tau": decision.tau,
            "images": count,
            "adaptive_accuracy_rejects_wrong": adaptive_correct / count,
            "adaptive_coverage": adaptive_covered / count,
            "adaptive_accuracy_when_accepted": (
                accepted_correct / accepted_count if accepted_count else float("nan")
            ),
            "semantic_acceptance_rate": accepted_count / count,
            "fallback_rate": fallback_count / count,
            "adaptive_mean_bits_per_image": adaptive_bits_total / count,
            "jpeg_q75_accuracy_rejects_wrong": jpeg_correct / count,
            "jpeg_q75_coverage": jpeg_covered / count,
            "jpeg_q75_mean_bits_per_image": jpeg_bits_total / count,
            "packet_loss_probability": 0.0,
            "split": "official CIFAR-10 test partition",
            "channel_note": "JPEG hard-threshold approximation below 0 dB; not LDPC",
        })
        print(
            f"{snr_db:>3g} dB/{load}/{priority}: "
            f"adaptive={adaptive_correct / count:.1%}, "
            f"coverage={adaptive_covered / count:.1%}, "
            f"fallback={fallback_count / count:.1%}; "
            f"JPEG-q75={jpeg_correct / count:.1%}"
        )

    detail_file.close()
    csv_write(summary_path, summary_rows)
    metadata["completed_utc"] = datetime.now(timezone.utc).isoformat()
    metadata["status"] = "completed"
    metadata_path.write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print("Final held-out evaluation complete. Do not tune from these test results.")
    print(f"Summary saved to {summary_path}")
    print(f"Per-image results saved to {detail_path}")
    print(f"Run metadata saved to {metadata_path}")


if __name__ == "__main__":
    main()
