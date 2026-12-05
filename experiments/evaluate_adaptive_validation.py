"""Evaluate every controller-table row on the fixed CIFAR-10 validation split.

This deliberately uses only the 5,000-image validation split from CIFAR-10's
training partition. It does not read the CIFAR-10 test partition.
JPEG is quality-75 plus the project's documented hard SNR threshold, not LDPC.
"""
import argparse
import csv
import io
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "pi_deployment"))

from run_pi import prepare_transmission
from semantic_comm.channel import packet_loss
from semantic_comm.controller import Decision, validate_decision
from torchvision.datasets import CIFAR10
from semantic_comm.data import split_indices
from semantic_comm.onnx_receiver import OnnxReceiver

CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)
MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
STD = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32)


def prepare_image(image):
    image = Image.fromarray(np.asarray(image, dtype=np.uint8)).convert("RGB").resize((32, 32))
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - MEAN) / STD
    return np.transpose(array, (2, 0, 1))[None].astype(np.float32)


@lru_cache(maxsize=None)
def load_encoder(variant):
    path = ROOT / "checkpoints/pi_export" / f"encoder_{variant}.onnx"
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


@lru_cache(maxsize=None)
def load_receiver(kind, variant):
    path = ROOT / "checkpoints/receiver_export" / f"receiver_{kind}_{variant}.onnx"
    return OnnxReceiver(path)


def encode(image, variant):
    session = load_encoder(variant)
    return session.run(
        [session.get_outputs()[0].name],
        {session.get_inputs()[0].name: prepare_image(image)},
    )[0]


def predict_decoded_jpeg(image, payload, snr_db):
    """Run the full/plain ground classifier on a decoded JPEG image."""
    decoded = np.asarray(Image.open(io.BytesIO(payload)).convert("RGB"))
    latent = encode(decoded, "full")
    probabilities, _ = load_receiver("plain", "full").predict(
        latent, m=1, seed=0, snr_db=snr_db
    )
    return int(probabilities[0].argmax())


def read_controller_table(path):
    entries = []
    seen = set()
    with Path(path).open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            base_key = (float(row["snr_db"]), row["load"], row["priority"])
            capacity = (row.get("receiver_capacity") or "").strip()
            key = (*base_key, capacity) if capacity else base_key
            if key in seen:
                raise ValueError(f"Duplicate controller table condition: {key}")
            seen.add(key)
            decision = Decision(
                encoder=row["encoder"],
                k=int(row["k"]),
                m=int(row["m"]),
                tau=float(row["tau"]),
                receiver=row.get("receiver", "plain") or "plain",
            )
            validate_decision(decision)
            entries.append((key, decision))
    if not entries:
        raise ValueError(f"No controller entries found in {path}")
    return entries


def validation_images(data_dir, per_class, split_seed, validation_size):
    # Load only CIFAR-10 training data; the test partition is never opened here.
    training = CIFAR10(root=str(data_dir), train=True, download=False)
    x_train = training.data
    y_train = np.asarray(training.targets, dtype=np.int64)
    _, val_indices = split_indices(
        seed=split_seed, n=len(y_train), n_val=validation_size
    )
    selected = []
    labels = np.asarray(y_train)
    for label in range(len(CLASSES)):
        candidates = [int(i) for i in val_indices if labels[i] == label]
        if len(candidates) < per_class:
            raise ValueError(
                f"Validation split has only {len(candidates)} images for "
                f"{CLASSES[label]}, but {per_class} were requested"
            )
        selected.extend(candidates[:per_class])
    return [(index, x_train[index], int(labels[index])) for index in selected]


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate the calibrated adaptive controller on validation images only."
    )
    parser.add_argument(
        "--table", type=Path,
        default=ROOT / "results/controller_table_calibrated_candidate.csv",
    )
    parser.add_argument("--per-class", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--validation-size", type=int, default=5000)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--packet-loss", type=float, default=0.0)
    parser.add_argument("--jpeg-quality", type=int, default=75)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    if args.per_class < 1:
        parser.error("--per-class must be at least 1")
    if args.validation_size < args.per_class * len(CLASSES):
        parser.error("--validation-size is too small for the requested balanced sample")
    if not 0.0 <= args.packet_loss <= 1.0:
        parser.error("--packet-loss must be between 0 and 1")
    if not 1 <= args.jpeg_quality <= 100:
        parser.error("--jpeg-quality must be between 1 and 100")

    images = validation_images(
        args.data_dir, args.per_class, args.split_seed, args.validation_size
    )
    entries = read_controller_table(args.table)

    jpeg_cache = {}
    for index, image, _ in images:
        buffer = io.BytesIO()
        Image.fromarray(image).save(
            buffer, format="JPEG", quality=args.jpeg_quality
        )
        payload = buffer.getvalue()
        jpeg_cache[index] = (payload, len(payload))

    summary_rows = []
    detail_rows = []
    latent_cache = {}
    jpeg_prediction_cache = {}
    for condition, decision in entries:
        snr_db, load, priority = condition[:3]
        receiver_capacity = condition[3] if len(condition) == 4 else "unspecified"
        adaptive_correct = adaptive_covered = fallback_count = 0
        adaptive_selective_correct = 0
        jpeg_correct = jpeg_covered = 0
        adaptive_bits_total = jpeg_bits_total = 0

        for index, image, true_label in images:
            payload, jpeg_bytes = jpeg_cache[index]
            jpeg_dropped = snr_db < 0.0
            jpeg_key = (index, snr_db)
            if jpeg_key not in jpeg_prediction_cache:
                jpeg_prediction_cache[jpeg_key] = (
                    -1 if jpeg_dropped else predict_decoded_jpeg(image, payload, snr_db)
                )
            jpeg_prediction = jpeg_prediction_cache[jpeg_key]

            image_seed = args.seed + index
            latent_key = (index, decision.encoder)
            if latent_key not in latent_cache:
                latent_cache[latent_key] = encode(image, decision.encoder)
            latent = latent_cache[latent_key]
            transmitted = prepare_transmission(
                latent, decision.k, snr_db, image_seed
            )
            received, semantic_dropped = packet_loss(
                transmitted,
                args.packet_loss,
                np.random.default_rng(image_seed),
            )

            if semantic_dropped:
                semantic_prediction, semantic_confidence = -1, 0.0
            else:
                probabilities, confidence = load_receiver(
                    decision.receiver, decision.encoder
                ).predict(
                    received, m=decision.m, seed=image_seed, snr_db=snr_db
                )
                semantic_confidence = float(confidence[0])
                semantic_prediction = int(probabilities[0].argmax())
                if semantic_confidence < decision.tau:
                    semantic_prediction = -1

            fallback_attempted = semantic_prediction < 0
            if fallback_attempted:
                final_prediction = -1 if jpeg_dropped else jpeg_prediction
                fallback_count += 1
            else:
                final_prediction = semantic_prediction

            adaptive_is_correct = int(final_prediction == true_label)
            adaptive_is_covered = int(final_prediction >= 0)
            jpeg_is_correct = int(jpeg_prediction == true_label)
            jpeg_is_covered = int(jpeg_prediction >= 0)
            # m controls receiver computation; it does not add transmitted copies.
            adaptive_bits = decision.k * 8
            if fallback_attempted:
                adaptive_bits += jpeg_bytes * 8
            jpeg_bits = jpeg_bytes * 8

            adaptive_correct += adaptive_is_correct
            adaptive_covered += adaptive_is_covered
            if adaptive_is_covered:
                adaptive_selective_correct += adaptive_is_correct
            jpeg_correct += jpeg_is_correct
            jpeg_covered += jpeg_is_covered
            adaptive_bits_total += adaptive_bits
            jpeg_bits_total += jpeg_bits

            detail_rows.append({
                "dataset": "cifar10_train_validation",
                "dataset_index": index,
                "snr_db": snr_db,
                "load": load,
                    "priority": priority,
                "receiver_capacity": receiver_capacity,
                "encoder": decision.encoder,
                "receiver": decision.receiver,
                "k": decision.k,
                "m": decision.m,
                "tau": decision.tau,
                "true_class": CLASSES[true_label],
                "semantic_prediction": (
                    CLASSES[semantic_prediction] if semantic_prediction >= 0 else "REJECT"
                ),
                "semantic_confidence": round(semantic_confidence, 6),
                "semantic_packet_dropped": int(semantic_dropped),
                "fallback_attempted": int(fallback_attempted),
                "jpeg_bytes": jpeg_bytes,
                "jpeg_packet_dropped": int(jpeg_dropped),
                "adaptive_prediction": (
                    CLASSES[final_prediction] if final_prediction >= 0 else "REJECT"
                ),
                "adaptive_correct": adaptive_is_correct,
                "adaptive_covered": adaptive_is_covered,
                "adaptive_bits": adaptive_bits,
                "jpeg_prediction": (
                    CLASSES[jpeg_prediction] if jpeg_prediction >= 0 else "REJECT"
                ),
                "jpeg_correct": jpeg_is_correct,
                "jpeg_covered": jpeg_is_covered,
                "jpeg_bits": jpeg_bits,
            })

        count = len(images)
        summary_rows.append({
            "snr_db": snr_db,
            "load": load,
            "priority": priority,
            "receiver_capacity": receiver_capacity,
            "encoder": decision.encoder,
            "receiver": decision.receiver,
            "k": decision.k,
            "m": decision.m,
            "tau": decision.tau,
            "images": count,
            "adaptive_accuracy": adaptive_correct / count,
            "adaptive_coverage": adaptive_covered / count,
            "adaptive_selective_accuracy": (
                adaptive_selective_correct / adaptive_covered
                if adaptive_covered else float("nan")
            ),
            "fallback_rate": fallback_count / count,
            "adaptive_mean_bits": adaptive_bits_total / count,
            "jpeg_accuracy": jpeg_correct / count,
            "jpeg_coverage": jpeg_covered / count,
            "jpeg_mean_bits": jpeg_bits_total / count,
            "packet_loss_probability": args.packet_loss,
            "jpeg_quality": args.jpeg_quality,
            "channel_note": "JPEG hard-threshold approximation; not LDPC; FEC overhead excluded",
            "split": f"fixed {args.validation_size}-image CIFAR-10 training-partition validation split",
        })

    results_dir = args.output_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    summary_path = results_dir / "adaptive_validation_summary.csv"
    detail_path = results_dir / "adaptive_validation_per_image.csv"

    with summary_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=summary_rows[0].keys())
        writer.writeheader()
        writer.writerows(summary_rows)
    with detail_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=detail_rows[0].keys())
        writer.writeheader()
        writer.writerows(detail_rows)

    print(
        f"Validation only: {len(images)} balanced images "
        f"({args.per_class} per class), from CIFAR-10's training partition."
    )
    print(f"Controller conditions evaluated: {len(summary_rows)}")
    print("SNR/capacity/load/priority | choice | adaptive acc / coverage | fallback | bits/image | JPEG acc")
    for row in summary_rows:
        choice = (
            f"{row['encoder']}/{row['receiver']} k={row['k']} m={row['m']} "
            f"tau={row['tau']:.3f}"
        )
        print(
            f"{row['snr_db']:>3g} dB/{row['receiver_capacity']}/{row['load']}/{row['priority']} | {choice} | "
            f"{row['adaptive_accuracy']:.1%}/{row['adaptive_coverage']:.1%} | "
            f"{row['fallback_rate']:.1%} | {row['adaptive_mean_bits']:.0f} | "
            f"{row['jpeg_accuracy']:.1%}"
        )
    print("JPEG uses a hard-threshold approximation, not LDPC; FEC overhead is excluded.")
    print(f"Summary saved to {summary_path}")
    print(f"Per-image rows saved to {detail_path}")


if __name__ == "__main__":
    main()
