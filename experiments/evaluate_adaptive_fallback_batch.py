"""Compare adaptive semantic + JPEG fallback with JPEG-only on CIFAR-10."""
import argparse
import csv
import io
import math
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import yaml
from PIL import Image
from torchvision.datasets import CIFAR10

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "pi_deployment"))
sys.path.insert(0, str(ROOT / "experiments"))

from run_adaptive_fallback import CLASSES, classify, load_pair, prepare_pil
from run_pi import prepare_transmission
from semantic_comm.channel import packet_loss
from semantic_comm.controller import Decision, LookupController, validate_decision


def load_decision(root, snr, load, priority):
    table = {}
    table_path = root / "results/controller_table.csv"
    with table_path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            key = (float(row["snr_db"]), row["load"], row["priority"])
            table[key] = Decision(
                row["encoder"], int(row["k"]), int(row["m"]), float(row["tau"])
            )
    decision = LookupController(table).select(snr, load, priority)
    validate_decision(decision)
    return decision


def choose_balanced_indices(targets, per_class):
    indices = []
    targets = np.asarray(targets)
    for label in range(10):
        class_indices = np.flatnonzero(targets == label)[:per_class]
        if len(class_indices) < per_class:
            raise ValueError(f"Only {len(class_indices)} test images found for class {label}")
        indices.extend(int(index) for index in class_indices)
    return indices


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snr", type=float, default=10)
    parser.add_argument("--load", choices=("normal", "high"), default="normal")
    parser.add_argument("--priority", choices=("accuracy", "latency"), default="accuracy")
    parser.add_argument("--packet-loss", type=float, default=None)
    parser.add_argument("--tau", type=float, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--per-class", type=int, default=10)
    parser.add_argument("--download", action="store_true", help="download CIFAR-10 if it is not present")
    args = parser.parse_args()

    if args.per_class < 1:
        parser.error("--per-class must be at least 1")
    if args.packet_loss is not None and not 0.0 <= args.packet_loss <= 1.0:
        parser.error("--packet-loss must be between 0 and 1")

    config = yaml.safe_load((ROOT / "configs/config.yaml").read_text(encoding="utf-8"))
    loss_probability = (
        config["communication"]["packet_loss_probability"]
        if args.packet_loss is None else args.packet_loss
    )
    decision = load_decision(ROOT, args.snr, args.load, args.priority)
    tau = decision.tau if args.tau is None else args.tau

    model_dir = ROOT / "checkpoints/pi_export"
    data_dir = ROOT / config["data"]["root"]
    dataset = CIFAR10(root=str(data_dir), train=False, download=args.download)
    indices = choose_balanced_indices(dataset.targets, args.per_class)

    # JPEG-only and semantic fallback both use this full model for JPEG images.
    pairs = {"full": load_pair(model_dir, "full")}
    if decision.encoder != "full":
        pairs[decision.encoder] = load_pair(model_dir, decision.encoder)

    rows = []
    for index in indices:
        image, true_label = dataset[index]
        image = image.convert("RGB")
        true_label = int(true_label)

        # JPEG baseline: quality 75 and the same hard block-erasure threshold
        # as the existing baseline (all blocks fail below 0 dB).
        jpeg_buffer = io.BytesIO()
        image.save(jpeg_buffer, format="JPEG", quality=75)
        jpeg_payload = jpeg_buffer.getvalue()
        jpeg_bytes = len(jpeg_payload)
        jpeg_blocks = max(1, math.ceil(jpeg_bytes / 256))
        jpeg_dropped = args.snr < 0.0
        if jpeg_dropped:
            jpeg_prediction = -1
        else:
            decoded = Image.open(io.BytesIO(jpeg_payload)).convert("RGB")
            jpeg_prediction, _ = classify(prepare_pil(decoded), pairs["full"])

        # Adaptive semantic path.
        encoder, receiver = pairs[decision.encoder]
        image_array = prepare_pil(image)
        latent = encoder.run(
            ["latent"], {encoder.get_inputs()[0].name: image_array}
        )[0]
        image_seed = args.seed + index
        transmitted = prepare_transmission(
            latent, decision.k, args.snr, image_seed
        )
        received, semantic_dropped = packet_loss(
            transmitted,
            loss_probability,
            np.random.default_rng(image_seed),
        )

        if semantic_dropped:
            semantic_prediction, semantic_confidence, semantic_accepted = -1, 0.0, False
        else:
            logits = receiver.run(
                ["logits"], {receiver.get_inputs()[0].name: received}
            )[0][0]
            probabilities = np.exp(logits - logits.max())
            probabilities /= probabilities.sum()
            semantic_confidence = float(probabilities.max())
            semantic_prediction = int(probabilities.argmax())
            semantic_accepted = semantic_confidence >= tau
            if not semantic_accepted:
                semantic_prediction = -1

        fallback_attempted = not semantic_accepted
        fallback_dropped = bool(fallback_attempted and jpeg_dropped)
        if fallback_attempted:
            final_prediction = -1 if fallback_dropped else jpeg_prediction
            fallback_status = "threshold_erasure" if fallback_dropped else "jpeg_threshold_approximation"
        else:
            final_prediction = semantic_prediction
            fallback_status = "not_needed"

        # m controls receiver computation; only k 8-bit symbols are transmitted.
        adaptive_bits = decision.k * 8
        if fallback_attempted:
            adaptive_bits += jpeg_bytes * 8
        rows.append({
            "dataset_index": index,
            "true_class": CLASSES[true_label],
            "encoder": decision.encoder,
            "k": decision.k,
            "m": decision.m,
            "snr_db": args.snr,
            "load": args.load,
            "priority": args.priority,
            "tau": tau,
            "semantic_prediction": CLASSES[semantic_prediction] if semantic_prediction >= 0 else "REJECT",
            "semantic_confidence": round(semantic_confidence, 6),
            "semantic_packet_dropped": int(semantic_dropped),
            "fallback_attempted": int(fallback_attempted),
            "fallback_status": fallback_status,
            "jpeg_bytes": jpeg_bytes,
            "jpeg_blocks": jpeg_blocks,
            "jpeg_packet_dropped": int(jpeg_dropped),
            "adaptive_prediction": CLASSES[final_prediction] if final_prediction >= 0 else "REJECT",
            "adaptive_correct": int(final_prediction == true_label),
            "adaptive_covered": int(final_prediction >= 0),
            "adaptive_bits": adaptive_bits,
            "jpeg_prediction": CLASSES[jpeg_prediction] if jpeg_prediction >= 0 else "REJECT",
            "jpeg_correct": int(jpeg_prediction == true_label),
            "jpeg_covered": int(jpeg_prediction >= 0),
            "jpeg_bits": jpeg_bytes * 8,
        })

    count = len(rows)
    adaptive_correct = sum(row["adaptive_correct"] for row in rows)
    adaptive_covered = sum(row["adaptive_covered"] for row in rows)
    adaptive_selective_correct = sum(
        row["adaptive_correct"] for row in rows if row["adaptive_covered"]
    )
    jpeg_correct = sum(row["jpeg_correct"] for row in rows)
    jpeg_covered = sum(row["jpeg_covered"] for row in rows)
    jpeg_selective_correct = sum(
        row["jpeg_correct"] for row in rows if row["jpeg_covered"]
    )
    fallback_count = sum(row["fallback_attempted"] for row in rows)

    output = ROOT / "results" / (
        f"adaptive_fallback_batch_{args.snr:g}dB_{args.load}_{args.priority}_seed{args.seed}.csv"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"Images evaluated: {count} ({args.per_class} per class, first in CIFAR-10 test-set order)")
    print(f"Controller: encoder={decision.encoder}, k={decision.k}, m={decision.m}, tau={tau}")
    print(f"Adaptive accuracy (rejects count incorrect): {adaptive_correct}/{count} ({100*adaptive_correct/count:.1f}%)")
    print(f"Adaptive coverage: {adaptive_covered}/{count} ({100*adaptive_covered/count:.1f}%)")
    if adaptive_covered:
        print(f"Adaptive accuracy when not rejected: {adaptive_selective_correct}/{adaptive_covered} ({100*adaptive_selective_correct/adaptive_covered:.1f}%)")
    print(f"Adaptive fallback rate: {fallback_count}/{count} ({100*fallback_count/count:.1f}%)")
    print(f"Adaptive mean bits/image: {np.mean([r['adaptive_bits'] for r in rows]):.1f}")
    print(f"JPEG-only accuracy (rejects count incorrect): {jpeg_correct}/{count} ({100*jpeg_correct/count:.1f}%)")
    print(f"JPEG-only coverage: {jpeg_covered}/{count} ({100*jpeg_covered/count:.1f}%)")
    if jpeg_covered:
        print(f"JPEG-only accuracy when not rejected: {jpeg_selective_correct}/{jpeg_covered} ({100*jpeg_selective_correct/jpeg_covered:.1f}%)")
    print(f"JPEG-only mean bits/image: {np.mean([r['jpeg_bits'] for r in rows]):.1f}")
    print("JPEG channel is a hard-threshold approximation, not LDPC; payload excludes FEC overhead.")
    print(f"Per-image rows saved to {output}")


if __name__ == "__main__":
    main()
