import argparse
import csv
import io
import math
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "pi_deployment"))

from run_pi import prepare_image, prepare_transmission
from semantic_comm.channel import packet_loss
from semantic_comm.controller import Decision, LookupController, validate_decision
from semantic_comm.onnx_receiver import OnnxReceiver

CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)
MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
STD = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32)


def prepare_pil(image):
    array = np.asarray(image.convert("RGB").resize((32, 32)), dtype=np.float32) / 255.0
    array = (array - MEAN) / STD
    return np.transpose(array, (2, 0, 1))[None].astype(np.float32)


def load_pair(model_dir, variant):
    encoder = ort.InferenceSession(
        str(model_dir / f"encoder_{variant}.onnx"),
        providers=["CPUExecutionProvider"],
    )
    receiver = ort.InferenceSession(
        str(model_dir / f"receiver_{variant}.onnx"),
        providers=["CPUExecutionProvider"],
    )
    return encoder, receiver


def classify(image_array, pair):
    encoder, receiver = pair
    latent = encoder.run(
        ["latent"], {encoder.get_inputs()[0].name: image_array}
    )[0]
    logits = receiver.run(
        ["logits"], {receiver.get_inputs()[0].name: latent}
    )[0][0]
    probabilities = np.exp(logits - logits.max())
    probabilities /= probabilities.sum()
    prediction = int(probabilities.argmax())
    return prediction, float(probabilities.max())

def load_calibrated_pair(model_dir, variant, receiver_kind):
    encoder = ort.InferenceSession(
        str(model_dir / f"encoder_{variant}.onnx"),
        providers=["CPUExecutionProvider"],
    )
    receiver_path = (
        model_dir.parent / "receiver_export"
        / f"receiver_{receiver_kind}_{variant}.onnx"
    )
    return encoder, OnnxReceiver(receiver_path)


def classify_calibrated(image_array, pair, snr_db, m=1, seed=0):
    encoder, receiver = pair
    latent = encoder.run(
        ["latent"], {encoder.get_inputs()[0].name: image_array}
    )[0]
    probabilities, confidence = receiver.predict(
        latent, m=m, seed=seed, snr_db=snr_db
    )
    return int(probabilities[0].argmax()), float(confidence[0])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snr", type=float, default=10)
    parser.add_argument("--load", choices=("normal", "high"), default="normal")
    parser.add_argument("--priority", choices=("accuracy", "latency"), default="accuracy")
    parser.add_argument("--packet-loss", type=float, default=None)
    parser.add_argument("--tau", type=float, default=None)
    parser.add_argument("--table", type=Path, default=ROOT / "results/controller_table.csv")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    table = {}
    with args.table.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (float(row["snr_db"]), row["load"], row["priority"])
            table[key] = Decision(
                row["encoder"], int(row["k"]), int(row["m"]), float(row["tau"]),
                row.get("receiver", "plain"),
            )

    decision = LookupController(table).select(args.snr, args.load, args.priority)
    validate_decision(decision)
    tau = decision.tau if args.tau is None else args.tau

    config = yaml.safe_load((ROOT / "configs/config.yaml").read_text())
    loss_probability = (
        config["communication"]["packet_loss_probability"]
        if args.packet_loss is None else args.packet_loss
    )

    model_dir = ROOT / "checkpoints/pi_export"
    image_path = model_dir / "sample_cifar10.png"
    true_label = int((model_dir / "sample_label.txt").read_text().splitlines()[0])
    image = Image.open(image_path).convert("RGB")
    pairs = {
        decision.encoder: load_calibrated_pair(
            model_dir, decision.encoder, decision.receiver
        )
    }

    start = time.perf_counter()
    latent = pairs[decision.encoder][0].run(
        ["latent"],
        {pairs[decision.encoder][0].get_inputs()[0].name: prepare_image(image_path)},
    )[0]
    received, packet_dropped = packet_loss(
        prepare_transmission(latent, decision.k, args.snr, args.seed),
        loss_probability,
        np.random.default_rng(args.seed),
    )

    if packet_dropped:
        semantic_prediction, semantic_confidence, semantic_accepted = -1, 0.0, False
    else:
        receiver = pairs[decision.encoder][1]
        probabilities, confidence = receiver.predict(
            received, m=decision.m, seed=args.seed, snr_db=args.snr
        )
        semantic_confidence = float(confidence[0])
        semantic_prediction = int(probabilities[0].argmax())
        semantic_accepted = semantic_confidence >= tau
        if not semantic_accepted:
            semantic_prediction = -1

    fallback_attempted = not semantic_accepted
    fallback_prediction = -1
    jpeg_bytes = jpeg_blocks = 0
    jpeg_dropped = False
    fallback_status = "not_needed"

    if fallback_attempted:
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=75)
        payload = buffer.getvalue()
        jpeg_bytes = len(payload)
        jpeg_blocks = max(1, math.ceil(jpeg_bytes / 256))

        # Assumed hard-threshold model: all JPEG blocks fail below 0 dB;
        # all pass at or above 0 dB. This is not LDPC.
        jpeg_dropped = args.snr < 0.0
        if jpeg_dropped:
            fallback_status = "threshold_erasure"
        else:
            if "full" not in pairs:
                pairs["full"] = load_calibrated_pair(model_dir, "full", "plain")
            decoded = Image.open(io.BytesIO(payload)).convert("RGB")
            fallback_prediction, _ = classify_calibrated(
                prepare_pil(decoded), pairs["full"], args.snr, m=1, seed=args.seed
            )
            fallback_status = "jpeg_threshold_approximation"

    final_prediction = fallback_prediction if fallback_attempted else semantic_prediction
    row = {
        "true_class": CLASSES[true_label],
        "encoder": decision.encoder,
        "receiver": decision.receiver,
        "k": decision.k,
        "m": decision.m,
        "snr_db": args.snr,
        "load": args.load,
        "priority": args.priority,
        "tau": tau,
        "semantic_prediction": CLASSES[semantic_prediction] if semantic_prediction >= 0 else "REJECT",
        "semantic_confidence": round(semantic_confidence, 6),
        "semantic_packet_dropped": int(packet_dropped),
        "fallback_attempted": int(fallback_attempted),
        "fallback_status": fallback_status,
        "jpeg_bytes": jpeg_bytes,
        "jpeg_blocks": jpeg_blocks,
        "jpeg_packet_dropped": int(jpeg_dropped),
        "final_prediction": CLASSES[final_prediction] if final_prediction >= 0 else "REJECT",
        "final_correct": int(final_prediction == true_label),
        # m is receiver-side computation, not additional radio transmissions.
        "total_bits_sent": decision.k * 8 + jpeg_bytes * 8,
        "latency_ms": round((time.perf_counter() - start) * 1000, 3),
    }

    output = ROOT / "results/controller_fallback_smoke.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    write_header = not output.exists()
    with output.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if write_header:
            writer.writeheader()
        writer.writerow(row)

    print("Controller decision:", decision)
    print(row)
    print(f"Saved to {output}")


if __name__ == "__main__":
    main()
