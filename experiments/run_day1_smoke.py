"""Run one CIFAR-10 image through encoder, channel, and plain receiver."""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "pi_deployment"))

from semantic_comm.channel import packet_loss
from run_pi import prepare_image, prepare_transmission

CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", choices=("small", "full"), required=True)
    parser.add_argument("--k", type=int, default=64)
    parser.add_argument("--snr", type=float, default=10)
    parser.add_argument("--packet-loss", type=float, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tau", type=float, default=None)
    args = parser.parse_args()

    config = yaml.safe_load((ROOT / "configs/config.yaml").read_text())
    loss_probability = (
        config["communication"]["packet_loss_probability"]
        if args.packet_loss is None else args.packet_loss
    )
    tau = config["controller"]["confidence_thresholds"]["normal"] if args.tau is None else args.tau

    model_dir = ROOT / "checkpoints/pi_export"
    image_path = model_dir / "sample_cifar10.png"
    true_label = int((model_dir / "sample_label.txt").read_text().splitlines()[0])

    encoder_session = ort.InferenceSession(
        str(model_dir / f"encoder_{args.encoder}.onnx"),
        providers=["CPUExecutionProvider"],
    )
    receiver_session = ort.InferenceSession(
        str(model_dir / f"receiver_{args.encoder}.onnx"),
        providers=["CPUExecutionProvider"],
    )

    start = time.perf_counter()
    image = prepare_image(image_path)
    latent = encoder_session.run(
        ["latent"],
        {encoder_session.get_inputs()[0].name: image},
    )[0]

    received = prepare_transmission(
        latent, k=args.k, snr_db=args.snr, seed=args.seed
    )
    received, dropped = packet_loss(
        received, loss_probability, np.random.default_rng(args.seed)
    )

    if dropped:
        prediction, confidence, accepted = -1, 0.0, False
    else:
        logits = receiver_session.run(
            ["logits"],
            {receiver_session.get_inputs()[0].name: received},
        )[0][0]
        logits = logits - logits.max()
        probabilities = np.exp(logits) / np.exp(logits).sum()
        confidence = float(probabilities.max())
        prediction = int(probabilities.argmax())
        accepted = confidence >= tau
        if not accepted:
            prediction = -1

    latency_ms = (time.perf_counter() - start) * 1000
    row = {
        "encoder": args.encoder,
        "image": image_path.name,
        "true_class": CLASSES[true_label],
        "prediction": CLASSES[prediction] if prediction >= 0 else "REJECT",
        "correct_if_accepted": int(accepted and prediction == true_label),
        "accepted": int(accepted),
        "confidence": round(confidence, 6),
        "k": args.k,
        "bits_per_image": args.k * 8,
        "snr_db": args.snr,
        "packet_loss_probability": loss_probability,
        "packet_dropped": int(dropped),
        "tau": tau,
        "seed": args.seed,
        "ubuntu_pipeline_latency_ms": round(latency_ms, 3),
    }

    output = ROOT / "results/day1_smoke.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    write_header = not output.exists()
    with output.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=row.keys())
        if write_header:
            writer.writeheader()
        writer.writerow(row)

    print(row)
    print(f"Metrics row appended to {output}")


if __name__ == "__main__":
    main()
