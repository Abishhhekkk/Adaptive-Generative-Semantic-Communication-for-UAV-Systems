import argparse
import csv
import io
import math
import random
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
from torchvision.datasets import CIFAR10

ROOT = Path(__file__).resolve().parents[1]
CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)
MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
STD = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32)


def prepare_image(image):
    array = np.asarray(image.convert("RGB").resize((32, 32)), dtype=np.float32) / 255.0
    array = (array - MEAN) / STD
    return np.transpose(array, (2, 0, 1))[None].astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snr", type=float, default=10)
    parser.add_argument("--threshold-snr", type=float, default=0)
    parser.add_argument("--jpeg-quality", type=int, default=75)
    parser.add_argument("--block-bytes", type=int, default=256)
    args = parser.parse_args()

    dataset = CIFAR10(ROOT / "data", train=False, download=False)
    by_class = [[] for _ in range(10)]
    for i, label in enumerate(dataset.targets):
        by_class[label].append(i)
    rng = random.Random(2026)
    indices = sorted(i for group in by_class for i in rng.sample(group, 10))

    model_dir = ROOT / "checkpoints" / "pi_export"
    encoder = ort.InferenceSession(
        str(model_dir / "encoder_full.onnx"),
        providers=["CPUExecutionProvider"],
    )
    receiver = ort.InferenceSession(
        str(model_dir / "receiver_full.onnx"),
        providers=["CPUExecutionProvider"],
    )

    rows = []
    correct = received_count = total_bits = total_blocks = 0

    for i in indices:
        label = dataset.targets[i]
        image = Image.fromarray(dataset.data[i])
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=args.jpeg_quality)
        payload = buffer.getvalue()

        blocks = max(1, math.ceil(len(payload) / args.block_bytes))
        failed_blocks = blocks if args.snr < args.threshold_snr else 0
        dropped = failed_blocks > 0

        if dropped:
            prediction = "REJECT"
            is_correct = 0
        else:
            decoded = Image.open(io.BytesIO(payload)).convert("RGB")
            latent = encoder.run(
                ["latent"],
                {encoder.get_inputs()[0].name: prepare_image(decoded)},
            )[0]
            logits = receiver.run(
                ["logits"],
                {receiver.get_inputs()[0].name: latent},
            )[0][0]
            prediction = CLASSES[int(np.argmax(logits))]
            is_correct = int(prediction == CLASSES[label])
            received_count += 1

        correct += is_correct
        total_bits += len(payload) * 8
        total_blocks += blocks
        rows.append({
            "image_index": i,
            "true_class": CLASSES[label],
            "prediction": prediction,
            "correct": is_correct,
            "jpeg_bytes": len(payload),
            "bits_per_image": len(payload) * 8,
            "block_count": blocks,
            "failed_blocks": failed_blocks,
            "packet_dropped": int(dropped),
            "snr_db": args.snr,
            "threshold_snr_db": args.threshold_snr,
            "jpeg_quality": args.jpeg_quality,
            "block_bytes": args.block_bytes,
            "channel_model": "hard threshold approximation; not LDPC",
        })

    output = ROOT / "results" / "jpeg_threshold_baseline.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    write_header = not output.exists()
    with output.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        if write_header:
            writer.writeheader()
        writer.writerows(rows)

    accuracy = correct / len(indices)
    coverage = received_count / len(indices)
    mean_bits = total_bits / len(indices)
    mean_blocks = total_blocks / len(indices)
    print("JPEG + hard-threshold block-error approximation (NOT LDPC)")
    print(f"Accuracy over all images: {correct}/{len(indices)} ({accuracy:.1%})")
    print(f"Coverage: {received_count}/{len(indices)} ({coverage:.1%})")
    print(f"Mean JPEG payload: {mean_bits:.0f} bits/image; {mean_blocks:.1f} blocks/image")
    print(f"Saved rows to {output}")


if __name__ == "__main__":
    main()
