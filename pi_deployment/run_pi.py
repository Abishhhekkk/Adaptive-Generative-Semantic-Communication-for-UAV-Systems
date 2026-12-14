"""Run and profile ONNX encoders on a CIFAR-10 image file on the Pi."""
import argparse
import csv
import resource
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)
MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
STD = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32)


def prepare_image(path):
    image = Image.open(path).convert("RGB").resize((32, 32))
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - MEAN) / STD
    return np.transpose(array, (2, 0, 1))[None, ...].astype(np.float32)


def prepare_transmission(latent, k=64, snr_db=20, seed=123):
    active = latent[:, :k]
    power = np.sum(active * active, axis=1, keepdims=True)
    active = active / np.sqrt(np.maximum(power, 1e-8))
    quantized = np.rint((np.clip(active, -1, 1) + 1) * 127.5) / 127.5 - 1
    noise_std = np.sqrt(1.0 / (64 * (10.0 ** (snr_db / 10.0))))
    noise = np.random.default_rng(seed).normal(
        0.0, noise_std, size=quantized.shape
    ).astype(np.float32)
    received = quantized + noise
    return np.pad(received, ((0, 0), (0, 64 - k))).astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default=str(ROOT / "checkpoints/pi_export/sample_cifar10.png"))
    parser.add_argument("--models", default=str(ROOT / "checkpoints/pi_export"))
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=100)
    args = parser.parse_args()

    image = prepare_image(args.image)
    model_dir = Path(args.models)
    label_file = model_dir / "sample_label.txt"
    expected = label_file.read_text(encoding="utf-8").splitlines()[1] if label_file.exists() else None
    rows = []

    for variant in ("small", "full"):
        encoder = ort.InferenceSession(
            str(model_dir / f"encoder_{variant}.onnx"),
            providers=["CPUExecutionProvider"],
        )
        receiver = ort.InferenceSession(
            str(model_dir / f"receiver_{variant}.onnx"),
            providers=["CPUExecutionProvider"],
        )

        input_name = encoder.get_inputs()[0].name
        for _ in range(args.warmup):
            encoder.run(["latent"], {input_name: image})

        times_ms = []
        latent = None
        for _ in range(args.runs):
            start = time.perf_counter()
            latent = encoder.run(["latent"], {input_name: image})[0]
            times_ms.append((time.perf_counter() - start) * 1000)

        received = prepare_transmission(latent)
        logits = receiver.run(
            ["logits"], {receiver.get_inputs()[0].name: received}
        )[0][0]
        logits = logits - logits.max()
        probabilities = np.exp(logits) / np.exp(logits).sum()
        prediction = int(probabilities.argmax())

        median_ms = float(np.median(times_ms))
        p95_ms = float(np.percentile(times_ms, 95))
        peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024

        print(
            f"{variant}: predicted {CLASSES[prediction]}"
            + (f" (expected {expected})" if expected else "")
        )
        print(
            f"  encoder latency: median {median_ms:.2f} ms, "
            f"p95 {p95_ms:.2f} ms; process peak RSS {peak_rss_mb:.1f} MB"
        )
        rows.append([variant, args.runs, median_ms, p95_ms, peak_rss_mb])

    with (model_dir / "pi_profile.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["encoder", "runs", "median_ms", "p95_ms", "process_peak_rss_mb"])
        writer.writerows(rows)
    print(f"Saved measurements to {model_dir / 'pi_profile.csv'}")


if __name__ == "__main__":
    main()
