"""Run the adaptive semantic/JPEG-fallback path on a Raspberry Pi."""
import argparse
import csv
import io
import math
import resource
import statistics
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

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


def probabilities_from_logits(logits):
    logits = logits.astype(np.float64)
    values = np.exp(logits - logits.max())
    return values / values.sum()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path, default=Path.home() / "pi_export")
    parser.add_argument("--table", type=Path, default=None)
    parser.add_argument("--image", type=Path, default=None)
    parser.add_argument("--snr", type=float, default=10)
    parser.add_argument("--load", choices=("normal", "high"), default="high")
    parser.add_argument("--priority", choices=("accuracy", "latency"), default="latency")
    parser.add_argument(
        "--receiver-capacity", choices=("constrained", "roomy"), default="roomy",
        help="configured ground-receiver budget scenario; not live capacity sensing",
    )
    parser.add_argument("--tau", type=float, default=0.9,
                        help="confidence threshold override; controller table tau is provisional")
    parser.add_argument("--packet-loss", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--true-label", type=int, default=None,
                        help="optional CIFAR-10 class index for the supplied image")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if not 0.0 <= args.packet_loss <= 1.0:
        parser.error("--packet-loss must be between 0 and 1")
    if not 0.0 <= args.tau <= 1.0:
        parser.error("--tau must be between 0 and 1")
    if args.warmup < 0 or args.runs < 1:
        parser.error("--warmup must be >= 0 and --runs must be >= 1")

    model_dir = args.models.expanduser().resolve()
    image_path = (args.image or (model_dir / "sample_cifar10.png")).expanduser().resolve()
    table_path = (args.table or (model_dir / "controller_table.csv")).expanduser().resolve()
    if not image_path.is_file():
        parser.error(f"image not found: {image_path}")
    if not table_path.is_file():
        parser.error(f"controller table not found: {table_path}; copy results/controller_table.csv to the Pi")

    selected = None
    with table_path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            capacity = (row.get("receiver_capacity") or "").strip()
            if (float(row["snr_db"]) == args.snr and row["load"] == args.load
                    and row["priority"] == args.priority
                    and (not capacity or capacity == args.receiver_capacity)):
                selected = row
                break
    if selected is None:
        parser.error(
            f"no controller-table row for snr={args.snr}, load={args.load}, "
            f"priority={args.priority}, receiver_capacity={args.receiver_capacity}"
        )

    encoder_name = selected["encoder"]
    k = int(selected["k"])
    m = int(selected["m"])
    tau = args.tau
    encoder = ort.InferenceSession(
        str(model_dir / f"encoder_{encoder_name}.onnx"),
        providers=["CPUExecutionProvider"],
    )
    receiver = ort.InferenceSession(
        str(model_dir / f"receiver_{encoder_name}.onnx"),
        providers=["CPUExecutionProvider"],
    )
    full_encoder = full_receiver = None
    if encoder_name != "full":
        full_encoder = ort.InferenceSession(
            str(model_dir / "encoder_full.onnx"), providers=["CPUExecutionProvider"]
        )
        full_receiver = ort.InferenceSession(
            str(model_dir / "receiver_full.onnx"), providers=["CPUExecutionProvider"]
        )

    # The Pi export helper performs power normalization, quantization and AWGN.
    from run_pi import prepare_transmission

    image = Image.open(image_path).convert("RGB")
    true_label = args.true_label
    if true_label is None:
        label_file = model_dir / "sample_label.txt"
        if label_file.is_file() and image_path.name == "sample_cifar10.png":
            try:
                true_label = int(label_file.read_text().splitlines()[0])
            except (ValueError, IndexError):
                true_label = None

    def one_run():
        start = time.perf_counter()
        image_array = prepare_pil(image)
        latent = encoder.run(
            ["latent"], {encoder.get_inputs()[0].name: image_array}
        )[0]
        transmitted = prepare_transmission(latent, k, args.snr, args.seed)
        dropped = np.random.default_rng(args.seed).random() < args.packet_loss

        if dropped:
            semantic_prediction, confidence, accepted = -1, 0.0, False
        else:
            logits = receiver.run(
                ["logits"], {receiver.get_inputs()[0].name: transmitted}
            )[0][0]
            probabilities = probabilities_from_logits(logits)
            confidence = float(probabilities.max())
            semantic_prediction = int(probabilities.argmax())
            accepted = confidence >= tau
            if not accepted:
                semantic_prediction = -1

        fallback_attempted = not accepted
        fallback_status = "not_needed"
        jpeg_bytes = jpeg_blocks = 0
        fallback_dropped = False
        final_prediction = semantic_prediction
        if fallback_attempted:
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=75)
            payload = buffer.getvalue()
            jpeg_bytes = len(payload)
            jpeg_blocks = max(1, math.ceil(jpeg_bytes / 256))
            # Explicitly documented hard-threshold approximation, not LDPC.
            fallback_dropped = args.snr < 0.0
            if fallback_dropped:
                final_prediction = -1
                fallback_status = "threshold_erasure"
            else:
                decoded = Image.open(io.BytesIO(payload)).convert("RGB")
                if encoder_name == "full":
                    fallback_encoder, fallback_receiver = encoder, receiver
                else:
                    fallback_encoder, fallback_receiver = full_encoder, full_receiver
                jpeg_array = prepare_pil(decoded)
                jpeg_latent = fallback_encoder.run(
                    ["latent"], {fallback_encoder.get_inputs()[0].name: jpeg_array}
                )[0]
                logits = fallback_receiver.run(
                    ["logits"], {fallback_receiver.get_inputs()[0].name: jpeg_latent}
                )[0][0]
                final_prediction = int(probabilities_from_logits(logits).argmax())
                fallback_status = "jpeg_threshold_approximation"

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        # m controls receiver computation; it is not a number of transmitted copies.
    bits = k * 8 + (jpeg_bytes * 8 if fallback_attempted else 0)
        return {
            "semantic_prediction": semantic_prediction,
            "confidence": confidence,
            "semantic_packet_dropped": int(dropped),
            "fallback_attempted": int(fallback_attempted),
            "fallback_status": fallback_status,
            "jpeg_bytes": jpeg_bytes,
            "jpeg_blocks": jpeg_blocks,
            "jpeg_packet_dropped": int(fallback_dropped),
            "prediction": final_prediction,
            "bits": bits,
            "latency_ms": elapsed_ms,
        }

    for _ in range(args.warmup):
        one_run()
    measured = [one_run() for _ in range(args.runs)]
    latencies = [row["latency_ms"] for row in measured]
    last = measured[-1]
    output_path = args.output or (model_dir / "pi_adaptive_profile.csv")
    output_path = output_path.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "image", "true_class", "encoder", "k", "m", "snr_db", "load", "priority",
        "receiver_capacity", "tau", "runs", "warmup", "semantic_prediction", "confidence",
        "semantic_packet_dropped", "fallback_attempted", "fallback_status",
        "jpeg_bytes", "jpeg_blocks", "jpeg_packet_dropped", "prediction",
        "correct", "bits", "median_latency_ms", "p95_latency_ms", "peak_rss_mb",
    ]
    row = {
        "image": image_path.name,
        "true_class": CLASSES[true_label] if true_label is not None and 0 <= true_label < 10 else "unknown",
        "encoder": encoder_name,
        "k": k,
        "m": m,
        "snr_db": args.snr,
        "load": args.load,
        "priority": args.priority,
        "receiver_capacity": args.receiver_capacity,
        "tau": tau,
        "runs": args.runs,
        "warmup": args.warmup,
        "semantic_prediction": CLASSES[last["semantic_prediction"]] if last["semantic_prediction"] >= 0 else "REJECT",
        "confidence": round(last["confidence"], 6),
        "semantic_packet_dropped": last["semantic_packet_dropped"],
        "fallback_attempted": last["fallback_attempted"],
        "fallback_status": last["fallback_status"],
        "jpeg_bytes": last["jpeg_bytes"],
        "jpeg_blocks": last["jpeg_blocks"],
        "jpeg_packet_dropped": last["jpeg_packet_dropped"],
        "prediction": CLASSES[last["prediction"]] if last["prediction"] >= 0 else "REJECT",
        "correct": int(last["prediction"] == true_label) if true_label is not None else "",
        "bits": last["bits"],
        "median_latency_ms": round(statistics.median(latencies), 3),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 3),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
    }
    write_header = not output_path.exists() or output_path.stat().st_size == 0
    with output_path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        if write_header:
            writer.writeheader()
        writer.writerow(row)

    print(
        f"Controller: capacity={args.receiver_capacity}, encoder={encoder_name}, "
        f"k={k}, m={m}, tau={tau}"
    )
    print(f"Semantic: {CLASSES[last['semantic_prediction']] if last['semantic_prediction'] >= 0 else 'REJECT'}; "
          f"confidence={last['confidence']:.4f}; packet_dropped={last['semantic_packet_dropped']}")
    print(f"Fallback: {last['fallback_status']}; final prediction="
          f"{CLASSES[last['prediction']] if last['prediction'] >= 0 else 'REJECT'}")
    print(f"Latency on Pi: median {statistics.median(latencies):.2f} ms, "
          f"p95 {np.percentile(latencies, 95):.2f} ms over {args.runs} runs "
          f"(excluding {args.warmup} warm-ups)")
    print(f"Peak process RSS: {row['peak_rss_mb']} MB; bits/image: {last['bits']}")
    if true_label is not None:
        print(f"Expected: {CLASSES[true_label]}; correct: {row['correct']}")
    print("JPEG fallback channel uses the hard-threshold approximation, not LDPC.")
    print(f"Pi measurements appended to {output_path}")


if __name__ == "__main__":
    main()
