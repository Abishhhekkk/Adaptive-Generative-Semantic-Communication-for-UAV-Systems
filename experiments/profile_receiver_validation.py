"""Measure receiver-side ONNX inference cost on CIFAR-10 validation samples only.

This is a ground-compute CPU profile, not a wireless or end-to-end measurement.
It never opens the CIFAR-10 test partition. Model loading and image/encoder work
are excluded from the timed receiver calls.
"""
import argparse
import csv
import platform
import resource
import socket
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import evaluate_adaptive_validation as V  # noqa: E402

from semantic_comm.onnx_receiver import OnnxReceiver  # noqa: E402

RECEIVERS = ("plain", "plain_wide", "cvae", "cvae_fb")


def main():
    parser = argparse.ArgumentParser(
        description="Profile receiver inference on the CIFAR-10 training-partition validation split."
    )
    parser.add_argument("--models", type=Path, default=ROOT / "checkpoints/receiver_export")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "results/receiver/receiver_runtime_profile.csv")
    parser.add_argument("--receivers", nargs="+", choices=RECEIVERS, default=list(RECEIVERS))
    parser.add_argument("--encoders", nargs="+", choices=("small", "full"), default=["small", "full"])
    parser.add_argument("--m-values", nargs="+", type=int, default=[1, 2, 4, 8])
    parser.add_argument("--runs", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument("--per-class", type=int, default=2)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--validation-size", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--snr", type=float, default=10.0)
    args = parser.parse_args()

    if args.runs < 1 or args.warmup < 0 or args.per_class < 1:
        parser.error("--runs and --per-class must be positive; --warmup must be nonnegative")
    if any(m not in (1, 2, 4, 8) for m in args.m_values):
        parser.error("--m-values may contain only 1, 2, 4, and 8")
    if args.validation_size < args.per_class * len(V.CLASSES):
        parser.error("--validation-size is too small for the requested balanced sample")

    models_dir = args.models.expanduser().resolve()
    data = V.validation_images(
        args.data_dir, args.per_class, args.split_seed, args.validation_size
    )
    received_by_encoder = {}
    for encoder in args.encoders:
        vectors = []
        for dataset_index, image, _ in data:
            latent = V.encode(image, encoder)
            vectors.append(V.prepare_transmission(
                latent, k=64, snr_db=args.snr, seed=args.seed + dataset_index
            ))
        received_by_encoder[encoder] = vectors

    rows = []
    for encoder in args.encoders:
        for receiver_kind in args.receivers:
            model_path = models_dir / f"receiver_{receiver_kind}_{encoder}.onnx"
            if not model_path.is_file():
                raise FileNotFoundError(f"Receiver ONNX model not found: {model_path}")
            receiver = OnnxReceiver(model_path)
            for m in args.m_values:
                samples = received_by_encoder[encoder]
                for i in range(args.warmup):
                    receiver.predict(
                        samples[i % len(samples)], m=m,
                        seed=args.seed + i, snr_db=args.snr,
                    )
                elapsed_ms = []
                for i in range(args.runs):
                    start = time.perf_counter()
                    receiver.predict(
                        samples[i % len(samples)], m=m,
                        seed=args.seed + i, snr_db=args.snr,
                    )
                    elapsed_ms.append((time.perf_counter() - start) * 1000.0)
                rows.append({
                    "host": socket.gethostname(),
                    "platform": platform.platform(),
                    "onnxruntime_version": ort.__version__,
                    "provider": "CPUExecutionProvider",
                    "onnx_intra_op_threads": 1,
                    "cpu_model": platform.processor(),
                    "encoder": encoder,
                    "receiver": receiver_kind,
                    "m": m,
                    "snr_db": args.snr,
                    "k_profiled": 64,
                    "validation_images": len(data),
                    "warmup_runs": args.warmup,
                    "measured_runs": args.runs,
                    "median_latency_ms": float(np.median(elapsed_ms)),
                    "p95_latency_ms": float(np.percentile(elapsed_ms, 95)),
                    "process_peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
                    "measurement_scope": "receiver call only; excludes model load, encoder, channel transport, and fallback",
                })

    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Validation-only receiver profile: {len(data)} balanced CIFAR-10 training-partition images.")
    print("These CPU timings describe this Ubuntu host as a ground-compute reference, not a separate deployed station.")
    for row in rows:
        print(
            f"{row['encoder']}/{row['receiver']} m={row['m']}: "
            f"median={row['median_latency_ms']:.3f} ms, "
            f"p95={row['p95_latency_ms']:.3f} ms, "
            f"peak RSS={row['process_peak_rss_mb']:.1f} MB"
        )
    print(f"Saved receiver profile to {output}")


if __name__ == "__main__":
    main()
