"""Profile receiver ONNX inference on validation data, isolating each model process.

The parent prepares validation-only 64-value inputs. Each (encoder, receiver, m)
measurement then runs in a fresh child process, so its peak RSS is not polluted
by the dataset loader or earlier receiver models. Timing excludes process startup,
model loading, image encoding, channel transport, and fallback.
"""
import argparse
import csv
import json
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def current_rss_mb():
    """Return current resident memory from Linux /proc, or None if unavailable."""
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return None


def worker(args):
    import resource
    import time

    import numpy as np
    import onnxruntime as ort

    from semantic_comm.onnx_receiver import OnnxReceiver

    model_path = args.models.expanduser().resolve() / f"receiver_{args.receiver}_{args.encoder}.onnx"
    if not model_path.is_file():
        raise FileNotFoundError(f"Receiver ONNX model not found: {model_path}")
    samples = np.load(args.input_file, allow_pickle=False).astype(np.float32)

    # Record the process/runtime baseline separately from the model's incremental RSS.
    baseline_rss = current_rss_mb()
    receiver = OnnxReceiver(model_path)
    after_load_rss = current_rss_mb()
    observed_peak_after_load = after_load_rss

    for i in range(args.warmup):
        receiver.predict(samples[i % len(samples)], m=args.m, seed=args.seed + i, snr_db=args.snr)

    elapsed_ms = []
    for i in range(args.runs):
        start = time.perf_counter()
        receiver.predict(
            samples[i % len(samples)], m=args.m,
            seed=args.seed + i, snr_db=args.snr,
        )
        elapsed_ms.append((time.perf_counter() - start) * 1000.0)
        current = current_rss_mb()
        if current is not None:
            observed_peak_after_load = max(observed_peak_after_load or current, current)

    final_rss = current_rss_mb()
    process_peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    print(json.dumps({
        "onnxruntime_version": ort.__version__,
        "median_latency_ms": float(np.median(elapsed_ms)),
        "p95_latency_ms": float(np.percentile(elapsed_ms, 95)),
        "process_baseline_rss_mb": baseline_rss,
        "process_after_model_load_rss_mb": after_load_rss,
        "process_after_inference_rss_mb": final_rss,
        "incremental_rss_after_model_load_mb": (
            max(0.0, after_load_rss - baseline_rss)
            if after_load_rss is not None and baseline_rss is not None else None
        ),
        "incremental_peak_rss_after_load_mb": (
            max(0.0, observed_peak_after_load - baseline_rss)
            if observed_peak_after_load is not None and baseline_rss is not None else None
        ),
        "process_peak_rss_mb": process_peak_rss,
    }))


def main():
    parser = argparse.ArgumentParser(
        description="Profile receiver inference on the CIFAR-10 training-partition validation split."
    )
    parser.add_argument("--models", type=Path, default=ROOT / "checkpoints/receiver_export")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "results/receiver/receiver_runtime_profile.csv")
    parser.add_argument("--receivers", nargs="+", choices=("plain", "plain_wide", "cvae", "cvae_fb"),
                        default=["plain", "plain_wide", "cvae", "cvae_fb"])
    parser.add_argument("--encoders", nargs="+", choices=("small", "full"), default=["small", "full"])
    parser.add_argument("--m-values", nargs="+", type=int, default=[1, 2, 4, 8])
    parser.add_argument("--runs", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument("--per-class", type=int, default=2)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--validation-size", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--snr", type=float, default=10.0)
    parser.add_argument("--worker-mode", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--input-file", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--encoder", choices=("small", "full"), help=argparse.SUPPRESS)
    parser.add_argument("--receiver", choices=("plain", "plain_wide", "cvae", "cvae_fb"),
                        help=argparse.SUPPRESS)
    parser.add_argument("--m", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker_mode:
        if args.input_file is None or args.encoder is None or args.receiver is None or args.m is None:
            parser.error("internal worker arguments are incomplete")
        worker(args)
        return

    import numpy as np
    sys.path.insert(0, str(ROOT / "experiments"))
    import evaluate_adaptive_validation as V  # noqa: E402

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
        received_by_encoder[encoder] = np.concatenate(vectors, axis=0)

    rows = []
    with tempfile.TemporaryDirectory(prefix="receiver-validation-profile-") as temp_dir:
        for encoder in args.encoders:
            input_file = Path(temp_dir) / f"received_{encoder}.npy"
            np.save(input_file, received_by_encoder[encoder], allow_pickle=False)
            for receiver_kind in args.receivers:
                for m in args.m_values:
                    command = [
                        sys.executable, str(Path(__file__).resolve()),
                        "--worker-mode",
                        "--models", str(models_dir),
                        "--input-file", str(input_file),
                        "--encoder", encoder,
                        "--receiver", receiver_kind,
                        "--m", str(m),
                        "--runs", str(args.runs),
                        "--warmup", str(args.warmup),
                        "--seed", str(args.seed),
                        "--snr", str(args.snr),
                    ]
                    result = subprocess.run(command, capture_output=True, text=True)
                    if result.returncode != 0:
                        raise RuntimeError(
                            f"Receiver profile failed for {encoder}/{receiver_kind} m={m}: "
                            f"{result.stderr.strip() or result.stdout.strip()}"
                        )
                    measurement = json.loads(result.stdout.strip().splitlines()[-1])
                    row = {
                        "host": platform.node(),
                        "platform": platform.platform(),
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
                        "measurement_scope": "isolated receiver process; excludes model load, encoder, channel transport, and fallback",
                        **measurement,
                    }
                    rows.append(row)
                    baseline = row["process_baseline_rss_mb"]
                    model_delta = row["incremental_rss_after_model_load_mb"]
                    peak_delta = row["incremental_peak_rss_after_load_mb"]
                    baseline_text = f"{baseline:.1f} MB" if baseline is not None else "unavailable"
                    model_delta_text = f"{model_delta:.1f} MB" if model_delta is not None else "unavailable"
                    peak_delta_text = f"{peak_delta:.1f} MB" if peak_delta is not None else "unavailable"
                    print(
                        f"{encoder}/{receiver_kind} m={m}: "
                        f"median={row['median_latency_ms']:.3f} ms, "
                        f"p95={row['p95_latency_ms']:.3f} ms, "
                        f"baseline RSS={baseline_text}, "
                        f"extra RSS after load={model_delta_text}, "
                        f"peak extra RSS={peak_delta_text}"
                    )

    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Validation-only receiver profile: {len(data)} balanced CIFAR-10 training-partition images.")
    print("Ubuntu CPU results are a ground-compute reference, not a separate deployed station.")
    print(f"Saved receiver profile to {output}")


if __name__ == "__main__":
    main()
