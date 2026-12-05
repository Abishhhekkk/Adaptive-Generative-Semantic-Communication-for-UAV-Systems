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
from semantic_comm.controller import Decision, LookupController, validate_decision
from run_pi import prepare_image, prepare_transmission

CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snr", type=float, default=10)
    parser.add_argument("--load", choices=("normal", "high"), default="normal")
    parser.add_argument("--priority", choices=("accuracy", "latency"), default="accuracy")
    parser.add_argument(
        "--receiver-capacity", choices=("constrained", "roomy"), default="roomy",
        help="configured ground-receiver budget scenario",
    )
    parser.add_argument("--packet-loss", type=float, default=None)
    parser.add_argument("--tau", type=float, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    table = {}
    table_path = ROOT / "results" / "controller_table.csv"
    with table_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            base_key = (float(row["snr_db"]), row["load"], row["priority"])
            capacity = (row.get("receiver_capacity") or "").strip()
            key = (*base_key, capacity) if capacity else base_key
            table[key] = Decision(
                encoder=row["encoder"],
                k=int(row["k"]),
                m=int(row["m"]),
                tau=float(row["tau"]),
                receiver=row.get("receiver", "plain") or "plain",
            )

    decision = LookupController(table).select(
        args.snr, args.load, args.priority,
        receiver_capacity=args.receiver_capacity,
    )
    validate_decision(decision)

    config = yaml.safe_load((ROOT / "configs/config.yaml").read_text())
    loss_probability = (
        config["communication"]["packet_loss_probability"]
        if args.packet_loss is None else args.packet_loss
    )
    tau = decision.tau if args.tau is None else args.tau

    model_dir = ROOT / "checkpoints" / "pi_export"
    image_path = model_dir / "sample_cifar10.png"
    true_label = int((model_dir / "sample_label.txt").read_text().splitlines()[0])

    encoder_session = ort.InferenceSession(
        str(model_dir / f"encoder_{decision.encoder}.onnx"),
        providers=["CPUExecutionProvider"],
    )
    receiver_session = ort.InferenceSession(
        str(model_dir / f"receiver_{decision.encoder}.onnx"),
        providers=["CPUExecutionProvider"],
    )

    start = time.perf_counter()
    image = prepare_image(image_path)
    latent = encoder_session.run(
        ["latent"], {encoder_session.get_inputs()[0].name: image}
    )[0]
    received = prepare_transmission(
        latent, k=decision.k, snr_db=args.snr, seed=args.seed
    )
    received, dropped = packet_loss(
        received, loss_probability, np.random.default_rng(args.seed)
    )

    if dropped:
        prediction, confidence, accepted = -1, 0.0, False
    else:
        logits = receiver_session.run(
            ["logits"], {receiver_session.get_inputs()[0].name: received}
        )[0][0]
        probabilities = np.exp(logits - logits.max())
        probabilities /= probabilities.sum()
        confidence = float(probabilities.max())
        accepted = confidence >= tau
        prediction = int(probabilities.argmax()) if accepted else -1

    row = {
        "encoder": decision.encoder,
        "k": decision.k,
        "m": decision.m,
        "snr_db": args.snr,
        "load": args.load,
        "priority": args.priority,
        "receiver_capacity": args.receiver_capacity,
        "tau": tau,
        "true_class": CLASSES[true_label],
        "prediction": CLASSES[prediction] if prediction >= 0 else "REJECT",
        "confidence": round(confidence, 6),
        "accepted": int(accepted),
        "packet_dropped": int(dropped),
        "fallback_required": int(not accepted),
        "fallback_status": "pending_jpeg_ldpc" if not accepted else "not_needed",
        # m controls receiver computation; only k 8-bit symbols are transmitted.
        "bits_per_image": decision.k * 8,
        "latency_ms": round((time.perf_counter() - start) * 1000, 3),
    }

    output = ROOT / "results" / "controller_smoke.csv"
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
