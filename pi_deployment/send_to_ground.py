import argparse
import base64
import csv
import json
import math
import time
from io import BytesIO
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import onnxruntime as ort
from PIL import Image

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
    return np.transpose(array, (2, 0, 1))[None].astype(np.float32)


def choose_controller_row(path, snr_db, load, priority, capacity):
    with Path(path).expanduser().open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    matches = [
        row for row in rows
        if math.isclose(float(row["snr_db"]), snr_db, abs_tol=1e-6)
        and row["load"] == load
        and row["priority"] == priority
        and row["receiver_capacity"] == capacity
        and row.get("validation_data_split", "").strip().lower()
        in ("val", "validation")
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one validation table row; found {len(matches)}. "
            "Check the SNR, load, priority, capacity, and validation split."
        )
    return matches[0]


def post_json(url, payload):
    request = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", required=True)
    parser.add_argument("--image", default="~/pi_export/sample_cifar10.png")
    parser.add_argument("--models", default="~/pi_export")
    parser.add_argument(
        "--table", default="~/pi_export/controller_table_capacity_candidate.csv"
    )
    parser.add_argument("--snr-db", type=float, choices=(-5, 0, 5, 10, 15, 20), default=10)
    parser.add_argument("--load", choices=("normal", "high"), default="normal")
    parser.add_argument("--priority", choices=("accuracy", "latency"), default="accuracy")
    parser.add_argument(
        "--receiver-capacity", choices=("constrained", "roomy"), default="constrained"
    )
    parser.add_argument("--packet-loss", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    model_dir = Path(args.models).expanduser()
    image_path = Path(args.image).expanduser()
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if not 0.0 <= args.packet_loss <= 1.0:
        raise ValueError("--packet-loss must be between 0 and 1")

    row = choose_controller_row(
        args.table, args.snr_db, args.load, args.priority, args.receiver_capacity
    )
    encoder_name = row["encoder"]
    k = int(row["k"])
    receiver_name = row["receiver"]
    m = int(row["m"])
    tau = float(row["tau"])

    encoder = ort.InferenceSession(
        str(model_dir / f"encoder_{encoder_name}.onnx"),
        providers=["CPUExecutionProvider"],
    )

    image_array = prepare_image(image_path)
    start = time.perf_counter()
    latent = encoder.run(
        ["latent"], {encoder.get_inputs()[0].name: image_array}
    )[0][0]
    encoder_ms = (time.perf_counter() - start) * 1000.0

    active = latent[:k].astype(np.float32)
    active /= np.sqrt(max(float(np.sum(active * active)), 1e-8))
    symbols_u8 = np.rint(
        (np.clip(active, -1.0, 1.0) + 1.0) * 127.5
    ).astype(np.uint8)

    server = args.server.rstrip("/")
    semantic_result = post_json(server + "/predict", {
        "encoder": encoder_name,
        "receiver": receiver_name,
        "k": k,
        "m": m,
        "snr_db": args.snr_db,
        "tau": tau,
        "packet_loss": args.packet_loss,
        "seed": args.seed,
        "symbols_u8": symbols_u8.tolist(),
    })

    jpeg_payload = b""
    fallback_result = None
    if semantic_result.get("fallback_required", False):
        buffer = BytesIO()
        with Image.open(image_path) as image:
            image.convert("RGB").save(buffer, format="JPEG", quality=75)
        jpeg_payload = buffer.getvalue()
        fallback_result = post_json(server + "/jpeg", {
            "jpeg_b64": base64.b64encode(jpeg_payload).decode("ascii"),
            "snr_db": args.snr_db,
            "seed": args.seed,
        })

    final_prediction = (
        fallback_result.get("prediction", "REJECT")
        if fallback_result is not None
        else semantic_result.get("prediction", "REJECT")
    )

    print(
        "Controller row:",
        {
            "snr_db": args.snr_db,
            "load": args.load,
            "priority": args.priority,
            "receiver_capacity": args.receiver_capacity,
            "encoder": encoder_name,
            "k": k,
            "receiver": receiver_name,
            "m": m,
            "tau": tau,
        },
    )
    print(f"Pi encoder time: {encoder_ms:.2f} ms")
    print("Semantic response:", semantic_result)
    if fallback_result is not None:
        print("JPEG fallback response:", fallback_result)
    print("Final prediction:", final_prediction)
    print(f"Nominal payload bits: {8 * k + 8 * len(jpeg_payload)}")
    print("SNR/load/capacity are supplied scenarios, not live measurements.")
    print("AWGN, packet loss, and JPEG threshold behavior are simulated.")


if __name__ == "__main__":
    main()
