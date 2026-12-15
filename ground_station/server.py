"""Ground-station demo server.

HTTP is the real LAN transport. AWGN, semantic packet loss, and the JPEG
threshold erasure are simulated here; this is not an RF channel emulator.
"""
import argparse
import base64
import binascii
import json
import math
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from semantic_comm.onnx_receiver import OnnxReceiver  # noqa: E402

CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)
MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
STD = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32)
RECEIVER_KINDS = ("plain", "plain_wide", "cvae", "cvae_fb")


def preprocess_image(image):
    image = image.convert("RGB").resize((32, 32))
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - MEAN) / STD
    return np.transpose(array, (2, 0, 1))[None].astype(np.float32)


def load_models(model_root):
    """Load calibrated receiver variants and the full encoder for JPEG fallback."""
    pi_dir = model_root / "pi_export"
    receiver_dir = model_root / "receiver_export"

    models = {"receivers": {}, "full_encoder": None}

    for encoder in ("small", "full"):
        for receiver_kind in RECEIVER_KINDS:
            path = receiver_dir / f"receiver_{receiver_kind}_{encoder}.onnx"
            if path.exists():
                models["receivers"][(encoder, receiver_kind)] = OnnxReceiver(path)

    encoder_path = pi_dir / "encoder_full.onnx"
    if encoder_path.exists():
        models["full_encoder"] = ort.InferenceSession(
            str(encoder_path),
            providers=["CPUExecutionProvider"],
        )

    if not models["receivers"]:
        raise FileNotFoundError(
            f"No receiver ONNX models found under {receiver_dir}"
        )
    if models["full_encoder"] is None:
        raise FileNotFoundError(f"Full encoder not found: {encoder_path}")

    return models


def make_handler(models, jpeg_threshold_snr_db=0.0):
    class Handler(BaseHTTPRequestHandler):
        def send_json(self, status, result):
            body = json.dumps(result).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def read_json(self):
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                raise ValueError("Invalid Content-Length")

            if length <= 0 or length > 20_000_000:
                raise ValueError("Request body is empty or too large")

            try:
                return json.loads(self.rfile.read(length))
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                raise ValueError("Request body must be valid JSON") from exc

        def do_GET(self):
            if self.path != "/health":
                self.send_json(404, {"error": "Use GET /health"})
                return

            self.send_json(200, {
                "status": "ready",
                "receivers": [
                    f"{encoder}/{kind}"
                    for encoder, kind in sorted(models["receivers"])
                ],
                "jpeg_fallback": models["full_encoder"] is not None,
                "channel": "simulated AWGN and packet-loss settings",
            })

        def do_POST(self):
            route = self.path.split("?", 1)[0]
            try:
                payload = self.read_json()
                if route in ("/predict", "/semantic"):
                    self.handle_semantic(payload)
                elif route == "/jpeg":
                    self.handle_jpeg(payload)
                else:
                    self.send_json(404, {"error": "Use POST /predict or POST /jpeg"})
            except (ValueError, KeyError, TypeError) as exc:
                self.send_json(400, {"error": str(exc)})
            except Exception as exc:
                self.send_json(500, {
                    "error": f"{type(exc).__name__}: {exc}"
                })

        def handle_semantic(self, payload):
            encoder = str(payload["encoder"])
            receiver_kind = str(payload.get("receiver", "plain"))
            k = int(payload["k"])
            m = int(payload.get("m", 1))
            snr_db = float(payload["snr_db"])
            tau = float(payload["tau"])
            packet_loss = float(payload.get("packet_loss", 0.0))
            seed = int(payload.get("seed", 42))

            if encoder not in ("small", "full"):
                raise ValueError("encoder must be 'small' or 'full'")
            if receiver_kind not in RECEIVER_KINDS:
                raise ValueError(f"receiver must be one of {RECEIVER_KINDS}")
            if (encoder, receiver_kind) not in models["receivers"]:
                raise ValueError(
                    f"Receiver model is missing: {receiver_kind}/{encoder}"
                )
            if not 1 <= k <= 64:
                raise ValueError("k must be between 1 and 64")
            if m not in (1, 2, 4, 8):
                raise ValueError("m must be one of 1, 2, 4, 8")
            if not 0.0 <= tau <= 1.0:
                raise ValueError("tau must be between 0 and 1")
            if not 0.0 <= packet_loss <= 1.0:
                raise ValueError("packet_loss must be between 0 and 1")

            raw_codes = payload["symbols_u8"]
            codes = np.asarray(raw_codes)
            if codes.ndim != 1 or len(codes) != k:
                raise ValueError(f"symbols_u8 must contain exactly k={k} values")
            if not np.issubdtype(codes.dtype, np.number):
                raise ValueError("symbols_u8 values must be integers from 0 to 255")
            if np.any(codes < 0) or np.any(codes > 255):
                raise ValueError("symbols_u8 values must be between 0 and 255")

            # Decode the 8-bit quantization used by the Pi sender.
            active = (codes.astype(np.float32) / 127.5) - 1.0

            # Simulated packet erasure and AWGN. Total-power noise follows the
            # project's receiver input contract: variance 1/(64 * SNR_linear).
            rng = np.random.default_rng(seed)
            dropped = bool(rng.random() < packet_loss)
            if dropped:
                print(
                    f"[semantic-rx] PACKET DROPPED | SNR={snr_db:.1f}dB "
                    f"loss={packet_loss:.0%} E={encoder} k={k}/64 bits={8*k} "
                    f"receiver={receiver_kind} m={m} tau={tau:.3f}",
                    flush=True,
                )
                self.send_json(200, {
                    "accepted": False,
                    "prediction": "REJECT",
                    "confidence": 0.0,
                    "packet_dropped": True,
                    "fallback_required": True,
                    "encoder": encoder,
                    "receiver": receiver_kind,
                    "k": k,
                    "m": m,
                    "tau": tau,
                    "snr_db": snr_db,
                    "channel_note": "Packet loss was simulated by the server.",
                })
                return

            noise_std = math.sqrt(1.0 / (64.0 * (10.0 ** (snr_db / 10.0))))
            active = active + rng.normal(0.0, noise_std, size=k).astype(np.float32)
            received = np.zeros((1, 64), dtype=np.float32)
            received[0, :k] = active

            probabilities, confidence = models["receivers"][
                (encoder, receiver_kind)
            ].predict(received, m=m, seed=seed, snr_db=snr_db)

            class_id = int(probabilities[0].argmax())
            confidence_value = float(confidence[0])
            accepted = confidence_value >= tau


            print(
                f"[semantic-rx] SNR={snr_db:.1f}dB loss={packet_loss:.0%} "
                f"E={encoder} k={k}/64 bits={8*k} receiver={receiver_kind} m={m} "
                f"tau={tau:.3f} symbols_u8={codes.astype(int).tolist()} "
                f"raw={CLASSES[class_id]} confidence={confidence_value:.3f} "
                f"accepted={accepted} fallback_required={not accepted}",
                flush=True,
            )

            self.send_json(200, {
                "accepted": accepted,
                "prediction": CLASSES[class_id] if accepted else "REJECT",
                "raw_prediction": CLASSES[class_id],
                "confidence": confidence_value,
                "packet_dropped": False,
                "fallback_required": not accepted,
                "encoder": encoder,
                "receiver": receiver_kind,
                "k": k,
                "m": m,
                "tau": tau,
                "snr_db": snr_db,
                "semantic_payload_bits": 8 * k,
                "channel_note": "AWGN was simulated by the server.",
            })

        def handle_jpeg(self, payload):
            """Decode a JPEG fallback and classify it using the full encoder."""
            snr_db = float(payload["snr_db"])
            seed = int(payload.get("seed", 42))
            jpeg_b64 = payload["jpeg_b64"]

            try:
                jpeg_bytes = base64.b64decode(jpeg_b64, validate=True)
                image = Image.open(BytesIO(jpeg_bytes)).convert("RGB")
            except (binascii.Error, OSError) as exc:
                raise ValueError("jpeg_b64 must contain a valid base64 JPEG") from exc

            # Match the project's documented JPEG hard-threshold approximation:
            # all blocks erase below the threshold; otherwise they pass.
            if snr_db < jpeg_threshold_snr_db:
                self.send_json(200, {
                    "prediction": "REJECT",
                    "packet_dropped": True,
                    "fallback_status": "threshold_erasure",
                    "jpeg_bytes": len(jpeg_bytes),
                    "jpeg_bits": 8 * len(jpeg_bytes),
                    "snr_db": snr_db,
                    "channel_note": "JPEG threshold approximation; not LDPC.",
                })
                return

            encoder = models["full_encoder"]
            latent = encoder.run(
                ["latent"],
                {encoder.get_inputs()[0].name: preprocess_image(image)},
            )[0]

            # JPEG fallback uses the full 64-value semantic representation
            # after the image has crossed the HTTP LAN link.
            active = latent[0].astype(np.float32)
            power = float(np.sum(active * active))
            active = active / math.sqrt(max(power, 1e-8))
            quantized = np.rint(
                (np.clip(active, -1.0, 1.0) + 1.0) * 127.5
            ) / 127.5 - 1.0

            rng = np.random.default_rng(seed)
            noise_std = math.sqrt(1.0 / (64.0 * (10.0 ** (snr_db / 10.0))))
            received = (
                quantized
                + rng.normal(0.0, noise_std, size=64).astype(np.float32)
            ).reshape(1, 64)

            receiver = models["receivers"][("full", "plain")]
            probabilities, confidence = receiver.predict(
                received, m=1, seed=seed, snr_db=snr_db
            )
            class_id = int(probabilities[0].argmax())

            self.send_json(200, {
                "prediction": CLASSES[class_id],
                "confidence": float(confidence[0]),
                "packet_dropped": False,
                "fallback_status": "jpeg_threshold_approximation",
                "jpeg_bytes": len(jpeg_bytes),
                "jpeg_bits": 8 * len(jpeg_bytes),
                "snr_db": snr_db,
                "channel_note": "JPEG threshold approximation; not LDPC.",
            })

        def log_message(self, format_string, *args):
            print(f"[ground-station] {self.address_string()} - {format_string % args}")

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="checkpoints")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--jpeg-threshold-snr-db", type=float, default=0.0)
    args = parser.parse_args()

    model_root = Path(args.models)
    if not model_root.is_absolute():
        model_root = ROOT / model_root

    models = load_models(model_root)
    handler = make_handler(models, args.jpeg_threshold_snr_db)
    server = ThreadingHTTPServer((args.host, args.port), handler)

    print(f"Ground-station demo server listening on {args.host}:{args.port}")
    print(f"Models loaded from: {model_root}")
    print("HTTP is real LAN transport; channel noise and loss are simulated.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
