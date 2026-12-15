"""Small, token-protected LAN agent that lets the dashboard run the Pi sender.

Place this beside send_to_ground.py on the Raspberry Pi. It exposes only
health, bounded stress-ng controls, and the existing image-transmission flow.
"""
from __future__ import annotations

import argparse
import ast
import base64
import binascii
import hmac
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse


MAX_BODY_BYTES = 12_000_000
MAX_IMAGE_BYTES = 8 * 1024 * 1024
ALLOWED_SNR = (-5, 0, 5, 10, 15, 20)
ALLOWED_LOADS = ("normal", "high")
ALLOWED_PRIORITIES = ("accuracy", "latency")
ALLOWED_CAPACITIES = ("constrained", "roomy")
ALLOWED_IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")


def cpu_times() -> tuple[int, int] | None:
    """Return total and idle Linux CPU jiffies, or None on other platforms."""
    try:
        with open("/proc/stat", "r", encoding="ascii") as stat_file:
            fields = stat_file.readline().split()
        if not fields or fields[0] != "cpu":
            return None
        values = [int(value) for value in fields[1:]]
        idle = values[3] + (values[4] if len(values) > 4 else 0)
        return sum(values), idle
    except (OSError, ValueError, IndexError):
        return None


def cpu_percent_between(start: tuple[int, int] | None,
                        end: tuple[int, int] | None) -> float | None:
    if start is None or end is None:
        return None
    total = end[0] - start[0]
    idle = end[1] - start[1]
    if total <= 0:
        return None
    return round(max(0.0, min(100.0, 100.0 * (1.0 - idle / total))), 1)


class AgentState:
    def __init__(self, sender: Path, models: str, table: str, ground_server: str):
        self.sender = sender
        self.models = models
        self.table = table
        self.ground_server = ground_server.rstrip("/")
        self.stress_process: subprocess.Popen | None = None
        self.stress_workers: int | None = None
        self.stress_seconds: int | None = None
        self.lock = threading.Lock()
        self.run_lock = threading.Lock()
        self.stress_ng = shutil.which("stress-ng")

    def stress_status(self) -> dict:
        with self.lock:
            active = self.stress_process is not None and self.stress_process.poll() is None
            if not active:
                self.stress_process = None
                self.stress_workers = None
                self.stress_seconds = None
            return {
                "active": active,
                "workers": self.stress_workers,
                "seconds": self.stress_seconds,
                "available": self.stress_ng is not None,
            }

    def start_stress(self, workers: int, seconds: int) -> dict:
        if self.stress_ng is None:
            raise RuntimeError("stress-ng is not installed on the Pi")
        if workers not in (1, 2, 3):
            raise ValueError("workers must be 1, 2, or 3")
        if seconds not in (15, 30, 45, 60):
            raise ValueError("seconds must be 15, 30, 45, or 60")
        with self.lock:
            if self.stress_process is not None and self.stress_process.poll() is None:
                raise ValueError("A Pi stress workload is already running")
            self.stress_process = subprocess.Popen(
                [self.stress_ng, "--cpu", str(workers), "--timeout", f"{seconds}s",
                 "--quiet", "--metrics-brief"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            self.stress_workers = workers
            self.stress_seconds = seconds
            return self.stress_status_unlocked()

    def stop_stress(self) -> dict:
        with self.lock:
            process = self.stress_process
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=2)
            self.stress_process = None
            self.stress_workers = None
            self.stress_seconds = None
            return self.stress_status_unlocked()

    def stress_status_unlocked(self) -> dict:
        active = self.stress_process is not None and self.stress_process.poll() is None
        return {
            "active": active,
            "workers": self.stress_workers,
            "seconds": self.stress_seconds,
            "available": self.stress_ng is not None,
        }


def parse_printed_dict(output: str, prefix: str) -> dict | None:
    for line in output.splitlines():
        if line.startswith(prefix):
            try:
                value = ast.literal_eval(line[len(prefix):].strip())
                return value if isinstance(value, dict) else None
            except (SyntaxError, ValueError):
                return None
    return None


def parse_float(output: str, pattern: str) -> float | None:
    match = re.search(pattern, output)
    return float(match.group(1)) if match else None


def make_handler(state: AgentState, token: str):
    class Handler(BaseHTTPRequestHandler):
        server_version = "SemanticPiAgent/1.0"

        def send_json(self, status: int, body: dict):
            encoded = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(encoded)

        def read_json(self) -> dict:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError as exc:
                raise ValueError("Invalid Content-Length") from exc
            if length <= 0 or length > MAX_BODY_BYTES:
                raise ValueError("Request body is empty or exceeds the 12 MB limit")
            try:
                value = json.loads(self.rfile.read(length))
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                raise ValueError("Request body must be valid JSON") from exc
            if not isinstance(value, dict):
                raise ValueError("Request body must be a JSON object")
            return value

        def authorized(self) -> bool:
            supplied = self.headers.get("X-Demo-Token", "")
            return bool(supplied) and hmac.compare_digest(supplied, token)

        def do_GET(self):
            if self.path != "/health":
                self.send_json(404, {"error": "Use GET /health"})
                return
            self.send_json(200, {
                "status": "ready",
                "device": "Raspberry Pi",
                "cpu_utilization_percent": self.sample_cpu(),
                "stress": state.stress_status(),
                "ground_station": state.ground_server,
            })

        @staticmethod
        def sample_cpu() -> float | None:
            start = cpu_times()
            time.sleep(0.12)
            return cpu_percent_between(start, cpu_times())

        def do_POST(self):
            route = self.path.split("?", 1)[0]
            if route not in ("/run", "/stress"):
                self.send_json(404, {"error": "Use POST /run or POST /stress"})
                return
            if not self.authorized():
                self.send_json(401, {"error": "Missing or invalid X-Demo-Token"})
                return
            try:
                payload = self.read_json()
                if route == "/run":
                    self.handle_run(payload)
                else:
                    self.handle_stress(payload)
            except ValueError as exc:
                self.send_json(400, {"error": str(exc)})
            except RuntimeError as exc:
                self.send_json(503, {"error": str(exc)})
            except Exception as exc:
                self.send_json(500, {"error": f"{type(exc).__name__}: {exc}"})

        def handle_stress(self, payload: dict):
            action = payload.get("action")
            if action == "start":
                try:
                    workers = int(payload.get("workers", 2))
                    seconds = int(payload.get("seconds", 30))
                except (TypeError, ValueError) as exc:
                    raise ValueError("workers and seconds must be integers") from exc
                result = state.start_stress(workers, seconds)
            elif action == "stop":
                result = state.stop_stress()
            else:
                raise ValueError("action must be 'start' or 'stop'")
            result["cpu_utilization_percent"] = self.sample_cpu()
            self.send_json(200, result)

        def handle_run(self, payload: dict):
            if not state.run_lock.acquire(blocking=False):
                raise ValueError("A transmission is already running on the Pi")
            try:
                self.run_sender(payload)
            finally:
                state.run_lock.release()

        def run_sender(self, payload: dict):
            try:
                image_bytes = base64.b64decode(payload["image_b64"], validate=True)
            except (KeyError, binascii.Error, TypeError) as exc:
                raise ValueError("image_b64 must contain a base64-encoded image") from exc
            if not image_bytes or len(image_bytes) > MAX_IMAGE_BYTES:
                raise ValueError("Image must be between 1 byte and 8 MB")

            image_name = Path(str(payload.get("image_name", "mission.png"))).name
            suffix = Path(image_name).suffix.lower()
            if suffix not in ALLOWED_IMAGE_SUFFIXES:
                raise ValueError("Image must be PNG or JPEG")
            try:
                snr_db = int(payload.get("snr_db", 10))
                seed = int(payload.get("seed", 42))
                packet_loss = float(payload.get("packet_loss", 0.0))
            except (TypeError, ValueError) as exc:
                raise ValueError("SNR, seed, and packet loss values are invalid") from exc
            if snr_db not in ALLOWED_SNR:
                raise ValueError(f"SNR must be one of {ALLOWED_SNR}")
            if payload.get("load") not in ALLOWED_LOADS:
                raise ValueError("load must be normal or high")
            if payload.get("priority") not in ALLOWED_PRIORITIES:
                raise ValueError("priority must be accuracy or latency")
            if payload.get("receiver_capacity") not in ALLOWED_CAPACITIES:
                raise ValueError("receiver_capacity must be constrained or roomy")
            if not 0.0 <= packet_loss <= 1.0:
                raise ValueError("packet_loss must be between 0 and 1")
            if not state.sender.is_file():
                raise RuntimeError(f"Pi sender script not found: {state.sender}")

            with tempfile.TemporaryDirectory(prefix="aerosem-") as temp_dir:
                image_path = Path(temp_dir) / f"mission{suffix}"
                image_path.write_bytes(image_bytes)
                command = [
                    sys.executable, str(state.sender),
                    "--server", state.ground_server,
                    "--image", str(image_path),
                    "--models", state.models,
                    "--table", state.table,
                    "--snr-db", str(snr_db),
                    "--load", str(payload["load"]),
                    "--priority", str(payload["priority"]),
                    "--receiver-capacity", str(payload["receiver_capacity"]),
                    "--packet-loss", str(packet_loss),
                    "--seed", str(seed),
                ]
                cpu_start = cpu_times()
                started = time.perf_counter()
                try:
                    completed = subprocess.run(
                        command,
                        capture_output=True,
                        text=True,
                        timeout=110,
                        check=False,
                    )
                except subprocess.TimeoutExpired as exc:
                    raise RuntimeError("Pi transmission timed out after 110 seconds") from exc
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                cpu_end = cpu_times()
                stdout = completed.stdout or ""
                stderr = completed.stderr or ""
                if completed.returncode != 0:
                    message = stderr.strip() or stdout.strip() or "Pi sender failed"
                    raise RuntimeError(message[-3000:])

                controller = parse_printed_dict(stdout, "Controller row:")
                semantic = parse_printed_dict(stdout, "Semantic response:")
                fallback = parse_printed_dict(stdout, "JPEG fallback response:")
                final_match = re.search(r"^Final prediction:\s*(.+)$", stdout, re.MULTILINE)
                bits = parse_float(
                    stdout, r"^Nominal payload bits(?: sent)?:\s*([0-9.]+)\s*$"
                )
                encoder_ms = parse_float(stdout, r"^Pi encoder time:\s*([0-9.]+)\s*ms\s*$")

                self.send_json(200, {
                    "status": "ok",
                    "image_name": image_name,
                    "controller": controller,
                    "semantic": semantic,
                    "fallback": fallback,
                    "final_prediction": final_match.group(1).strip() if final_match else "Unknown",
                    "encoder_ms": round(encoder_ms, 2) if encoder_ms is not None else None,
                    "total_pi_to_ground_ms": round(elapsed_ms, 2),
                    "nominal_bits": int(bits) if bits is not None else None,
                    "cpu_utilization_during_percent": cpu_percent_between(cpu_start, cpu_end),
                    "stress": state.stress_status(),
                    "stdout": stdout[-6000:],
                    "channel_note": (
                        "HTTP is real LAN transport. SNR, AWGN, packet loss, "
                        "and JPEG threshold behavior are simulated."
                    ),
                })

        def log_message(self, format_string, *args):
            print(f"[pi-agent] {self.address_string()} - {format_string % args}")

    return Handler


def main():
    parser = argparse.ArgumentParser(description="Adaptive Semantic Communication Pi dashboard agent")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--ground-server", required=True,
                        help="Ground-station URL, e.g. http://10.0.0.118:8765")
    parser.add_argument("--models", default="~/pi_export")
    parser.add_argument("--table", default="~/pi_export/controller_table_capacity_candidate.csv")
    parser.add_argument("--sender", default=str(Path(__file__).with_name("send_to_ground.py")))
    parser.add_argument("--token", default=os.environ.get("PI_AGENT_TOKEN", ""))
    args = parser.parse_args()

    parsed_url = urlparse(args.ground_server)
    if parsed_url.scheme not in ("http", "https") or not parsed_url.netloc:
        parser.error("--ground-server must be an http(s) URL")
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    sender = Path(args.sender).expanduser().resolve()
    if not sender.is_file():
        parser.error(f"Pi sender script not found: {sender}")

    token = args.token or secrets.token_urlsafe(24)
    state = AgentState(
        sender=sender,
        models=str(Path(args.models).expanduser()),
        table=str(Path(args.table).expanduser()),
        ground_server=args.ground_server,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state, token))
    server.daemon_threads = True
    print(f"Semantic communication Pi agent listening on {args.host}:{args.port}")
    print(f"Ground station: {state.ground_server}")
    print(f"Dashboard access token: {token}")
    print("Keep this agent on a trusted private LAN; stop it with Ctrl+C.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Pi agent.")
    finally:
        state.stop_stress()
        server.server_close()


if __name__ == "__main__":
    main()
