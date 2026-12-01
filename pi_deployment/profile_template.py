"""Record real Raspberry Pi profiling measurements as JSON Lines."""
import json
from pathlib import Path


def write_measurement(path, record):
    required = {
        "encoder", "warmup_runs", "measured_runs", "median_ms", "p95_ms",
        "cpu_load", "memory_mb", "energy_method",
    }
    missing = required - record.keys()
    if missing:
        raise ValueError(f"Missing fields: {sorted(missing)}")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")


if __name__ == "__main__":
    print("Profiling is a template; record actual Raspberry Pi measurements.")
