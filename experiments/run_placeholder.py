"""Create an empty metrics CSV schema; this does not run an experiment."""
import csv
from pathlib import Path
import yaml


def main():
    config = yaml.safe_load(Path("configs/config.yaml").read_text(encoding="utf-8"))
    out_dir = Path(config["results"]["directory"])
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "metrics_template.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([
            "seed", "split", "encoder", "k", "bits_per_image", "snr_db",
            "packet_loss_probability", "m", "tau", "accuracy", "coverage",
            "latency_ms", "pi_energy_j", "notes",
        ])
    print("Created an empty metrics schema; no model or experiment was run.")


if __name__ == "__main__":
    main()
