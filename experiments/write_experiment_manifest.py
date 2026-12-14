"""Write a reproducibility manifest without opening CIFAR-10 images.

The manifest fingerprints local model artifacts, controller tables, configuration,
and summary outputs. It reads final-run metadata/results if present, but never loads
the dataset or per-image test data.
"""
import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_record(path):
    path = Path(path)
    return {
        "path": path.relative_to(ROOT).as_posix(),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def git_value(*args):
    result = subprocess.run(
        ["git", "-C", str(ROOT), *args],
        capture_output=True, text=True, check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def records_for_globs(patterns, exclude=()):
    found = {}
    excluded = set(exclude)
    for pattern in patterns:
        for path in ROOT.glob(pattern):
            if path.is_file() and path.relative_to(ROOT).as_posix() not in excluded:
                found[path.relative_to(ROOT).as_posix()] = file_record(path)
    return [found[key] for key in sorted(found)]


def table_summary(paths):
    summaries = []
    for path in paths:
        if not path.is_file():
            continue
        import csv
        with path.open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        summaries.append({
            **file_record(path),
            "rows": len(rows),
            "columns": list(rows[0].keys()) if rows else [],
            "lookup_axes": [
                key for key in ("snr_db", "load", "priority", "receiver_capacity")
                if any(row.get(key) not in (None, "") for row in rows)
            ],
            "receiver_capacity_values": sorted({
                row["receiver_capacity"] for row in rows
                if row.get("receiver_capacity")
            }),
            "validation_split_values": sorted({
                row.get("validation_data_split") or row.get("split")
                for row in rows
                if row.get("validation_data_split") or row.get("split")
            }),
            "m_values": sorted({int(row["m"]) for row in rows if row.get("m")}),
            "receiver_values": sorted({row["receiver"] for row in rows if row.get("receiver")}),
        })
    return summaries


def main():
    parser = argparse.ArgumentParser(
        description="Fingerprint experiment code, artifacts, tables, and result summaries."
    )
    parser.add_argument("--output", type=Path, default=ROOT / "results/experiment_manifest.json")
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    config_path = ROOT / "configs/config.yaml"
    test_dir = ROOT / "results/final_test_once"
    metadata_path = test_dir / "run_metadata.json"
    test_summary_path = test_dir / "adaptive_test_summary.csv"
    final_metadata = None
    if metadata_path.is_file():
        try:
            final_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            final_metadata = {"read_error": "Could not parse final-test metadata."}

    table_paths = [
        ROOT / "results/controller_table_tau_tuned_candidate.csv",
        ROOT / "results/controller_table_calibrated_candidate.csv",
        ROOT / "results/controller_table_candidate.csv",
        ROOT / "results/controller_table_capacity_candidate.csv",
    ]
    status = git_value("status", "--short", "--untracked-files=all")
    branch = git_value("branch", "--show-current")
    commit = git_value("rev-parse", "HEAD")

    manifest = {
        "manifest_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "code": {
            "branch": branch,
            "commit": commit,
            "working_tree_status": status,
        },
        "config": file_record(config_path) if config_path.is_file() else None,
        "receiver_model_versions": (
            file_record(ROOT / "results/receiver/model_versions.json")
            if (ROOT / "results/receiver/model_versions.json").is_file() else None
        ),
        "data_protocol": {
            "dataset": "CIFAR-10",
            "training_validation_partition": "official training partition only",
            "split": "torch.randperm(50000, generator=Generator().manual_seed(42)); first 5000 indices are validation; remaining 45000 are training",
            "balanced_validation_sampling": "select first requested number per class in validation-index order",
            "documented_packet_loss_sweep_sample": "100 per class (1000 total), explicitly passed; adaptive validation evaluator itself defaults to 10 per class",
            "manifest_opened_dataset_images": False,
            "test_protocol_note": "Earlier exploratory batch scripts used the CIFAR-10 test partition before the later full run; this is not a pristine untouched holdout. Do not tune on or rerun the test partition.",
        },
        "randomness": {
            "default_seed": 42,
            "per_image_channel_seed": "42 + CIFAR-10 dataset index",
        },
        "channel_and_accounting": {
            "snr_grid_db": [-5, 0, 5, 10, 15, 20],
            "k_grid": [16, 32, 48, 64],
            "quantization_bits_per_active_coordinate": 8,
            "power_rule": "normalize the active k-dimensional semantic vector to unit total power before quantization",
            "noise_rule": "noise standard deviation sqrt(1 / (64 * 10^(SNR_dB/10))) on active coordinates after quantization; zero-pad to 64",
            "packet_loss": "controlled Bernoulli scenario; the final full run used probability 0",
            "semantic_payload_bits": "8 * k; receiver compute budget m does not multiply transmitted bits",
            "jpeg_baseline": "quality-75 JPEG with hard packet erasure below 0 dB; not LDPC; FEC overhead excluded",
        },
        "controller": {
            "base_runtime_lookup_inputs": [
                "SNR scenario",
                "configured Pi-load category (normal/high)",
                "mission priority (accuracy/latency)",
            ],
            "capacity_aware_validation_candidate_inputs": [
                "SNR scenario",
                "configured Pi-load category (normal/high)",
                "mission priority (accuracy/latency)",
                "configured receiver-capacity scenario (constrained/roomy)",
            ],
            "outputs": [
                "encoder E",
                "semantic dimension k",
                "receiver type",
                "receiver compute budget m",
                "confidence threshold tau",
            ],
            "base_table_axes": "24 rows: 6 SNR values x 2 Pi-load categories x 2 priorities",
            "capacity_candidate_axes": "48 rows: base table axes x 2 configured receiver-capacity scenarios",
            "receiver_capacity_scope": "The capacity-aware table is a validation candidate using configured latency/RSS budgets over an Ubuntu/WSL CPU reference profile; it is not live ground-station sensing.",
            "packet_loss_input": "packet loss is a controlled channel scenario, not a lookup-table axis",
            "live_sensing": False,
            "deployment_boundary": "The Pi demo selects only by SNR/load/priority and currently executes encoder plus receiver locally. The capacity-aware table is evaluated offline; no separate ground-station service or physical RF link is implemented.",
        },
        "artifacts": records_for_globs([
            "checkpoints/*.pt",
            "checkpoints/receivers/*.pt",
            "checkpoints/pi_export/*.onnx",
            "checkpoints/pi_export/*.onnx.data",
            "checkpoints/receiver_export/*.onnx",
            "checkpoints/receiver_export/receiver_meta.json",
        ]),
        "controller_tables": table_summary(table_paths),
        "measurement_summaries": records_for_globs([
            "results/*summary*.csv",
            "results/receiver/*summary*.csv",
            "results/pi_profile_pi3b.csv",
            "results/pi_adaptive_stress_summary.md",
            "checkpoints/pi_export/pi_profile.csv",
            "checkpoints/pi_export/pi_adaptive_profile.csv",
        ]),
        "day3_validation_outputs": records_for_globs([
            "results/day3_validation_final/**/*.csv",
            "results/day3_validation_final/**/*.svg",
        ]),
        "final_test_record": {
            "manifest_opened_test_images": False,
            "metadata": final_metadata,
            "metadata_file": file_record(metadata_path) if metadata_path.is_file() else None,
            "summary_file": file_record(test_summary_path) if test_summary_path.is_file() else None,
            "do_not_repeat": True,
        },
    }

    output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote experiment manifest: {output}")
    print(f"Git branch/commit: {branch or 'unknown'} / {commit or 'unknown'}")
    print(f"Hashed model/artifact files: {len(manifest['artifacts'])}")
    print(f"Controller table files found: {len(manifest['controller_tables'])}")
    print("No CIFAR-10 images were opened.")


if __name__ == "__main__":
    main()
