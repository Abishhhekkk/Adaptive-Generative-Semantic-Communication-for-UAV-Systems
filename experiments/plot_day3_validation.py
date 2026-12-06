"""Plot Day 3 validation policy comparisons into presentation-ready PNGs."""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt

POLICIES = (
    "adaptive_controller",
    "fixed_full_k64",
    "fixed_small_k16",
    "simple_threshold",
    "oracle_upper_bound",
)
COLORS = {
    "adaptive_controller": "#1769aa",
    "fixed_full_k64": "#e67e22",
    "fixed_small_k16": "#2e8b57",
    "simple_threshold": "#8e44ad",
    "oracle_upper_bound": "#c0392b",
}


def read_rows(path):
    with Path(path).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--summary", type=Path,
        default=Path("results/day3_validation_final/packet_loss/0p00/policy_comparison/policy_comparison_validation_summary.csv"),
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("results/day3_validation_final/plots"),
    )
    args = parser.parse_args()
    rows = read_rows(args.summary)
    if not rows:
        raise SystemExit(f"No policy rows in {args.summary}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    plots = (
        ("accuracy_rejects_wrong", "matched_jpeg_accuracy",
         "Validation accuracy by SNR", "Accuracy", "day3_accuracy_vs_snr.png"),
        ("mean_bits_per_image", "matched_jpeg_mean_bits",
         "Transmitted bits by SNR", "Mean bits per image", "day3_bits_vs_snr.png"),
    )
    for metric, jpeg_metric, title, ylabel, filename in plots:
        fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
        conditions = (
            ("normal", "accuracy"), ("normal", "latency"),
            ("high", "accuracy"), ("high", "latency"),
        )
        for ax, (load, priority) in zip(axes.flat, conditions):
            subset = [
                row for row in rows
                if row["load"] == load and row["priority"] == priority
            ]
            for capacity, style in (("constrained", "-"), ("roomy", "--")):
                for policy in POLICIES:
                    points = sorted(
                        (
                            (float(row["snr_db"]), float(row[metric]))
                            for row in subset
                            if row.get("receiver_capacity") == capacity
                            and row.get("policy") == policy
                            and row.get(metric, "") not in ("", "nan")
                        ),
                        key=lambda item: item[0],
                    )
                    if points:
                        ax.plot(
                            [point[0] for point in points],
                            [point[1] for point in points],
                            marker="o",
                            linestyle=style,
                            color=COLORS[policy],
                            label=f"{policy} ({capacity})",
                        )
                jpeg_points = sorted(
                    (
                        (float(row["snr_db"]), float(row[jpeg_metric]))
                        for row in subset
                        if row.get("receiver_capacity") == capacity
                        and row.get("policy") == "adaptive_controller"
                        and row.get(jpeg_metric, "") not in ("", "nan")
                    ),
                    key=lambda item: item[0],
                )
                if jpeg_points:
                    ax.plot(
                        [point[0] for point in jpeg_points],
                        [point[1] for point in jpeg_points],
                        marker="x",
                        linestyle=":",
                        color="#555555",
                        label=f"matched-bit JPEG ({capacity})",
                    )
            ax.set_title(f"{load} Pi load / {priority} priority")
            ax.set_xlabel("SNR (dB)")
            ax.set_ylabel(ylabel)
            ax.grid(True, alpha=0.25)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8)
        fig.suptitle(title)
        fig.tight_layout(rect=(0, 0.12, 1, 0.95))
        output = args.output_dir / filename
        fig.savefig(output, dpi=180)
        plt.close(fig)
        print(f"Saved {output}")


if __name__ == "__main__":
    main()
