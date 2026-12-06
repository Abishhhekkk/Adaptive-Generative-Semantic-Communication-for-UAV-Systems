"""Create dependency-free SVG plots from the Day 3 validation summary."""
import argparse
import csv
import math
from pathlib import Path
from xml.sax.saxutils import escape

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
CONDITIONS = (
    ("normal", "accuracy"),
    ("normal", "latency"),
    ("high", "accuracy"),
    ("high", "latency"),
)


def read_rows(path):
    with Path(path).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def finite(row, column):
    try:
        value = float(row.get(column, ""))
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def svg_plot(rows, metric, jpeg_metric, title, ylabel):
    width, height = 1280, 860
    values = [
        value
        for row in rows
        for column in (metric, jpeg_metric)
        if (value := finite(row, column)) is not None
    ]
    if not values:
        raise ValueError(f"No numeric values found for {metric}")
    if metric == "accuracy_rejects_wrong":
        y0 = max(0.0, min(values) - 0.04)
        y1 = min(1.0, max(values) + 0.04)
        if y1 - y0 < 0.08:
            y0 = max(0.0, y0 - 0.04)
            y1 = min(1.0, y1 + 0.04)
        y_ticks = [y0 + (y1 - y0) * i / 4 for i in range(5)]
        tick_text = lambda value: f"{value:.0%}"
    else:
        y0 = 0.0
        y1 = math.ceil(max(values) / 1000.0) * 1000.0
        if y1 <= 0:
            y1 = 1000.0
        y_ticks = [y1 * i / 4 for i in range(5)]
        tick_text = lambda value: f"{value:.0f}"

    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#222} .grid{stroke:#d8dce2;stroke-width:1} .axis{stroke:#333;stroke-width:1.3}</style>',
        f'<text x="{width/2}" y="34" text-anchor="middle" font-size="23" font-weight="bold">{escape(title)}</text>',
    ]

    legend = {}
    for panel_index, (load, priority) in enumerate(CONDITIONS):
        col, row_index = panel_index % 2, panel_index // 2
        panel_x, panel_y = 55 + col * 620, 60 + row_index * 345
        panel_w, panel_h = 575, 305
        left, right = panel_x + 58, panel_x + panel_w - 18
        top, bottom = panel_y + 35, panel_y + panel_h - 48
        elements.append(
            f'<text x="{panel_x+5}" y="{panel_y+20}" font-size="16" font-weight="bold">{escape(load.title())} Pi load / {escape(priority.title())} priority</text>'
        )
        for tick in y_ticks:
            y = bottom - (tick - y0) / (y1 - y0) * (bottom - top)
            elements.append(f'<line class="grid" x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}"/>')
            elements.append(f'<text x="{left-8}" y="{y+4:.1f}" text-anchor="end" font-size="11">{escape(tick_text(tick))}</text>')
        for snr in (-5, 0, 5, 10, 15, 20):
            x = left + (snr + 5) / 25 * (right - left)
            elements.append(f'<line class="grid" x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{bottom}"/>')
            elements.append(f'<text x="{x:.1f}" y="{bottom+17}" text-anchor="middle" font-size="11">{snr}</text>')
        elements.append(f'<line class="axis" x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}"/>')
        elements.append(f'<line class="axis" x1="{left}" y1="{top}" x2="{left}" y2="{bottom}"/>')
        elements.append(f'<text x="{(left+right)/2:.1f}" y="{bottom+37}" text-anchor="middle" font-size="12">SNR (dB)</text>')

        subset = [r for r in rows if r.get("load") == load and r.get("priority") == priority]
        for capacity, dash in (("constrained", ""), ("roomy", "8,5")):
            for policy in POLICIES:
                points = sorted(
                    (
                        (float(r["snr_db"]), value)
                        for r in subset
                        if r.get("receiver_capacity") == capacity
                        and r.get("policy") == policy
                        and (value := finite(r, metric)) is not None
                    ),
                    key=lambda point: point[0],
                )
                if not points:
                    continue
                coords = []
                for snr, value in points:
                    x = left + (snr + 5) / 25 * (right - left)
                    y = bottom - (value - y0) / (y1 - y0) * (bottom - top)
                    coords.append((x, y))
                d = " ".join(
                    ("M" if i == 0 else "L") + f" {x:.1f} {y:.1f}"
                    for i, (x, y) in enumerate(coords)
                )
                elements.append(
                    f'<path d="{d}" fill="none" stroke="{COLORS[policy]}" stroke-width="2"'
                    + (f' stroke-dasharray="{dash}"' if dash else "")
                    + "/>"
                )
                for x, y in coords:
                    elements.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="{COLORS[policy]}"/>')
                legend[f"{policy} ({capacity})"] = (COLORS[policy], dash)

            jpeg_points = sorted(
                (
                    (float(r["snr_db"]), value)
                    for r in subset
                    if r.get("receiver_capacity") == capacity
                    and r.get("policy") == "adaptive_controller"
                    and (value := finite(r, jpeg_metric)) is not None
                ),
                key=lambda point: point[0],
            )
            if jpeg_points:
                coords = []
                for snr, value in jpeg_points:
                    x = left + (snr + 5) / 25 * (right - left)
                    y = bottom - (value - y0) / (y1 - y0) * (bottom - top)
                    coords.append((x, y))
                d = " ".join(
                    ("M" if i == 0 else "L") + f" {x:.1f} {y:.1f}"
                    for i, (x, y) in enumerate(coords)
                )
                elements.append(
                    f'<path d="{d}" fill="none" stroke="#555555" stroke-width="2"'
                    + (f' stroke-dasharray="{dash}"' if dash else ' stroke-dasharray="2,4"')
                    + "/>"
                )
                for x, y in coords:
                    elements.append(f'<path d="M{x-3:.1f},{y-3:.1f} L{x+3:.1f},{y+3:.1f} M{x-3:.1f},{y+3:.1f} L{x+3:.1f},{y-3:.1f}" stroke="#555555" stroke-width="1.5"/>')
                legend[f"Matched-bit JPEG ({capacity})"] = ("#555555", dash or "2,4")

    legend_items = list(legend.items())
    legend_top = 760
    for i, (label, (color, dash)) in enumerate(legend_items):
        col, row_index = i % 3, i // 3
        x, y = 55 + col * 405, legend_top + row_index * 22
        elements.append(
            f'<line x1="{x}" y1="{y}" x2="{x+32}" y2="{y}" stroke="{color}" stroke-width="2"'
            + (f' stroke-dasharray="{dash}"' if dash else "")
            + "/>"
        )
        elements.append(f'<text x="{x+40}" y="{y+4}" font-size="12">{escape(label)}</text>')
    elements.append("</svg>")
    return "\n".join(elements)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path(
            "results/day3_validation_final/packet_loss/0p00/"
            "policy_comparison/policy_comparison_validation_summary.csv"
        ),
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
         "Validation accuracy by SNR", "Accuracy", "day3_accuracy_vs_snr.svg"),
        ("mean_bits_per_image", "matched_jpeg_mean_bits",
         "Transmitted bits by SNR", "Mean bits per image", "day3_bits_vs_snr.svg"),
    )
    for metric, jpeg_metric, title, ylabel, filename in plots:
        output = args.output_dir / filename
        output.write_text(
            svg_plot(rows, metric, jpeg_metric, title, ylabel),
            encoding="utf-8",
        )
        print(f"Saved {output}")


if __name__ == "__main__":
    main()
