#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
if [[ -f .venv/bin/activate ]]; then
  source .venv/bin/activate
fi

python experiments/build_receiver_capacity_table.py
BASE="results/day3_validation_final"
for spec in "0p00:0" "0p05:0.05" "0p10:0.10" "0p20:0.20"; do
  tag="${spec%%:*}"
  loss="${spec#*:}"
  out="$BASE/packet_loss/$tag"
  echo "=== Validation scenario: packet loss $loss ==="
  python experiments/evaluate_adaptive_validation.py \
    --table results/controller_table_capacity_candidate.csv \
    --per-class 100 --packet-loss "$loss" --output-dir "$out"
  python experiments/sweep_controller_tau_validation.py \
    --table results/controller_table_capacity_candidate.csv \
    --per-class 100 --packet-loss "$loss" \
    --output "$out/controller_tau_sweep_validation.csv"
  python experiments/summarize_validation_reliability.py \
    --sweep "$out/controller_tau_sweep_validation.csv" \
    --per-image "$out/adaptive_validation_per_image.csv" \
    --summary "$out/reliability_summary_validation.csv" \
    --risk-coverage "$out/risk_coverage_validation.csv"
  python experiments/compare_policies_validation.py \
    --table results/controller_table_capacity_candidate.csv \
    --per-class 100 --packet-loss "$loss" \
    --output-dir "$out/policy_comparison"
done
python experiments/plot_day3_validation.py \
  --summary "$BASE/packet_loss/0p00/policy_comparison/policy_comparison_validation_summary.csv" \
  --output-dir "$BASE/plots"
python experiments/write_experiment_manifest.py
