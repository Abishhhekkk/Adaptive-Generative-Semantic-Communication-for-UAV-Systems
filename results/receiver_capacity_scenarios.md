# Receiver capacity scenario check

The capacity-aware candidate table has 48 rows: each of the 24 existing SNR/load/priority controller entries is checked under two configured receiver budgets.

| Scenario | p95 receiver latency ceiling | Incremental peak RSS ceiling | Maximum m |
|---|---:|---:|---:|
| constrained | 0.20 ms | 12 MB | 1 |
| roomy | 0.30 ms | 18 MB | 8 |

These are scenario limits chosen against the committed 20-image Ubuntu/WSL x86_64 reference profile. They are not measured limits for a separate ground-station device and are not live capacity sensing.

All 24 currently selected actions fit the constrained budget. The selected decisions therefore match across both modes (all use m=1 and plain/plain_wide receivers). This is consistent with the receiver ablation: extra cVAE inference did not show a clear accuracy gain. The candidate table carries forward the existing validation metrics; it does not claim a second model evaluation was run.

To evaluate the expanded 48-row table on the fixed training-partition validation split in Ubuntu:

```bash
python experiments/build_receiver_capacity_table.py
python experiments/evaluate_adaptive_validation.py \
  --table results/controller_table_capacity_candidate.csv \
  --per-class 100 --packet-loss 0 \
  --output-dir results/capacity_validation
```

The evaluator writes capacity mode into its summary and per-image CSV rows. It does not read CIFAR-10 test images.