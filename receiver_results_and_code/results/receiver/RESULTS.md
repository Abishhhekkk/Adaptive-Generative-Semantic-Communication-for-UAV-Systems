# Receiver results: baselines, cVAE ablation, accuracy vs m, calibration, tau

Owner: Sanjay. All numbers are CIFAR-10. Settings were tuned on the 5,000-image
validation split (seed 42, same split as `train_cifar10.py`), and the 10,000-image
test set was evaluated once at the end. Channel: the project's `transmit`
(unit total power over the k sent values, 8-bit quantization, AWGN with
per-dimension variance 1/(64·SNR), zero padding to 64).
Test numbers are mean ± std over 3 receiver training seeds × 3 channel seeds.

## 1. Baseline encoders + plain decoder (task-oriented, non-generative)

Each encoder is trained jointly with the 64-128-10 plain decoder by
`train_cifar10.py` (30 epochs, Adam 1e-3, random k ∈ {16,32,48,64} and
SNR ∈ {-5…20} dB per batch). Validation accuracy at k=64, 10 dB:
**small 62.6%, full 82.6%**. Training curves: `results/training_{small,full}.csv`.
k × SNR sweep of these joint models: `joint_baseline_sweep.csv`.

| Encoder | -5 dB | 0 dB | 5 dB | 10 dB | 20 dB |
|---|---|---|---|---|---|
| small (k=32) | 52.4 | 59.2 | 61.3 | 61.9 | 62.1 |
| full (k=32) | 72.6 | 79.6 | 81.4 | 82.1 | 82.1 |

The full encoder improved a lot over the previous checkpoint (82% vs. about 68%).
Its architecture is unchanged, so the Pi latency profile still holds, but
`encoder_sweep.csv` / `controller_table.csv` should be regenerated.

## 2. cVAE vs. plain receiver ablation

All receivers are trained on the same frozen encoder latents with the same channel
sampling, epochs and selection rule:

| Receiver | Inference params | Notes |
|---|---|---|
| `plain` | 9,610 | original 64-128-10 MLP |
| `plain_wide` | 48,742 | 64-186-186-10, parameter-matched to the cVAE |
| `cvae` | 48,874 (+20,640 training-only posterior) | prior p(u\|y), decoder reconstructs the clean 64-d latent, classifier on [y, ẑ] |
| `cvae_fb` | 40,682 (+20,640) | same, with free-bits KL (0.25 nats/dim) and classifier on ẑ only (anti-collapse) |

**Result: the generative receiver gives no measurable improvement anywhere.**
Across all 48 (encoder, k, SNR) cells, the best cVAE (m=8) and the best plain
receiver are within **±0.5 percentage points** (full encoder: −0.16 to +0.21 pp;
small encoder: −0.46 to +0.22 pp), which is inside the seed-to-seed spread. Cell
verdicts are in `ablation_summary.csv`: 48/48 "no_clear_difference" (the rule is
difference > 2σ and > 0.3 pp).

* **Low SNR is not where it helps either:** at -5 dB the cVAE is slightly *behind*
  the 9.6k plain receiver for the small encoder (-0.2 to -0.5 pp) and level for
  the full encoder.
* **The original cVAE collapsed:** KL ≈ 1e-5 nats, prior std ≈ 0.09, and its 8 samples
  disagree on 0.4% of images, so it behaves as a deterministic MLP and m does nothing.
* **The free-bits cVAE does not collapse** (KL ≈ 9 nats, 10% sample disagreement)
  but loses 0.2–0.8 pp at m=1 and only climbs back to parity by m=8.
* **Where a cVAE beats the original plain receiver, it's model size, not generation.**
  With the small encoder at ≥ 5 dB, the cVAEs beat the 9.6k `plain` by 0.4–0.9 pp,
  but the parameter-matched `plain_wide` gains the same amount.

Conclusion for the report: following the plan's risk note, the contribution should
be framed around the controller, the Pi measurements and rejection. The cVAE
ablation is reported as a negative result.

Plot: `plots/accuracy_vs_snr.png`.

## 3. Accuracy vs. m (m = 1, 2, 4, 8)

Table: `accuracy_vs_m.csv` (k-averaged rows, k="avg", plus every k). Plot:
`plots/accuracy_vs_m.png` (gap to `plain_wide` in pp).

Test accuracy, k averaged (full encoder):

| Receiver | SNR | m=1 | m=2 | m=4 | m=8 |
|---|---|---|---|---|---|
| plain / plain_wide | -5 | 72.8 / 72.7 | same | same | same |
| cvae | -5 | 72.9 | 72.9 | 72.9 | 72.9 |
| cvae_fb | -5 | 71.9 | 72.4 | 72.6 | 72.8 |
| plain + MC dropout | -5 | 72.2 | 72.6 | 72.8 | 72.8 |
| cvae_fb | 20 | 83.1 | 83.2 | 83.2 | 83.3 |
| plain | 20 | 83.1 | same | same | same |

Small encoder (-5 / 20 dB): `cvae_fb` 51.1 → 51.6 / 64.6 → 64.8 for m = 1 → 8;
`plain_wide` 51.8 / 64.7.

**Recommendation for the controller:** set m = 1. Plain receivers are deterministic,
and no stochastic receiver beats them at any m. If a stochastic receiver is ever
used, m = 4 captures most of the recovery.

Receiver cost (`receiver_cost.csv`). Measured with onnxruntime on 1 thread of an
x86 cloud CPU, not on the Pi:

| Receiver | MACs/image | Median latency |
|---|---|---|
| plain | 9.5k | 3.7 µs |
| plain_wide | 48k | 5.4 µs |
| cvae, m=1 → m=8 | 48k → 387k | 12.7 → 15.7 µs |

Receiver compute is negligible next to the Pi encoder.

## 4. Confidence calibration

Method: temperature scaling with **one temperature per SNR** (−5, 0, 5, 10, 15,
20 dB), fitted on validation by minimizing the NLL of the m-averaged probabilities.
The controller already knows the SNR, and `OnnxReceiver.predict(..., snr_db=)`
applies the matching temperature. Temperatures are in `temperatures_*.json` and
`receiver_meta.json`.

Fitted temperatures (> 1 means the receiver is overconfident):
full/plain 1.35 at -5 dB and about 1.1 elsewhere;
small/plain 1.3 at -5 dB and 0.9–1.05 elsewhere.

ECE (15 bins, test, k averaged), raw → calibrated:

| | -5 dB | 0 dB | 10 dB | 20 dB |
|---|---|---|---|---|
| full / plain | 0.080 → 0.015 | 0.034 → 0.009 | 0.024 → 0.013 | 0.023 → 0.011 |
| full / cvae_fb (m=8) | 0.063 → 0.016 | 0.036 → 0.010 | 0.031 → 0.013 | 0.032 → 0.011 |
| small / plain | 0.098 → 0.024 | 0.018 → 0.011 | 0.020 → 0.014 | 0.022 → 0.016 |

After calibration, ECE is ≤ 0.024 everywhere. Full table: `calibration_summary.csv`
(per k: `calibration_*.csv`). Plot: `plots/ece_vs_snr.png`.

Rejection improves accuracy on accepted samples. Full encoder, plain receiver,
calibrated:

| SNR | No rejection | 80% acceptance | 60% acceptance |
|---|---|---|---|
| -5 dB | 72.8 | 80.5 | 87.1 |
| 10 dB | 82.9 | 91.3 | 96.4 |
| 20 dB | 83.2 | 91.6 | 96.6 |

## 5. Recommended tau thresholds

`tau_recommendations_controller.csv` gives one row per (encoder, k, SNR), with
receiver = `plain_wide` for the small encoder and `plain` for the full encoder (the
cheapest receiver within noise of the best), m = 1, and calibrated confidence.
Each threshold is chosen on validation and checked once on test:

* `tau_cov80` / `tau_cov60`: accept about 80% / 60% of images.
* `tau_acc85` / `tau_acc90` / `tau_acc95`: the smallest tau whose accepted accuracy
  reaches 85 / 90 / 95% on validation (NaN means the target is unreachable, so
  reject or fall back).

Suggested mapping onto the controller:
priority `accuracy` → `tau_acc90`; priority `latency` → `tau_cov80`. The config
levels `low` / `normal` / `high` map to `tau_acc85` / `tau_acc90` / `tau_acc95`.
The fixed 0.80 / 0.90 / 0.95 in `config.yaml` are stricter than these targets
need. On validation at k = 32, a fixed 0.90 accepts only 4% of small-encoder
images at -5 dB and 18% at 10 dB, against 34% and 58% for the full encoder at the
same SNRs. Per-condition values keep more coverage for the same accepted accuracy.

Examples (k = 32; test accepted accuracy / coverage shown):

| Encoder | SNR | tau_cov80 | tau_acc90 | tau_acc95 |
|---|---|---|---|---|
| full | -5 | 0.54 (81.2% acc) | 0.76 (89.7% acc, 53% cov) | 0.92 (94.4%, 28%) |
| full | 10 | 0.69 (91.9%) | 0.59 (89.1%, 86%) | 0.79 (94.4%, 69%) |
| small | -5 | 0.35 (57.4%) | 0.88 (88.6%, 6%) | unreachable |
| small | 10 | 0.45 (71.5%) | 0.77 (88.7%, 34%) | 0.91 (95.2%, 15%) |

On test, accepted accuracy lands 0.3–1.5 pp under the validation target
(ordinary validation-to-test slippage). If a hard guarantee matters, raise tau by
about 0.02. With the small encoder at -5 dB, 90% accuracy is only reachable at
6% coverage, so that condition should fall back almost always.

## Files

| File | Content |
|---|---|
| `ablation_summary.csv` | cVAE vs. plain per encoder × k × SNR, mean/std, verdict |
| `accuracy_vs_m.csv` | m = 1/2/4/8 at every SNR, both encoders, all receivers |
| `accuracy_grid_{small,full}.csv` | raw per-seed results (validation and test) |
| `calibration_summary.csv`, `calibration_{small,full}.csv` | ECE, raw vs. calibrated, accuracy at 80/60% acceptance |
| `tau_recommendations_controller.csv` | recommended tau per (encoder, k, SNR) with test check |
| `tau_table_{small,full}.csv` | tau for every receiver/m (validation and test) |
| `temperatures_{small,full}.json` | per-SNR temperatures |
| `receiver_cost.csv` | parameter counts, MACs and latency per m |
| `joint_baseline_sweep.csv` | jointly trained encoder + plain decoder, k × SNR (validation) |
| `receiver_training_log_*.csv` | per-epoch receiver training logs |

| `receiver_selected_val_accuracy.csv` | validation grid accuracy of every saved receiver (24 models) |

Gaps in the per-epoch logs: for the small encoder, the training logs of `plain`,
`plain_wide`, `cvae` and `cvae_fb` seed 0 were not kept (one was deleted while
clearing stale outputs, and one came from an exploratory run with identical code).
The checkpoints, the selected-epoch validation scores and all evaluation results
are complete.
