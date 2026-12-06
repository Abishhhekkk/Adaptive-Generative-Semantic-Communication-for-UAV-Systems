# Encoder / receiver validation and learned baselines (validation split only)

Owner: Sanjay. Updated 2026-12-05.

**Scope.** Every number here comes from the 5,000-image validation split
(`torch.randperm(50000, seed 42)`, first 5,000 indices of the CIFAR-10 training
partition). No test image was read for this round, and no model was retrained.
The models are the ones in Abishek's `experiment_manifest.json`; all 43 hashes
match (`model_versions.json`).

**Protocol** (identical to `evaluate_adaptive_validation.py`):
- **Encoding:** ONNX encoder on `prepare_pil(image)`.
- **Channel:** `run_pi.prepare_transmission(latent, k, snr, seed = 42 + dataset_index)`. That is unit total power over the k sent values, 8-bit quantization, AWGN with per-dimension variance 1/(64·SNR), and zero padding.
- **Receivers:** `OnnxReceiver.predict(received, m, seed = 42 + index, snr_db)`.
- **Extra channel seeds:** two more realizations (seed base 10042 and 20042) are added only to measure channel-noise spread. Columns marked `agreed_seed42` use the agreed seed alone.
- **Practical tolerance:** 0.5 percentage points.

Script: `experiments/validate_receivers.py` (about 70 s on 2 CPU cores).

## 1. Encoders over k and SNR: when do extra dimensions pay for their bits?

Files: `encoder_k_validation.csv` (accuracy per encoder × receiver × k × SNR),
`encoder_k_steps_validation.csv` (paired gain and standard error of each +16 dims,
i.e. +128 bits), and `encoder_k_recommendation.csv`. Plot: `plots/val_accuracy_vs_bits.png`.

Validation accuracy (%) with the plain receiver, m = 1:

| Encoder | SNR | k=16 (128 b) | k=32 (256 b) | k=48 (384 b) | k=64 (512 b) | Recommended k |
|---|---|---|---|---|---|---|
| full | -5 | **74.7** | 74.5 | 74.4 | 73.5 | 16 |
| full | 0 | **81.7** | 81.9 | 81.8 | 81.5 | 16 |
| full | 10 | **83.9** | 84.0 | 84.1 | 84.1 | 16 |
| full | 20 | **83.9** | 84.1 | 84.2 | 84.3 | 16 |
| small | -5 | **53.4** | 52.9 | 52.5 | 51.9 | 16 |
| small | 0 | **60.3** | 60.5 | 60.3 | 60.3 | 16 |
| small | 5 | **63.3** | 63.6 | 63.8 | 63.7 | 16 |
| small | 10 | 64.0 | **64.5** | 64.8 | 64.9 | 32 |
| small | 20 | 64.4 | **64.8** | 65.3 | 65.3 | 32 |

Recommended k is the smallest k within 0.5 pp of the best k.

- **Full encoder: k = 16 at every SNR.** Going to k = 64 adds 384 bits per image
  for at most +0.36 pp. No single +128-bit step is worth 0.5 pp
  (`justified` = false in all 18 steps).
- **Small encoder: k = 16 up to 5 dB, k = 32 from 10 dB.** Above 10 dB, k = 48
  adds a further +0.3–0.5 pp. That is a judgment call for the accuracy priority only.
- **At -5 dB, extra dimensions hurt.** With fixed total power, each dimension gets
  less energy: k = 64 loses 1.2 pp (full) and 1.5 pp (small) against k = 16.
- **Implication for the controller:** the current base table uses k = 64 for the
  full encoder at 5–20 dB. Validation says k = 16 gives the same accuracy within
  0.4 pp, with 75% fewer semantic bits.

## 2. Task-oriented learned non-generative baseline

The baseline is the plain decoder trained jointly with each encoder by
`train_cifar10.py`. Its files are `checkpoints/{small,full}_joint.pt`, exported as
`checkpoints/pi_export/receiver_{small,full}.onnx`. Its outputs appear as
receiver `joint` in `encoder_k_validation.csv`, `accuracy_vs_m.csv`,
`calibration_validation.csv` and `tau_recommendations.csv`.

| k-averaged validation accuracy (%) | -5 dB | 0 dB | 10 dB | 20 dB |
|---|---|---|---|---|
| full: joint decoder | 73.0 | 79.9 | 82.2 | 82.2 |
| full: plain receiver (deployed) | 74.3 | 81.7 | 84.0 | 84.1 |
| small: joint decoder | 52.2 | 58.9 | 62.1 | 62.3 |
| small: plain receiver (deployed) | 52.7 | 60.4 | 64.5 | 65.0 |

The `plain` receiver has the same 64-128-10 architecture, retrained on the frozen
encoder latents. It beats the joint decoder by 1.3–1.9 pp (full) and 0.5–2.7 pp
(small), so the controller should use `receiver_export/receiver_plain_*.onnx`,
not the Pi-export decoder. The joint decoder has no fitted temperature; its raw
ECE at -5 dB is 0.063 (full) and 0.079 (small).

## 3. cVAE vs. plain ablation

File: `ablation_summary.csv`. It covers each encoder × k × SNR, with 3 receiver
training seeds × 3 channel seeds per cell, and was produced by
`experiments/ablation_validation.py`.

**The generative receiver does not help in any condition: 48 of 48 cells show
no clear difference.** The best cVAE (m = 8) minus the best plain receiver ranges
from −0.21 to +0.15 pp (full) and −0.50 to +0.33 pp (small). All of these are
within 0.5 pp and within twice the seed spread.

The deployed seed-0 models under the agreed protocol tell the same story
(`receiver_choice_validation.csv`). The lowest-cost validated choice is
**`plain`, m = 1, in 39 of 48 (encoder, k, SNR) conditions.** The exception is the
small encoder at k ≥ 32 and SNR ≥ 10 dB, where `plain_wide` beats `plain` by
0.6–0.9 pp (more than twice the paired SE). A cVAE is never the recommended choice.

## 4. Accuracy vs. m = 1, 2, 4, 8

Files: `accuracy_vs_m.csv` (the controller builders read this file; validation
only, `split` = val, per k and k-averaged) and `receiver_m_sweep_validation.csv`
(representative SNRs −5 / 0 / 10 / 20 dB, joined with calibrated confidence, ECE
and cost). Plot: `plots/val_accuracy_vs_m.png`.

| Receiver (full encoder, k-avg) | -5 dB m=1 → m=8 | 10 dB m=1 → m=8 |
|---|---|---|
| plain | 74.3 (deterministic) | 84.0 (deterministic) |
| plain_wide | 74.1 (deterministic) | 84.1 (deterministic) |
| cvae | 74.5 → 74.5 | 84.0 → 84.0 |
| cvae_fb | 73.2 → 74.4 | 83.7 → 83.8 |

The small encoder follows the same pattern. `cvae_fb` gains 0.7 pp from m = 1 to 8
at -5 dB but stays 0.4 pp *below* `plain`. The original `cvae` is flat in m,
because its latent code collapsed.

**Recommendation: m = 1.** At any m, the best cVAE stays within −0.40 to +0.24 pp
of the better deterministic plain receiver (k-averaged, every SNR), which is inside
tolerance. Meanwhile it multiplies receiver compute by m.

### Receiver cost

Parameters and MACs are exact. Latency and memory are from Abishek's
`receiver_runtime_profile.csv` (Ubuntu/WSL x86_64, 1 thread, 20 validation images,
200 runs). Full encoder, 10 dB:

| Receiver | m | Params | MACs/image | Median ms | p95 ms | Incremental RSS MB | Val acc | Mean calibrated conf | ECE (cal) |
|---|---|---|---|---|---|---|---|---|---|
| plain | 1 | 9,610 | 9.5k | 0.080 | 0.103 | 10.0 | 84.0 | 84.4 | 0.012 |
| plain_wide | 1 | 48,742 | 48.4k | 0.084 | 0.118 | 10.4 | 84.1 | 84.2 | 0.008 |
| cvae | 1 / 8 | 48,874 | 48k / 387k | 0.139 / 0.154 | 0.191 / 0.229 | 17.8 / 17.5 | 84.0 / 84.0 | 84.4 | 0.009 |
| cvae_fb | 1 / 8 | 40,682 | 40k / 322k | 0.127 / 0.182 | 0.205 / 0.288 | 17.5 | 83.7 / 83.8 | 84.8 / 84.6 | 0.012 / 0.011 |

The cVAEs also carry a 20,640-parameter posterior network that is used only in
training and is not exported. `plain_wide` uses 10.25–10.4 MB, just above the
10 MB constrained budget, so the constrained mode will always pick `plain`.

## 5. Calibration (validation)

File: `calibration_validation.csv`, per encoder × receiver × k (plus k = avg) × SNR × m.
It reports raw and calibrated ECE (15 bins), mean confidence, NLL, and accuracy at
80% and 60% coverage. Plot: `plots/val_ece_vs_snr.png`. The method is one
temperature per SNR, stored in `receiver_meta.json` and applied by `OnnxReceiver`
when `snr_db` is passed.

| k-avg ECE, raw → calibrated | -5 dB | 0 dB | 10 dB | 20 dB |
|---|---|---|---|---|
| full / plain | 0.069 → 0.015 | 0.029 → 0.007 | 0.022 → 0.012 | 0.022 → 0.013 |
| full / plain_wide | 0.030 → 0.028 | 0.020 → 0.011 | 0.025 → 0.008 | 0.025 → 0.008 |
| small / plain | 0.088 → 0.017 | 0.015 → 0.009 | 0.021 → 0.014 | 0.028 → 0.017 |
| small / plain_wide | 0.016 → 0.020 | 0.008 → 0.008 | 0.011 → 0.011 | 0.015 → 0.015 |

- **Overall:** after scaling, k-averaged ECE is ≤ 0.028 for every deployed receiver
  and every SNR. The worst single (k, SNR) cell is 0.038.
- **Weak spot:** for `plain_wide`, the temperatures barely change ECE and are
  slightly worse at -5 dB on small (0.016 → 0.020). This is a small mismatch
  between the 2,500-image fit and the agreed seeds, still within tolerance, so
  nothing was refitted.

## 6. Recommended tau (validation only)

File: `tau_recommendations.csv`. It keeps the same columns the controller builders
read, plus new ones. There is one row per encoder × receiver × k × SNR × m, pooled
over 3 channel seeds × 5,000 images, on calibrated confidence. The columns:

- **Coverage targets:** `tau_cov80` / `tau_cov60` accept about 80% / 60% of images.
- **Accuracy targets:** `tau_acc85` / `tau_acc90` / `tau_acc95` are the smallest tau
  whose accepted accuracy reaches the target.
- **Fit quality at the chosen tau:** `accepted_acc_*`, `coverage_*_at_tau` and
  `accepted_ece_*` (ECE of the accepted predictions) at `tau_acc90` and `tau_cov80`.
- **Unreachable targets:** `acc85/90/95_attainable` is false where the target can't
  be met at any tau. There, tau is set to **1.0**, so everything is rejected and
  sent to fallback. This applies to 26 rows, all small encoder at -5 dB.

| Plain / plain_wide, m = 1 (96 rows) | Value |
|---|---|
| Accepted accuracy at `tau_acc90` | 90.0% in every attainable row (by construction) |
| Coverage at `tau_acc90` | median 43%; from 5% (small, -5 dB) to 88% (full, ≥ 5 dB) |
| Accepted-prediction ECE at `tau_acc90` | mean 0.011, max 0.035 |
| Accepted accuracy at `tau_cov80` | 57% (small, -5 dB) to 93% (full, 20 dB) |

**Suggested mapping (unchanged):**
- Priority `accuracy` → `tau_acc90`; priority `latency` → `tau_cov80`.
- Config levels `low` / `normal` / `high` → `tau_acc85` / `tau_acc90` / `tau_acc95`.

Compared with the previous tau file, the median shift is 0.007 (`tau_acc90`) and
0.002 (`tau_cov80`).

## 7. Correction to the previous handoff

The previous `accuracy_vs_m.csv` and `ablation_summary.csv` were computed on the
**test** split. `build_receiver_capacity_table.py` reads `accuracy_vs_m.csv`, so the
`validation_receiver_accuracy` column, and the plain vs. plain_wide choice, in
`controller_table_capacity_candidate.csv` were based on test numbers. Both files
are now validation-only, with the same columns plus `split`.

The test-split material from the earlier round is kept, unmodified and clearly
labeled, in `frozen_test_reference/` (`*_TEST.*`). Do not use it for selection.
The mixed `accuracy_grid_*`, `calibration_*`, `tau_table_*` and
`calibration_summary.csv` files now contain validation rows only.
`tau_recommendations_controller.csv` (which had test-check columns) was moved to
the frozen folder; use `tau_recommendations.csv` instead.

## Files

| File | Content |
|---|---|
| `encoder_k_validation.csv`, `encoder_k_steps_validation.csv`, `encoder_k_recommendation.csv` | k × SNR validation sweep, paired per-step gains, recommended k |
| `accuracy_vs_m.csv` | m = 1/2/4/8, all receivers incl. `joint`, per k and k-avg (builder input) |
| `receiver_m_sweep_validation.csv` | m sweep at representative SNRs with calibrated confidence, ECE and cost |
| `receiver_choice_validation.csv` | lowest-cost receiver within tolerance per (encoder, k, SNR) |
| `ablation_summary.csv` | cVAE vs. plain, 3 training × 3 channel seeds, verdict per cell |
| `calibration_validation.csv` | ECE / NLL / confidence, raw and calibrated |
| `tau_recommendations.csv` | validation tau + accepted accuracy/coverage/ECE (builder input) |
| `receiver_cost.csv`, `receiver_runtime_profile.csv` | parameters/MACs (Sanjay); latency/RSS (Abishek) |
| `model_versions.json` | encoder/receiver provenance and sha256 of every model file |
| `accuracy_grid_*.csv`, `calibration_*.csv`, `tau_table_*.csv`, `temperatures_*.json` | earlier per-seed validation runs (training-seed spread) |
| `frozen_test_reference/` | earlier test-split outputs; reference only |
