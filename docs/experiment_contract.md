# Experiment contract and current status

This document records what the current implementation measures and what remains a simulation or an unmeasured assumption.

## System boundary

- **Pi/UAV side:** preprocesses an image, runs encoder E, selects semantic dimension k, normalizes and 8-bit quantizes the active latent values, then applies the simulated channel.
- **Ground-receiver side:** runs the chosen receiver, uses m for receiver inference effort, produces class probabilities and calibrated confidence, and compares confidence with tau. A rejected or lost semantic packet can trigger the JPEG fallback.
- **Current execution boundary:** scripts can run both endpoint computations in one process. The Pi adaptive profiling script also loads and runs a receiver on the Pi. There is no network service sending the latent from the Pi to a separate ground station, and no physical RF link. Receiver timing on Ubuntu is a ground-compute reference, not a separate deployed station measurement.
- **Controller tables:** the repository has a 24-row base table keyed by SNR, configured Pi-load category (normal/high), and mission priority (accuracy/latency), plus a 48-row capacity-aware validation candidate that adds a configured receiver-capacity scenario (constrained/roomy). The capacity limits are thresholds applied to the Ubuntu/WSL receiver profile, not live ground-station sensing. The offline validation evaluator reads E, k, receiver type, m, and tau from the capacity-aware table.
- **Pi runner boundary:** `pi_deployment/run_adaptive_pi.py` currently selects a row only by SNR/load/priority, runs the Pi-export receiver locally, and uses its CLI tau override. It does not yet apply the capacity-aware receiver selection or perform a separate ground-station handoff. Treat the 48-row table as a validated controller candidate, not as a deployed live controller. SNR, Pi load, receiver capacity, and packet loss are controlled scenarios.

## Frozen data and randomness

- CIFAR-10 model training and tuning use the official training partition.
- Validation indices are generated with `torch.randperm(50000, generator=torch.Generator().manual_seed(42))`; the first 5,000 indices form validation. Balanced evaluation selects the first requested number per class from that fixed validation list.
- Balanced validation scripts select the requested number per class from the fixed validation indices. The packet-loss run commands below explicitly use 100 images per class (1,000 total). The image channel seed is 42 plus the dataset index.
- The full CIFAR-10 test partition was evaluated later, but exploratory batch scripts had already read test-partition images. Therefore this is not a pristine untouched holdout. The later full run compared the adaptive path with fixed JPEG quality 75; it did not run every planned fixed/threshold/oracle policy on the test set.
- Do not retune from test results or repeat the test run. The test data cannot now provide a clean independent confirmatory result.

## Channel and accounting

- The evaluated SNR grid is -5, 0, 5, 10, 15, and 20 dB; candidate k values are 16, 32, 48, and 64.
- The active k-vector is normalized to unit total power, quantized to 8 bits per coordinate, given Gaussian noise with standard deviation `sqrt(1 / (64 * 10^(SNR_dB/10)))` on those active coordinates, then zero-padded to 64.
- Packet loss is a controlled Bernoulli scenario, not a live estimate. The final full evaluation used packet-loss probability 0.
- Semantic payload is `8*k` bits. m changes receiver computation and does not add transmitted copies. If the semantic attempt falls back, add the JPEG payload bits actually sent.
- The JPEG path is quality 75 with a hard erasure below 0 dB. This is a documented approximation, not LDPC; FEC overhead is excluded. The validation-only budget-matched JPEG comparison selects a quality that fits each image's semantic bit budget, or sends nothing when no quality fits.

## Evidence available

- Sanjay's receiver handoff is validation-only: 5,000 CIFAR-10 training-partition images, selected with the fixed seed-42 split. Active accuracy, k, receiver-choice, ablation, calibration, and tau files carry split=val. The old test-derived versions are preserved under results/receiver/frozen_test_reference/ and are excluded from all selections.
- The selected receiver uses m=1. The cVAE did not improve over plain receivers within the reported tolerance. The full encoder uses k=16 at every SNR; the small encoder uses k=16 through 5 dB and k=32 from 10 dB. The plain-wide receiver is selected only in validation-supported small/high-SNR accuracy cases.
- The controller table exposes SNR, configured Pi-load category, mission priority, and receiver-capacity scenario. It returns E, k, receiver type, m, and tau. Tau uses calibrated tau_acc90 for accuracy priority and tau_cov80 for latency priority.
- Raspberry Pi 3B+ encoder profiling includes normal and CPU-stress runs. Energy is estimated as an assumed 3.7 W board power multiplied by wall-clock latency; no power meter measured it.
- Receiver inference is profiled on the Ubuntu/WSL CPU reference, not on a separate deployed ground station. Receiver capacity limits (constrained/roomy) are configured scenarios applied to this reference profile.
- Adaptive, fixed, simple-threshold, oracle, and matched-bit JPEG comparisons are available as validation-only scripts. The JPEG link uses a hard-threshold approximation, not LDPC; FEC overhead is excluded.

## Remaining work

The previously committed capacity evaluation was generated before the validation-only receiver handoff. It used the old test-derived accuracy_vs_m.csv for controller decisions. Those files remain for provenance under results/capacity_validation/ and are marked superseded; do not report them as final.

From the Ubuntu project root, with the receiver model archive restored, run:

```bash
bash experiments/run_day3_final_validation.sh
```

This rebuilds the base and 48-row capacity-aware tables using only validation-labelled evidence; evaluates all capacity/load/priority/SNR combinations at packet-loss probabilities 0%, 5%, 10%, and 20%; runs tau sweeps and reliability summaries; compares the adaptive controller against fixed, simple-threshold, oracle, and matched-bit JPEG policies; generates accuracy and bit-budget plots; and refreshes the experiment manifest. The results are written under results/day3_validation_final/.

The CIFAR-10 test partition was opened in earlier exploratory runs, and the old receiver sweep itself used test data. It is therefore no longer a clean independent holdout. Do not rerun it or use it to tune. Report any prior test metrics as exploratory results for a frozen configuration, not as pristine confirmation. The validation suite is the defensible final comparison.

A separate Pi-to-ground-station network service, physical RF link, and LDPC baseline remain outside this simulated evaluation. Keep SNR, packet loss, Pi load, and receiver capacity described as controlled scenarios unless directly measured live.
