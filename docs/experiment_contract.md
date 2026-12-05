# Experiment contract and current status

This document records what the current implementation measures and what remains a simulation or an unmeasured assumption.

## System boundary

- **Pi/UAV side:** preprocesses an image, runs encoder E, selects semantic dimension k, normalizes and 8-bit quantizes the active latent values, then applies the simulated channel.
- **Ground-receiver side:** runs the chosen receiver, uses m for receiver inference effort, produces class probabilities and calibrated confidence, and compares confidence with tau. A rejected or lost semantic packet can trigger the JPEG fallback.
- **Current execution boundary:** scripts can run both endpoint computations in one process. The Pi adaptive profiling script also loads and runs a receiver on the Pi. There is no network service sending the latent from the Pi to a separate ground station, and no physical RF link. Receiver timing on Ubuntu is a ground-compute reference, not a separate deployed station measurement.
- **Controller:** the lookup uses SNR scenario, configured Pi-load category (normal/high), mission priority (accuracy/latency), and receiver-capacity scenario. It returns E, k, receiver type, m, and tau. SNR, Pi load, and receiver capacity are controlled inputs, not live measurements. Packet loss remains a separate controlled channel scenario.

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

## Existing evidence

- Validation sweeps and a validation-selected controller table cover the 24 SNR/load/priority conditions. The capacity-aware candidate expands them to 48 entries. The revised constrained budget is p95 ≤0.20 ms, incremental receiver RSS ≤10 MB, m≤1; roomy is p95 ≤0.30 ms, incremental RSS ≤18 MB, m≤8. The builder selects plain or parameter-matched plain-wide receiver from validation results subject to each budget, and selects a receiver-specific validation-calibrated tau. The current receiver profile puts plain-wide above the constrained memory cap, so the two modes can produce different receiver choices. The cVAE remains outside these controller choices because the ablation found no clear gain over the plain receivers; plain receivers are deterministic, so m stays 1.
- The validation comparison tooling covers the adaptive policy, fixed strategies, a simple threshold policy, and an oracle reference. The reliability script emits no-reject accuracy, 80% and 60% target coverage/risk, accepted-prediction ECE, and risk-coverage points; retain the generated CSVs with the run manifest.
- JPEG budget matching, calibration, and tau selection were performed using validation data.
- Raspberry Pi 3B+ encoder profiling includes normal and CPU-stress measurements. Energy was estimated as assumed whole-board power times wall-clock latency; it was not measured by a power meter. Ground-receiver inference was profiled on the Ubuntu/WSL CPU reference using 20 balanced validation images, warm-ups, 200 measured runs, and isolated-process incremental RSS. It is not a separately deployed ground-station measurement.

## Remaining work and limits

1. The capacity-aware controller now selects a receiver using the configured receiver budget, validation accuracy, receiver runtime profile, and receiver-specific calibrated tau. The previous capacity results used the old 12 MB constrained budget and duplicate decisions, so regenerate those results before treating the expanded 48-row controller evaluation as final.

From the Ubuntu project root, after pulling branch `Abishek` and restoring the receiver model archive:

```bash
source .venv/bin/activate
python experiments/build_receiver_capacity_table.py
python experiments/evaluate_adaptive_validation.py \
  --table results/controller_table_capacity_candidate.csv \
  --per-class 100 --packet-loss 0 \
  --output-dir results/capacity_validation
python experiments/compare_policies_validation.py \
  --table results/controller_table_capacity_candidate.csv \
  --per-class 100 --packet-loss 0 \
  --output-dir results/capacity_validation/policy_comparison
python experiments/write_experiment_manifest.py
```

These final reruns use only the fixed CIFAR-10 training-partition validation split. They refresh the capacity-aware adaptive results and matched-bit policy comparisons; the CIFAR-10 test results remain frozen.

2. Regenerate and commit the manifest with the refreshed controller and result files. The local receiver model archive must be restored first so its hashes are included.
3. A real Pi-to-ground-station network split, physical RF link, and LDPC baseline are outside this simulated Day 3 evaluation. Keep results labeled as simulations and the JPEG path labeled as a hard-threshold approximation, not LDPC.
4. The full CIFAR-10 test partition had exploratory use before the test-once run. Report those results as an evaluation of a frozen configuration, not as a pristine independent holdout.
