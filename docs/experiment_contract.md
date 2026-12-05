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

- Validation sweeps and a validation-selected controller table cover the 24 SNR/load/priority conditions. The capacity-aware candidate expands those to 48 entries across constrained and roomy configured receiver budgets. The selected actions are identical across modes (m=1 in every row): all fit the constrained profile budget, while receiver ablations found no clear cVAE gain that would justify spending the larger budget.
- The validation comparison tooling covers the adaptive policy, fixed strategies, a simple threshold policy, and an oracle reference. The reliability script emits no-reject accuracy, 80% and 60% target coverage/risk, accepted-prediction ECE, and risk-coverage points; retain the generated CSVs with the run manifest.
- JPEG budget matching, calibration, and tau selection were performed using validation data.
- Raspberry Pi 3B+ encoder profiling includes normal and CPU-stress measurements. Energy was estimated as assumed whole-board power times wall-clock latency; it was not measured by a power meter. Ground-receiver latency and capacity were not yet profiled as part of the committed experiment outputs.

## Remaining work and limits

1. The revised receiver profile separates runtime baseline from incremental RSS and is committed. `experiments/build_receiver_capacity_table.py` now defines constrained (p95 ≤0.20 ms, incremental peak RSS ≤12 MB, m≤1) and roomy (p95 ≤0.30 ms, incremental peak RSS ≤18 MB, m≤8) scenarios from that Ubuntu/WSL reference profile. These are configured simulation budgets, not measurements of a deployed ground station. The current selected decisions fit the constrained budget, so capacity does not change the lookup output with the present receiver models.
2. Run nonzero packet-loss cases on validation with separate output folders, then decide whether the controller table should gain packet-loss as an axis. Do not change or regenerate the frozen test evaluation.
3. Record exact model, controller-table, configuration, code, and result hashes with `experiments/write_experiment_manifest.py` after pulling the branch and restoring the local model artifacts.

From the Ubuntu project root, after pulling `Abishek` and restoring the receiver model archive:

```bash
source .venv/bin/activate
python experiments/profile_receiver_validation.py
for p in 0.0 0.05 0.10 0.20; do
  tag=$(printf '%s' "$p" | tr '.' 'p')
  python experiments/evaluate_adaptive_validation.py --table results/controller_table_tau_tuned_candidate.csv --per-class 100 --packet-loss "$p" --output-dir "results/packet_loss/$tag"
  python experiments/sweep_controller_tau_validation.py --table results/controller_table_tau_tuned_candidate.csv --per-class 100 --packet-loss "$p" --output "results/packet_loss/$tag/tau_sweep.csv"
done
python experiments/write_experiment_manifest.py
```

These runs use only the CIFAR-10 training-partition validation split. They evaluate the current frozen table across controlled packet-loss scenarios; they do not add packet loss as a table axis by themselves.

4. A real Pi-to-ground-station network split, real RF link, and LDPC baseline remain unimplemented. Keep all claims labeled as simulated until those are built.
5. The full test data already had exploratory use. Report its results as an evaluation of the frozen configuration, not as a pristine untouched holdout.
