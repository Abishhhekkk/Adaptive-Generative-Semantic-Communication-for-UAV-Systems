# Receiver handoff and current execution boundary

Owner: Sanjay for receiver models; Abishek for controller and deployment integration.

## Receiver artifacts and interface

| Path | Role |
|---|---|
| `checkpoints/receiver_export/receiver_{plain,plain_wide,cvae,cvae_fb}_{small,full}.onnx` | Receiver variants used by validation and ablation evaluation. |
| `checkpoints/receiver_export/receiver_meta.json` | Per-model ONNX inputs, stochastic flag, latent code dimension, parameter count, and validation-fitted temperature by SNR. |
| `src/semantic_comm/onnx_receiver.py` | `OnnxReceiver.predict(received, m, seed, snr_db)` returns mean class probabilities and confidence after temperature scaling. |
| `checkpoints/receivers/*.pt` | PyTorch receiver checkpoints for the recorded training seeds. |
| `results/receiver/*.csv` | Receiver ablation, calibration, and parameter-count results. |

The checkpoints and ONNX files are binary artifacts and are ignored by Git. Restore the model archive before running the receiver experiments. Use `experiments/write_experiment_manifest.py` to record the exact local artifact hashes.

## Input and bit contract

The receiver consumes the 64-value padded output of `run_pi.prepare_transmission` or the matching training transmission function:

1. Normalize the first k latent values to unit total power.
2. Quantize those active values to 8 bits each.
3. Add Gaussian noise to the k active coordinates with variance `1 / (64 * 10^(SNR_dB/10))`.
4. Zero-pad to shape `(N, 64)`.

A lost packet goes to fallback and should not be passed to the receiver as an all-zero latent. Semantic payload cost is `8*k` bits; m controls receiver computation and does not multiply radio bits. JPEG payload bits are added only when that fallback payload is actually sent.

## Receiver inference

`OnnxReceiver` applies the per-SNR temperature from `receiver_meta.json`, then softmax and probability averaging. Pass the SNR so the wrapper selects the nearest calibrated SNR value (-5, 0, 5, 10, 15, or 20 dB).

Plain receivers (`plain`, `plain_wide`) are deterministic, so increasing m does not improve their output. cVAE receivers sample m latent priors and average the m softmax vectors. The validation ablation found no measurable cVAE gain over the best plain receiver within the reported tolerance; the current selected controller table uses m=1.

## What is and is not connected

The validation and fallback harnesses can run encoder and receiver code in the same process. The Pi adaptive profiling script also runs a receiver locally on the Pi. This measures local computation; it does not send a packet to a separately running ground-station service.

The current controller lookup axes are SNR scenario, configured Pi-load category, and mission priority. The lookup returns encoder, k, receiver, m, and tau, but has no receiver-capacity input and no live link/load sensing. Receiver load/capacity measurements on a separate ground host are not part of the current committed results.

The finalized controller policy uses calibrated receiver outputs. Do not compare a Pi run that uses a legacy receiver export or manually overridden tau as though it were the exact validation-selected policy. The Pi profiling harness is for local latency/RSS characterization until its receiver artifact and calibration metadata are matched to the controller table.

For the current protocol, remaining limitations and exact run history, see `docs/experiment_contract.md`.

## Validation handoff (2026-12-05, Sanjay)

No model was retrained. The model archive Abishek restored is unchanged; the hash
of every file is in `results/receiver/model_versions.json` and matches
`results/experiment_manifest.json`. Full results: `results/receiver/RESULTS.md`.

### Why the controller must be rebuilt

The old active receiver accuracy, ablation, and calibration outputs included test-split results. Sanjay has now supplied a validation-only handoff. The replacement tables are marked with split=val; prior test-derived result files are preserved under results/receiver/frozen_test_reference/ and must not be used to select the controller.

experiments/build_receiver_capacity_table.py now fails closed unless the accuracy, encoder-k, receiver-choice, and tau inputs explicitly contain only validation rows. It rebuilds the 24-row base table and the 48-row receiver-capacity table. The receiver recommendation is plain/m=1 except for validation-supported small-encoder/plain-wide cases. Full uses k=16 at all SNRs; small uses k=16 through 5 dB and k=32 from 10 dB. Capacity values are configured scenarios based on Ubuntu/WSL CPU profiling, not live ground-station sensing.

Run the remaining Day 3 validation suite from the Ubuntu project root:

```bash
bash experiments/run_day3_final_validation.sh
```

The script rebuilds the lookup tables, evaluates all 48 operating conditions at packet-loss probabilities 0%, 5%, 10%, and 20%, runs validation-only threshold/reliability and matched-bit policy comparisons, saves plots, and writes the experiment manifest. Fresh outputs go under results/day3_validation_final/. It does not reopen the CIFAR-10 test partition.

### Validated recommendations for the controller

| Decision | Recommendation (validation) | File |
|---|---|---|
| Receiver | `plain`, m = 1, in 39/48 conditions. `plain_wide` only for the small encoder at k ≥ 32 and SNR ≥ 10 dB (+0.6 to +0.9 pp). Never a cVAE. | `receiver_choice_validation.csv` |
| m | 1. Larger m does not improve accuracy beyond tolerance. | `accuracy_vs_m.csv` |
| k, full encoder | 16 at every SNR (within 0.4 pp of the best; k = 64 costs 384 more bits). The current base table uses k = 64 at 5–20 dB. | `encoder_k_recommendation.csv` |
| k, small encoder | 16 up to 5 dB; 32 from 10 dB. At -5 dB more dims hurt (k = 64 is −1.5 pp). | same |
| tau | accuracy priority → `tau_acc90`, latency → `tau_cov80`. Rows with `acc90_attainable = false` carry tau = 1.0 (always reject, go to fallback). | `tau_recommendations.csv` |

A note on the builder's selection rule: for the accuracy priority,
`select_receiver` picks the higher validation mean even when the difference is
0.01 pp. To pick the lowest-cost validated receiver instead, choose `plain_wide`
only when it beats `plain` by more than 0.5 pp, as `receiver_choice_validation.csv`
does. Otherwise the roomy mode switches rows to `plain_wide` for differences far
below the noise.

The Pi-export decoder (`pi_deployment` `receiver_{small,full}.onnx`) is the jointly
trained baseline. The deployed `plain` receiver beats it by 0.5–2.7 pp and is
calibrated, so use `receiver_export/receiver_plain_*.onnx` with `OnnxReceiver` in
the controller path.

### Reproducing the validation tables (CPU, about 2 minutes)

```bash
python experiments/validate_receivers.py           # k sweep, m sweep, calibration, tau, receiver choice
python experiments/ablation_validation.py          # cVAE vs plain, 3 training x 3 channel seeds
python experiments/summarize_validation_handoff.py # joined m/cost/calibration table + plots
```
