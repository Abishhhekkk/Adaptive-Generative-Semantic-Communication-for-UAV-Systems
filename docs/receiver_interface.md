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
