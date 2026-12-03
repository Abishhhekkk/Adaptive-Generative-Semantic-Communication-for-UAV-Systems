# Receiver handoff: models, interface and how to connect them

Owner: Sanjay. Consumers: controller, adaptive/fallback harness, Pi scripts.

## Files

| Path | What it is |
|---|---|
| `checkpoints/small_joint.pt`, `checkpoints/full_joint.pt` | Encoder + jointly trained plain decoder (task-oriented learned non-generative baseline). Same format as before, so `prepare_pi.py`, `evaluate_sweep.py` and `repeat_sweep.py` work unchanged. |
| `checkpoints/pi_export/encoder_{small,full}.onnx`, `receiver_{small,full}.onnx` | Re-exported by `prepare_pi.py` from the two checkpoints above (input `image`/`received`, output `latent`/`logits`, unchanged names). |
| `checkpoints/receiver_export/receiver_{plain,plain_wide,cvae,cvae_fb}_{small,full}.onnx` | Ablation receivers, trained on the frozen encoders above. |
| `checkpoints/receiver_export/receiver_meta.json` | Per model: inputs, `stochastic`, `code_dim`, inference parameter count and the **per-SNR temperature** for calibration. |
| `checkpoints/receivers/*.pt` | PyTorch state dicts for every receiver and training seed (0, 1, 2). |
| `src/semantic_comm/onnx_receiver.py` | `OnnxReceiver`: one call that does sampling, temperature scaling and probability averaging. |
| `src/semantic_comm/receivers.py` | Model definitions (`PlainReceiver` lives in `models.py` as before). |
| `results/receiver/*.csv`, `results/receiver/plots/*.png` | All results (see `results/receiver/RESULTS.md`). |

Checkpoints and ONNX files are binaries; the plan says to share them via Drive or a
GitHub Release rather than committing them. `.gitignore` already ignores
`checkpoints/`.

## Input contract (unchanged)

Every receiver takes the received vector from `run_pi.prepare_transmission`
(or `train_cifar10.transmit`): the first k latent values, normalized to unit total
power, 8-bit quantized, AWGN with per-dimension variance `1 / (64 * SNR)`, then
zero padded to shape `(N, 64)` float32. A dropped packet should go straight to the
fallback path; do not feed zeros to the receiver.

## Calling a receiver

```python
from semantic_comm.onnx_receiver import OnnxReceiver
from semantic_comm.receiver import accept_or_reject

rx = OnnxReceiver("checkpoints/receiver_export/receiver_plain_wide_full.onnx")
received = prepare_transmission(latent, decision.k, snr_db, image_seed)   # (1, 64)
mean_p, confidence = rx.predict(received, m=decision.m, seed=image_seed, snr_db=snr_db)
label = accept_or_reject(mean_p, decision.tau)[0]     # -1 -> reject -> fallback
```

* `snr_db` selects the validation-fitted temperature for the nearest calibrated SNR
  (-5, 0, 5, 10, 15, 20). The tau values in `tau_recommendations.csv` assume this
  calibration, so always pass it.
* Plain receivers (`plain`, `plain_wide`) are deterministic: `m` has no effect, use m = 1.
* cVAE receivers take a second ONNX input `eps` of shape `(N, code_dim)`; `OnnxReceiver`
  draws it from `numpy.random.default_rng(seed)`, tiles the received vector m times and
  averages the m softmax outputs (the project aggregation rule), so results are
  reproducible per image seed.
* Raw ONNX use without the wrapper: `logits = session.run(["logits"], feed)[0]`, then
  `softmax(logits / T[snr])`, then average over the m rows.

## Wiring into the existing harness

`run_adaptive_fallback.py` / `evaluate_adaptive_fallback_batch.py` currently compute
`softmax(receiver.run(...))` directly. To use the new receivers, replace that block
with `OnnxReceiver.predict(...)` as above, and fill the `tau` column of
`results/controller_table.csv` from `results/receiver/tau_recommendations.csv`
(validation split only) for the matching encoder, receiver, k, SNR and m.

The controller table was built on the earlier encoder checkpoints. The encoders
were retrained here (same script, seed and split, 30 epochs). The full encoder
is now substantially more accurate, so `encoder_sweep.csv` and
`controller_table.csv` should be regenerated with `evaluate_sweep.py` /
`build_controller_table.py`, and the Pi ONNX files re-exported with
`prepare_pi.py`. The architectures did not change, so Pi latency profiling
remains valid.

## Re-running

```
python experiments/train_cifar10.py --variant small --epochs 30
python experiments/train_cifar10.py --variant full  --epochs 30
python experiments/receiver_ablation.py latents
python experiments/receiver_ablation.py train
python experiments/receiver_ablation.py evaluate
python experiments/receiver_ablation.py export
python experiments/summarize_receiver_results.py
```

`train_cifar10.py` now also reads the official binary batches from
`data/cifar-10-batches-bin` when present (same split as the torchvision path).
