# Day 2 (Sanjay): cVAE receiver, ablation, m-sweep, calibration, parameter counts

## Run order (on the laptop with the real Day 1 checkpoints)
    python experiments/train_receivers.py --variants small full     # ~minutes; encoder frozen
    python experiments/receiver_ablation.py                          # writes results/receiver_*.csv
    pytest -q tests

`results/smoke_test/` holds outputs from a plumbing test with deliberately under-trained stand-in
encoders (2 epochs, JPEG-mirror CIFAR). They prove the code runs; they are NOT project results.

## What each receiver is
| arm | what it is | inputs | deployed params |
|---|---|---|---|
| plain_joint | Day 1 PlainReceiver, trained jointly with the encoder | received vector | 9,610 |
| plain_si | MLP trained on the frozen encoder, matched in size to the cVAE | received vector, k, SNR | 32,714 |
| cvae | conditional VAE: samples z ~ p(z given received, k, SNR), classifies per sample | received vector, k, SNR | 32,554 (55,882 incl. training-only posterior and reconstruction head) |

plain_si is the key control: it removes "retrained on a frozen encoder, bigger, knows k and SNR"
as explanations, so any cVAE-vs-plain_si difference is attributable to the generative/sampling part.

## Known limitations to state honestly
* Uses the Day 1 `transmit()` (noise fixed relative to 64 dims), i.e. smaller k gets a free SNR boost.
  Changing the convention requires retraining encoders, then rerunning both scripts.
* Receivers train on latents from un-augmented training images (cached once), unlike the encoders.
* Evaluation is on the validation split only: half fits the temperature, half reports. Test set untouched.
* m = repeated samples of the receiver on ONE received vector, not retransmissions; the channel noise
  is realised once. Deterministic receivers therefore cannot improve with m.
