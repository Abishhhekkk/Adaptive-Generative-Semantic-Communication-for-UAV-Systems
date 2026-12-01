# Plan reference

The existing `Project Plan.md` is the full source of truth. This starter uses
CIFAR-10 classification; small/full encoders with compatible maximum latent
size; candidate k values 16/32/48/64; 8-bit quantization; fixed total power;
AWGN and packet-loss simulation; receiver sample counts m=1/2/4/8; probability
averaging; and priority-dependent confidence rejection.

Populate the controller from validation results. No accuracy, latency, energy,
or comparative results are included or implied. Tune on validation data and
evaluate the test set after choices are finalized. Use real LDPC when feasible;
otherwise label the documented block-error fallback as an approximation.
