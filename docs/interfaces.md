# Initial interface contract

| Component | Input | Output |
|---|---|---|
| Encoder | CIFAR-10 images, variant E, requested k | latent vector, compatible maximum dimension 64 |
| Quantizer | latent vector | 8-bit integer codes and dequantized vector |
| Channel | vector, SNR, packet-loss probability, seeded RNG | received vector and drop flag |
| Receiver | received representation, m samples | class probability vectors |
| Aggregator | m probability vectors | mean probabilities and max confidence |
| Controller | SNR, Pi load, priority | E, k, m, tau from a validation-populated table |
| Acceptance | mean probabilities, tau | predicted class or -1 (reject) |

Keep total transmission power fixed as k changes. Initial payload accounting is
k * 8 bits; report framing and channel-code overhead separately when implemented.
CIFAR-10 classification is the task; image reconstruction quality is out of scope.

Abishek: channel, controller, JPEG+LDPC baseline, experiment harness, metrics,
Pi deployment and profiling. Sanjay: model training, encoder and receiver models,
plain task-oriented receiver, cVAE and confidence calibration. Configuration and
integration are shared.
