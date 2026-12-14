# Raspberry Pi adaptive stress comparison

Device: Raspberry Pi 3B+
Channel: simulated AWGN and hard-threshold JPEG fallback, not LDPC
Input: one CIFAR-10 cat image repeated
Settings: 10 dB SNR, tau=0.9, packet loss=0, 10 warm-ups, 500 measured runs
CPU stress: stress-ng with 3 CPU workers

| Policy | Encoder | k | Median latency | p95 latency | Peak RSS | Bits/image | Final prediction |
|---|---:|---:|---:|---:|---:|---:|---|
| High load, latency priority | small | 64 | 72.04 ms | 95.89 ms | 74.8 MB | 8280 | cat, correct |
| Normal load, accuracy priority | full | 48 | 72.15 ms | 128.02 ms | 73.6 MB | 8152 | cat, correct |

Both semantic predictions were rejected at tau=0.9; JPEG fallback produced the final prediction.
The small path had about 25% lower p95 latency in this run, with nearly equal median latency.

Energy estimate only: assuming 3.7 W whole-board power and multiplying by wall-clock latency:
- Small: about 267 mJ median and 355 mJ at p95.
- Full: about 267 mJ median and 474 mJ at p95.
Power was not measured during these runs.

Limitations: latency used one repeated image; JPEG uses a documented hard-threshold approximation, not LDPC; energy values are estimates.
