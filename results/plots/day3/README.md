# Day 3 validation plots

These SVG figures use validation data only. No held-out test results were used to select or tune anything.

## Figures

- `accuracy_vs_snr_packet_loss.svg` — accuracy vs. SNR for 0%, 5%, 10%, and 20% simulated packet loss. Filters the packet-loss summary files to normal load and accuracy priority.
- `accuracy_vs_packet_loss.svg` — accuracy vs. packet-loss probability at −5 dB and 10 dB under the same controller settings.
- `policy_bits_accuracy_10db.svg` — validation accuracy vs. mean transmitted bits at 10 dB, normal load, accuracy priority. Includes the oracle reference and JPEG quality-75 point for context.
- `risk_coverage_10db.svg` — semantic receiver selective risk vs. acceptance coverage across the validation confidence-threshold sweep.

## Source data

- `results/packet_loss/{0p0,0p05,0p10,0p20}/adaptive_validation_summary.csv`
- `results/policy_comparison_validation_summary.csv`
- `results/risk_coverage_validation.csv`

The channel is simulated. JPEG is the documented hard-threshold block-error approximation, not LDPC; FEC overhead is excluded. The plotted scenarios are controlled settings, not live link measurements.