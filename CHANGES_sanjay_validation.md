# Sanjay validation update (2026-12-05)

Unzip at the repository root (the folder that contains `src/`, `experiments/`, `results/`).
40 files are added or replaced; nothing outside `docs/`, `experiments/`, `results/receiver/`
and `tests/` is touched. No model file changed, so the existing `receiver_models.zip`
is still current.

Delete these 4 stale files (test-split versions, now in `results/receiver/frozen_test_reference/`):
- results/receiver/tau_recommendations_controller.csv
- results/receiver/plots/accuracy_vs_m.png
- results/receiver/plots/accuracy_vs_snr.png
- results/receiver/plots/ece_vs_snr.png

Start with `results/receiver/RESULTS.md` (findings) and the "Validation handoff" section at
the end of `docs/receiver_interface.md` (what Abishek has to rerun, and recommendations).
