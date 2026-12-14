# Superseded capacity validation outputs

These files were produced before the validation-only receiver handoff replaced the active receiver tables. The controller builder then consumed a test-split accuracy-versus-m table, so the receiver decisions were test-informed even though the end-to-end image evaluator used the training-partition validation split.

Do not report these results as final or use them to tune. Preserve them for provenance. Rebuild the tables and system-level validation outputs with:

    bash experiments/run_day3_final_validation.sh

Fresh outputs are written to results/day3_validation_final/.
