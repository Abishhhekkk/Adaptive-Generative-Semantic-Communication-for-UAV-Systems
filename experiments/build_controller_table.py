import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from semantic_comm.controller import Decision, LookupController, validate_decision

sweep_path = ROOT / "results" / "encoder_sweep.csv"
output_path = ROOT / "results" / "controller_table.csv"

if not sweep_path.exists():
    raise SystemExit(f"Missing validation sweep: {sweep_path}")

by_condition = {}
with sweep_path.open(newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        key = (row["encoder"], float(row["snr_db"]))
        by_condition.setdefault(key, []).append(row)

table = {}
output_rows = []

for snr_db in (-5, 0, 5, 10, 15, 20):
    for load in ("normal", "high"):
        for priority in ("accuracy", "latency"):
            # Pi stress p95: small 10.49 ms; full 63.97 ms.
            encoder_name = "small" if load == "high" or priority == "latency" else "full"
            candidates = by_condition.get((encoder_name, float(snr_db)), [])
            if not candidates:
                raise SystemExit(f"No sweep result for {encoder_name} at {snr_db} dB")

            best = max(
                candidates,
                key=lambda r: (
                    float(r["validation_accuracy"]),
                    -int(r["k"]),
                ),
            )
            decision = Decision(
                encoder=encoder_name,
                k=int(best["k"]),
                m=1,
                tau=0.0,
            )
            validate_decision(decision)
            key = (float(snr_db), load, priority)
            table[key] = decision
            output_rows.append([
                snr_db, load, priority, encoder_name, decision.k,
                decision.m, decision.tau, best["validation_accuracy"],
            ])

controller = LookupController(table)
for key, decision in table.items():
    assert controller.select(*key) == decision

output_path.parent.mkdir(parents=True, exist_ok=True)
with output_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow([
        "snr_db", "load", "priority", "encoder", "k", "m", "tau",
        "validation_accuracy",
    ])
    writer.writerows(output_rows)

print(f"Created {len(output_rows)} validated lookup entries: {output_path}")
print("Draft policy uses Pi load measurements; m=1 and tau=0 are temporary placeholders.")
