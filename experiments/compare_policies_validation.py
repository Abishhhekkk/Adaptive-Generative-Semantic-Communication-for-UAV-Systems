"""Compare adaptive, fixed, threshold, and oracle policies on validation data.

The JPEG reference sweeps image quality to find the closest available mean bit
budget for each policy. Its channel remains a hard SNR threshold, not LDPC.
The oracle uses the true label to choose among candidate actions and is an
optimistic upper bound, not a deployable controller.
"""
import argparse
import csv
import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import evaluate_adaptive_validation as V  # noqa: E402
from semantic_comm.controller import Decision, validate_decision  # noqa: E402

JPEG_QUALITIES = (10, 20, 30, 40, 50, 60, 70, 75, 80, 90, 100)


def decision_key(decision):
    return (
        decision.encoder, decision.receiver, decision.k, decision.m,
        round(float(decision.tau), 8),
    )


def optional_float(value):
    value = (value or "").strip()
    if not value:
        return float("nan")
    try:
        return float(value)
    except ValueError:
        return float("nan")


def read_tau_recommendations(path):
    result = {}
    with Path(path).open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if int(row.get("m", 1)) != 1:
                continue
            key = (
                row["encoder"], row["receiver"], int(row["k"]),
                float(row["snr_db"]),
            )
            result[key] = {
                "accuracy": optional_float(row.get("tau_acc90")),
                "latency": optional_float(row.get("tau_cov80")),
            }
    return result


def calibrated_tau(tau_table, encoder, receiver, k, snr_db, priority):
    key = (encoder, receiver, k, float(snr_db))
    if key not in tau_table:
        raise KeyError(f"No m=1 calibrated tau for {key}")
    tau = tau_table[key][priority]
    if not np.isfinite(tau) or not 0.0 <= tau <= 1.0:
        raise ValueError(f"Invalid calibrated tau for {key}: {tau}")
    return tau


def make_fixed_decisions(snr_db):
    return {
        "fixed_full_k64": Decision("full", 64, 1, 0.0, "plain"),
        "fixed_small_k16": Decision("small", 16, 1, 0.0, "plain"),
    }


def make_threshold_decision(snr_db, load, priority, tau_table):
    # Prespecified simple rule: use the compact path below 5 dB,
    # under high Pi load, or for latency priority; otherwise use full/k64.
    if load == "high" or priority == "latency" or snr_db < 5.0:
        encoder, receiver, k = "small", "plain", 16
    else:
        encoder, receiver, k = "full", "plain", 64
    tau = calibrated_tau(tau_table, encoder, receiver, k, snr_db, priority)
    decision = Decision(encoder, k, 1, tau, receiver)
    validate_decision(decision)
    return decision


def main():
    parser = argparse.ArgumentParser(
        description="Compare validation-only controller policies and matched-bit JPEG."
    )
    parser.add_argument(
        "--table", type=Path,
        default=ROOT / "results/controller_table_calibrated_candidate.csv",
    )
    parser.add_argument(
        "--tau-table", type=Path,
        default=ROOT / "results/receiver/tau_recommendations.csv",
    )
    parser.add_argument("--per-class", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--validation-size", type=int, default=5000)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--packet-loss", type=float, default=0.0)
    parser.add_argument("--jpeg-quality", type=int, default=75)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    if args.per_class < 1:
        parser.error("--per-class must be at least 1")
    if args.validation_size < args.per_class * len(V.CLASSES):
        parser.error("--validation-size is too small for the requested balanced sample")
    if not 0.0 <= args.packet_loss <= 1.0:
        parser.error("--packet-loss must be between 0 and 1")
    if not 1 <= args.jpeg_quality <= 100:
        parser.error("--jpeg-quality must be between 1 and 100")

    table_entries = V.read_controller_table(args.table)
    tau_table = read_tau_recommendations(args.tau_table)
    images = V.validation_images(
        args.data_dir, args.per_class, args.split_seed, args.validation_size
    )
    image_by_index = {index: (image, label) for index, image, label in images}

    # Cache encoded JPEG payloads and predictions; quality is independent of
    # SNR, while this project's threshold model drops JPEG below 0 dB.
    qualities = tuple(sorted(set(JPEG_QUALITIES + (args.jpeg_quality,))))
    jpeg_payloads = {}
    jpeg_predictions = {}
    jpeg_mean_bits = {quality: 0.0 for quality in qualities}
    full_plain = V.load_receiver("plain", "full")

    for index, image, _ in images:
        for quality in qualities:
            buffer = io.BytesIO()
            Image.fromarray(image).save(buffer, format="JPEG", quality=quality)
            payload = buffer.getvalue()
            jpeg_payloads[(index, quality)] = payload
            jpeg_mean_bits[quality] += len(payload) * 8 / len(images)

            decoded = np.asarray(Image.open(io.BytesIO(payload)).convert("RGB"))
            latent = V.encode(decoded, "full")
            probabilities, _ = full_plain.predict(latent, m=1, seed=0, snr_db=10.0)
            jpeg_predictions[(index, quality)] = int(probabilities[0].argmax())

    action_cache = {}
    latent_cache = {}

    def evaluate_action(index, snr_db, decision):
        key = (
            index, float(snr_db), decision.encoder, decision.receiver,
            decision.k, decision.m, round(float(decision.tau), 8),
            args.packet_loss, args.seed,
        )
        if key in action_cache:
            return action_cache[key]

        image, true_label = image_by_index[index]
        latent_key = (index, decision.encoder)
        if latent_key not in latent_cache:
            latent_cache[latent_key] = V.encode(image, decision.encoder)
        latent = latent_cache[latent_key]

        image_seed = args.seed + index
        transmitted = V.prepare_transmission(
            latent, decision.k, snr_db, image_seed
        )
        received, packet_dropped = V.packet_loss(
            transmitted, args.packet_loss, np.random.default_rng(image_seed)
        )

        if packet_dropped:
            semantic_prediction, confidence, accepted = -1, 0.0, False
        else:
            probabilities, conf = V.load_receiver(
                decision.receiver, decision.encoder
            ).predict(
                received, m=decision.m, seed=image_seed, snr_db=snr_db
            )
            confidence = float(conf[0])
            semantic_prediction = int(probabilities[0].argmax())
            accepted = confidence >= decision.tau
            if not accepted:
                semantic_prediction = -1

        fallback_attempted = not accepted
        jpeg_payload = jpeg_payloads[(index, args.jpeg_quality)]
        jpeg_dropped = snr_db < 0.0
        if fallback_attempted:
            final_prediction = (
                -1 if jpeg_dropped
                else jpeg_predictions[(index, args.jpeg_quality)]
            )
        else:
            final_prediction = semantic_prediction

        # m controls receiver computation; only k 8-bit symbols are transmitted.
        bits = decision.k * 8
        if fallback_attempted:
            bits += len(jpeg_payload) * 8

        result = {
            "true_label": true_label,
            "prediction": final_prediction,
            "correct": int(final_prediction == true_label),
            "covered": int(final_prediction >= 0),
            "semantic_prediction": semantic_prediction,
            "semantic_confidence": confidence,
            "packet_dropped": int(packet_dropped),
            "fallback": int(fallback_attempted),
            "bits": bits,
            "encoder": decision.encoder,
            "receiver": decision.receiver,
            "k": decision.k,
            "m": decision.m,
            "tau": decision.tau,
        }
        action_cache[key] = result
        return result

    summary_rows = []
    detail_rows = []

    for condition, controller_decision in table_entries:
        snr_db, load, priority = condition[:3]
        receiver_capacity = condition[3] if len(condition) == 4 else "unspecified"
        fixed = make_fixed_decisions(snr_db)
        threshold = make_threshold_decision(
            snr_db, load, priority, tau_table
        )
        policies = {
            "adaptive_controller": controller_decision,
            **fixed,
            "simple_threshold": threshold,
        }

        policy_results = {}
        for policy, decision in policies.items():
            results = [
                evaluate_action(index, snr_db, decision)
                for index, _, _ in images
            ]
            policy_results[policy] = results

        # Label-aware oracle over controller choices available at this SNR,
        # plus the two fixed baselines and the simple threshold action.
        oracle_decisions = {}
        for candidate_condition, candidate in table_entries:
            candidate_snr = candidate_condition[0]
            candidate_capacity = (
                candidate_condition[3] if len(candidate_condition) == 4 else "unspecified"
            )
            if candidate_snr == snr_db and candidate_capacity == receiver_capacity:
                oracle_decisions[decision_key(candidate)] = candidate
        for candidate in list(fixed.values()) + [threshold]:
            oracle_decisions[decision_key(candidate)] = candidate
        oracle_pool = [
            [
                evaluate_action(index, snr_db, candidate)
                for candidate in oracle_decisions.values()
            ]
            for index, _, _ in images
        ]
        oracle_results = []
        for candidates in oracle_pool:
            selected = max(
                candidates,
                key=lambda row: (row["correct"], row["covered"], -row["bits"]),
            )
            oracle_results.append(selected)
        policy_results["oracle_upper_bound"] = oracle_results

        jpeg_q75_bits = jpeg_mean_bits[args.jpeg_quality]
        jpeg_q75_accuracy = (
            0.0 if snr_db < 0.0
            else sum(
                jpeg_predictions[(index, args.jpeg_quality)] == label
                for index, _, label in images
            ) / len(images)
        )

        for policy, results in policy_results.items():
            count = len(results)
            correct = sum(row["correct"] for row in results)
            covered = sum(row["covered"] for row in results)
            selective_correct = sum(
                row["correct"] for row in results if row["covered"]
            )
            fallback_rate = sum(row["fallback"] for row in results) / count
            mean_bits = sum(row["bits"] for row in results) / count
            matched_quality = min(
                qualities, key=lambda q: abs(jpeg_mean_bits[q] - mean_bits)
            )
            matched_jpeg_bits = jpeg_mean_bits[matched_quality]
            matched_jpeg_accuracy = (
                0.0 if snr_db < 0.0
                else sum(
                    jpeg_predictions[(index, matched_quality)] == label
                    for index, _, label in images
                ) / count
            )

            first = results[0]
            summary_rows.append({
                "snr_db": snr_db,
                "load": load,
                "priority": priority,
                "receiver_capacity": receiver_capacity,
                "policy": policy,
                "encoder": "per_image" if policy == "oracle_upper_bound" else first["encoder"],
                "receiver": "per_image" if policy == "oracle_upper_bound" else first["receiver"],
                "k": "per_image" if policy == "oracle_upper_bound" else first["k"],
                "m": "per_image" if policy == "oracle_upper_bound" else first["m"],
                "tau": "per_image" if policy == "oracle_upper_bound" else first["tau"],
                "images": count,
                "accuracy_rejects_wrong": correct / count,
                "coverage": covered / count,
                "accuracy_when_accepted": (
                    selective_correct / covered if covered else float("nan")
                ),
                "fallback_rate": fallback_rate,
                "mean_bits_per_image": mean_bits,
                "jpeg_q75_accuracy": jpeg_q75_accuracy,
                "jpeg_q75_mean_bits": jpeg_q75_bits,
                "matched_jpeg_quality": matched_quality,
                "matched_jpeg_accuracy": matched_jpeg_accuracy,
                "matched_jpeg_mean_bits": matched_jpeg_bits,
                "matched_bit_gap": matched_jpeg_bits - mean_bits,
                "matched_bit_gap_fraction": (
                    (matched_jpeg_bits - mean_bits) / mean_bits if mean_bits else float("nan")
                ),
                "threshold_rule": "small/k16 if SNR<5 dB or high load or latency priority; otherwise full/k64",
                "oracle_note": (
                    "label-aware upper bound over same-SNR candidate actions"
                    if policy == "oracle_upper_bound" else ""
                ),
                "channel_note": (
                    "JPEG quality sweep uses hard-threshold erasure below 0 dB; "
                    "not LDPC; FEC overhead excluded"
                ),
                "split": "CIFAR-10 training-partition validation split",
            })

            for index, result in zip((i for i, _, _ in images), results):
                detail_rows.append({
                    "dataset": "cifar10_train_validation",
                    "dataset_index": index,
                    "snr_db": snr_db,
                    "load": load,
                    "priority": priority,
                    "receiver_capacity": receiver_capacity,
                    "policy": policy,
                    "encoder": result["encoder"],
                    "receiver": result["receiver"],
                    "k": result["k"],
                    "m": result["m"],
                    "tau": result["tau"],
                    "true_class": V.CLASSES[result["true_label"]],
                    "semantic_prediction": (
                        V.CLASSES[result["semantic_prediction"]]
                        if result["semantic_prediction"] >= 0 else "REJECT"
                    ),
                    "semantic_confidence": round(result["semantic_confidence"], 6),
                    "semantic_packet_dropped": result["packet_dropped"],
                    "fallback_attempted": result["fallback"],
                    "prediction": (
                        V.CLASSES[result["prediction"]]
                        if result["prediction"] >= 0 else "REJECT"
                    ),
                    "correct": result["correct"],
                    "covered": result["covered"],
                    "bits": result["bits"],
                })

    results_dir = args.output_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    summary_path = results_dir / "policy_comparison_validation_summary.csv"
    detail_path = results_dir / "policy_comparison_validation_per_image.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=summary_rows[0].keys())
        writer.writeheader()
        writer.writerows(summary_rows)
    with detail_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=detail_rows[0].keys())
        writer.writeheader()
        writer.writerows(detail_rows)

    print(
        f"Validation only: {len(images)} balanced images "
        f"({args.per_class} per class); {len(table_entries)} controller conditions."
    )
    print("Policy | SNR/capacity/load/priority | accuracy | coverage | mean bits | matched JPEG q/acc/bits")
    for row in summary_rows:
        print(
            f"{row['policy']} | {row['snr_db']:>3g}/{row['receiver_capacity']}/{row['load']}/{row['priority']} | "
            f"{row['accuracy_rejects_wrong']:.1%} | {row['coverage']:.1%} | "
            f"{row['mean_bits_per_image']:.0f} | "
            f"q={row['matched_jpeg_quality']} "
            f"{row['matched_jpeg_accuracy']:.1%}/"
            f"{row['matched_jpeg_mean_bits']:.0f}"
        )
    print(
        "JPEG is a hard-threshold approximation, not LDPC; the oracle sees true labels "
        "and is not deployable."
    )
    print(f"Summary saved to {summary_path}")
    print(f"Per-image comparison saved to {detail_path}")


if __name__ == "__main__":
    main()
