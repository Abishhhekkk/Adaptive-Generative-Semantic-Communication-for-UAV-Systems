"""cVAE vs plain-decoder ablation, accuracy vs m, confidence calibration, parameter counts.

Uses ONLY the 5,000-image validation split (the test set stays untouched). The split is
halved: the first half fits the calibration temperature, the second half reports every number.

    python experiments/receiver_ablation.py
Writes results/receiver_ablation.csv, receiver_calibration.csv, receiver_params.csv,
receiver_ablation_summary.csv.
"""
import csv

import numpy as np
import torch

from receiver_common import (
    ROOT, K_VALUES, SNR_VALUES, LATENT_DIM, ConditionalVAEReceiver, PlainReceiver,
    SideInfoPlainReceiver, build_receivers, count_parameters, extract_latents,
    load_checkpoint, make_side_info, transmit,
)
from semantic_comm.metrics import accepted_accuracy
from semantic_comm.receiver import accept_or_reject, aggregate_probabilities

M_VALUES = (1, 2, 4, 8)
TAUS = (0.80, 0.90, 0.95)          # low / normal / high priority thresholds from config.yaml
EVAL_SEEDS = (123, 456, 789)       # channel-noise + receiver-sampling seeds
CALIB_SEED = 999
M_MAX = max(M_VALUES)
ARMS = ("plain_joint", "plain_si", "cvae")


def softmax_np(logits, T=1.0):
    z = logits.astype(np.float64) / T
    z -= z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def ece_score(probs, labels, bins=15):
    conf, pred = probs.max(axis=1), probs.argmax(axis=1)
    hit = (pred == labels).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (conf > lo) & (conf <= hi)
        if sel.any():
            total += sel.mean() * abs(hit[sel].mean() - conf[sel].mean())
    return float(total)


def nll_score(probs, labels):
    return float(-np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-12, None)).mean())


def mean_prob(logits, m, T=1.0):
    mean_p, _ = aggregate_probabilities(softmax_np(logits[:m], T))   # shared module: average, then max
    return mean_p.astype(np.float64)


def fit_temperature(logits, labels, m):
    """Single temperature minimising NLL of the m-sample averaged probabilities."""
    grid = np.exp(np.linspace(np.log(0.3), np.log(5.0), 120))
    scores = [nll_score(mean_prob(logits, m, T), labels) for T in grid]
    return float(grid[int(np.argmin(scores))])


@torch.no_grad()
def arm_logits(arms, name, received, side):
    """(M_MAX, batch, 10) logits. Deterministic arms repeat the same logits M_MAX times."""
    model = arms[name]
    if name == "plain_joint":
        out = model(received).unsqueeze(0).expand(M_MAX, -1, -1)
    else:
        out = model.sample_logits(received, side, M_MAX)
    return out.numpy()


def load_arms(variant):
    _, plain_joint = load_checkpoint(variant)
    cvae, plain_si = build_receivers()
    cvae.load_state_dict(torch.load(ROOT / "checkpoints" / f"{variant}_cvae.pt", weights_only=True)["state_dict"])
    ck = torch.load(ROOT / "checkpoints" / f"{variant}_plain_si.pt", weights_only=True)
    plain_si = SideInfoPlainReceiver(LATENT_DIM, ck["hidden"])
    plain_si.load_state_dict(ck["state_dict"])
    return {"plain_joint": plain_joint.eval(), "plain_si": plain_si.eval(), "cvae": cvae.eval()}


def bootstrap_ci(diff, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    means = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n_boot)]
    return float(diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    torch.set_num_threads(min(8, torch.get_num_threads()))
    out_dir = ROOT / "results"; out_dir.mkdir(exist_ok=True)
    ablation_rows, calib_rows, param_rows, summary_rows = [], [], [], []

    for variant in ("small", "full"):
        encoder, _ = load_checkpoint(variant)
        z_val, y_val = extract_latents(variant, encoder)["val"]
        order = torch.Generator().manual_seed(42)
        perm = torch.randperm(len(z_val), generator=order)
        calib_idx, eval_idx = perm[: len(perm) // 2], perm[len(perm) // 2:]
        arms = load_arms(variant)

        for name, mdl in arms.items():
            deployed = mdl.inference_parameters() if name == "cvae" else count_parameters(mdl)
            param_rows.append([variant, name, count_parameters(mdl), deployed])

        # ---- 1. fit temperatures on the calibration half, pooled over every (k, SNR)
        pooled = {a: [] for a in ARMS}; pooled_y = []
        for k in K_VALUES:
            for snr in SNR_VALUES:
                torch.manual_seed(CALIB_SEED + 100 * k + snr)
                z, y = z_val[calib_idx], y_val[calib_idx]
                received, side = transmit(z, k, snr), make_side_info(k, snr, len(z))
                for a in ARMS:
                    pooled[a].append(arm_logits(arms, a, received, side))
                pooled_y.append(y.numpy())
        pooled_y = np.concatenate(pooled_y)
        temps = {}
        for a in ARMS:
            logits = np.concatenate(pooled[a], axis=1)
            for m in M_VALUES:
                temps[(a, m)] = fit_temperature(logits, pooled_y, m)
                calib_rows.append([variant, a, m, round(temps[(a, m)], 3),
                                   round(ece_score(mean_prob(logits, m), pooled_y), 4),
                                   round(ece_score(mean_prob(logits, m, temps[(a, m)]), pooled_y), 4)])

        # ---- 2. evaluate on the held-out half
        y_eval = y_val[eval_idx].numpy()
        correct = {}      # (arm, m, snr, k, seed) -> bool array, for paired bootstrap
        records = {}
        for seed in EVAL_SEEDS:
            for k in K_VALUES:
                for snr in SNR_VALUES:
                    torch.manual_seed(seed * 7 + 100 * k + snr)
                    z = z_val[eval_idx]
                    received, side = transmit(z, k, snr), make_side_info(k, snr, len(z))
                    for a in ARMS:               # every arm sees the identical noisy vectors
                        logits = arm_logits(arms, a, received, side)
                        for m in M_VALUES:
                            p_raw = mean_prob(logits, m)
                            p_cal = mean_prob(logits, m, temps[(a, m)])
                            correct[(a, m, snr, k, seed)] = (p_raw.argmax(1) == y_eval)
                            rec = {"acc": float((p_raw.argmax(1) == y_eval).mean()),
                                   "nll": nll_score(p_raw, y_eval),
                                   "ece_raw": ece_score(p_raw, y_eval),
                                   "nll_cal": nll_score(p_cal, y_eval),
                                   "ece_cal": ece_score(p_cal, y_eval)}
                            for tau in TAUS:
                                sel_acc, cov = accepted_accuracy(accept_or_reject(p_cal, tau), y_eval)
                                rec[f"acc_at_{tau}"], rec[f"cov_at_{tau}"] = sel_acc, cov
                            records.setdefault((a, m, snr, k), []).append(rec)

        for (a, m, snr, k), recs in sorted(records.items()):
            keys = recs[0].keys()
            mean = {key: float(np.nanmean([r[key] for r in recs])) for key in keys}
            std_acc = float(np.std([r["acc"] for r in recs]))
            ablation_rows.append([variant, a, k, snr, m, k * 8, round(mean["acc"], 4), round(std_acc, 4),
                                  round(mean["nll"], 4), round(mean["ece_raw"], 4),
                                  round(mean["nll_cal"], 4), round(mean["ece_cal"], 4)]
                                 + [round(mean[f"{pre}_at_{tau}"], 4) for tau in TAUS for pre in ("acc", "cov")])

        # ---- 3. paired comparisons per SNR (averaged over k and seeds), bootstrap over images
        def per_image(a, m, snr):
            return np.mean([correct[(a, m, snr, k, s)] for k in K_VALUES for s in EVAL_SEEDS], axis=0)
        comparisons = [("cvae(m=1)", "plain_si", ("cvae", 1), ("plain_si", 1)),
                       ("cvae(m=8)", "plain_si", ("cvae", 8), ("plain_si", 1)),
                       ("cvae(m=8)", "plain_joint", ("cvae", 8), ("plain_joint", 1)),
                       ("cvae(m=8)", "cvae(m=1)", ("cvae", 8), ("cvae", 1))]
        for snr in SNR_VALUES:
            for lhs, rhs, (a1, m1), (a2, m2) in comparisons:
                mean_d, lo, hi = bootstrap_ci(per_image(a1, m1, snr) - per_image(a2, m2, snr))
                verdict = "first better" if lo > 0 else "second better" if hi < 0 else "no clear difference"
                summary_rows.append([variant, snr, lhs, rhs, round(mean_d, 4), round(lo, 4), round(hi, 4), verdict])

    def write(name, header, rows):
        with (out_dir / name).open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(header); w.writerows(rows)

    head = ["encoder", "receiver", "k", "snr_db", "m", "bits_per_image", "accuracy", "accuracy_std_over_seeds",
            "nll_raw", "ece_raw", "nll_calibrated", "ece_calibrated"]
    head += [f"{pre}_tau{tau}" for tau in TAUS for pre in ("accepted_accuracy", "coverage")]
    write("receiver_ablation.csv", head, ablation_rows)
    write("receiver_calibration.csv", ["encoder", "receiver", "m", "temperature", "ece_before", "ece_after"], calib_rows)
    write("receiver_params.csv", ["encoder", "receiver", "total_trainable_params", "deployed_params"], param_rows)
    write("receiver_ablation_summary.csv",
          ["encoder", "snr_db", "first", "second", "mean_acc_diff", "ci95_low", "ci95_high", "verdict"], summary_rows)

    print("\nPARAMETER COUNTS"); [print("  ", r) for r in param_rows]
    print("\nPAIRED ACCURACY DIFFERENCES (averaged over k, 3 seeds; 95% bootstrap CI over images)")
    for r in summary_rows:
        print(f"  {r[0]:5s} SNR {r[1]:3d} dB  {r[2]:10s} - {r[3]:11s} {r[4]:+.4f} [{r[5]:+.4f},{r[6]:+.4f}]  {r[7]}")


if __name__ == "__main__":
    main()
