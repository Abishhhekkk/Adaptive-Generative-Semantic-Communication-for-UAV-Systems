"""Validation-only encoder/receiver evaluation with the agreed integration protocol.

Everything here uses the CIFAR-10 *training-partition* validation split only
(torch.randperm(50000, seed 42), first 5,000 indices). No test image is read.

Protocol (identical to evaluate_adaptive_validation.py):
  * latent = ONNX encoder (checkpoints/pi_export) on prepare_pil(image)
  * received = run_pi.prepare_transmission(latent, k, snr_db, seed=base + dataset_index)
    (unit total power over k values, 8-bit quantization, AWGN, zero padding)
  * deployed receivers via OnnxReceiver.predict(received, m, seed=base + dataset_index,
    snr_db) for plain / plain_wide / cvae / cvae_fb (per-SNR temperature applied);
    the jointly trained plain decoder (pi_export/receiver_{small,full}.onnx) = the
    task-oriented learned non-generative baseline, softmax of its raw logits.
  * base = 42 is the agreed channel seed. Two extra channel realisations
    (base 10042 and 20042) are added only to measure channel-noise spread.

Writes to results/receiver/:
  encoder_k_validation.csv        accuracy per encoder x receiver x k x SNR (m=1)
  encoder_k_steps_validation.csv  paired gain of each extra 16 dims (128 bits)
  encoder_k_recommendation.csv    smallest k that is within tolerance of the best k
  accuracy_vs_m.csv               m = 1, 2, 4, 8 (same columns the controller builders read)
  calibration_validation.csv      ECE / Brier / NLL raw and calibrated, per condition
  tau_recommendations.csv         validation tau (same columns the builders read) + accepted ECE
  receiver_choice_validation.csv  lowest-cost receiver within tolerance of the best
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "pi_deployment"))
sys.path.insert(0, str(ROOT / "experiments"))

from run_pi import prepare_transmission  # noqa: E402
from run_adaptive_fallback import prepare_pil  # noqa: E402
from semantic_comm.data import load_cifar10_arrays, split_indices  # noqa: E402
from semantic_comm.onnx_receiver import OnnxReceiver  # noqa: E402

K_VALUES = (16, 32, 48, 64)
SNR_VALUES = (-5, 0, 5, 10, 15, 20)
M_VALUES = (1, 2, 4, 8)
BASES = (42, 10042, 20042)          # 42 = agreed seed; others only for spread
VARIANTS = ("small", "full")
RECEIVERS = ("joint", "plain", "plain_wide", "cvae", "cvae_fb")
OUT = ROOT / "results" / "receiver"
TOL = 0.005                         # 0.5 percentage point practical tolerance


def softmax(x):
    x = x - x.max(-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(-1, keepdims=True)


def ece(conf, correct, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        sel = idx == b
        if sel.any():
            total += sel.mean() * abs(correct[sel].mean() - conf[sel].mean())
    return float(total)


def encode(variant, images):
    sess = ort.InferenceSession(str(ROOT / f"checkpoints/pi_export/encoder_{variant}.onnx"),
                                providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    return np.concatenate([sess.run(["latent"], {name: prepare_pil(Image.fromarray(im))})[0]
                           for im in images]).astype(np.float32)


def transmit_all(latent, k, snr, base, indices):
    return np.concatenate([prepare_transmission(latent[i:i + 1], k, snr, base + int(idx))
                           for i, idx in enumerate(indices)])


class Joint:
    """Jointly trained plain decoder exported for the Pi (no temperature)."""
    def __init__(self, variant):
        self.s = ort.InferenceSession(str(ROOT / f"checkpoints/pi_export/receiver_{variant}.onnx"),
                                      providers=["CPUExecutionProvider"])
        self.name = self.s.get_inputs()[0].name

    def probs(self, received):
        out = np.concatenate([self.s.run(["logits"], {self.name: received[i:i + 1]})[0]
                              for i in range(len(received))])
        p = softmax(out)
        return p[None], p[None]            # (m=1, N, 10) raw and "calibrated" identical


class Deployed:
    def __init__(self, variant, kind):
        self.rx = OnnxReceiver(ROOT / f"checkpoints/receiver_export/receiver_{kind}_{variant}.onnx")

    def probs(self, received, seeds, snr, m):
        """(m, N, 10) raw and temperature-scaled per-sample probabilities, generated exactly
        as OnnxReceiver.predict(received[i:i+1], m, seed=seeds[i], snr_db=snr) does."""
        rx, n = self.rx, len(received)
        if not rx.stochastic:
            lg = rx.session.run(["logits"], {"received": received})[0][None]
        else:
            eps = np.concatenate([np.random.default_rng(int(s)).standard_normal((m, rx.code_dim))
                                  for s in seeds]).astype(np.float32)          # (n*m, code)
            tiled = np.repeat(received, m, axis=0)                              # image-major
            lg = rx.session.run(["logits"], {"received": tiled, "eps": eps})[0]
            lg = lg.reshape(n, m, -1).transpose(1, 0, 2)                        # (m, n, 10)
        return softmax(lg), softmax(lg / rx.temperature(snr))


def evaluate(args):
    x_train, y_train, _, _ = load_cifar10_arrays(ROOT / "data")
    _, val_idx = split_indices(42)
    val_idx = np.asarray(val_idx[:args.n_images])
    images, labels = x_train[val_idx], y_train[val_idx]
    per_image = []          # long records aggregated later
    store = {}              # (variant, rx, base, k, snr, m) -> (correct, conf_raw, conf_cal)
    for variant in VARIANTS:
        t = time.time()
        latent = encode(variant, images)
        rxs = {"joint": Joint(variant)}
        rxs.update({k: Deployed(variant, k) for k in RECEIVERS if k != "joint"})
        for base in BASES:
            seeds = base + val_idx
            for k in K_VALUES:
                for snr in SNR_VALUES:
                    received = transmit_all(latent, k, snr, base, val_idx)
                    for name, rx in rxs.items():
                        if name == "joint":
                            p_raw, p_cal = rx.probs(received)
                        else:
                            p_raw, p_cal = rx.probs(received, seeds, snr, max(M_VALUES))
                        ms = M_VALUES if p_raw.shape[0] > 1 else (1,)
                        for m in ms:
                            pr, pc = p_raw[:m].mean(0), p_cal[:m].mean(0)
                            pred = pc.argmax(-1)
                            store[(variant, name, base, k, snr, m)] = (
                                (pred == labels).astype(np.int8), pr.max(-1).astype(np.float32),
                                pc.max(-1).astype(np.float32), pc[np.arange(len(labels)), labels])
        print(f"{variant}: {time.time() - t:.0f}s", flush=True)
    return store, labels


def summarize(store, labels, meta):
    OUT.mkdir(parents=True, exist_ok=True)
    N = len(labels)

    def pooled(variant, rx, k, snr, m):
        parts = [store[(variant, rx, b, k, snr, m)] for b in BASES]
        return [np.concatenate([p[i] for p in parts]) for i in range(4)]

    # ---------------- accuracy vs m (same schema as before + split/ci) ----------------
    rows = []
    for (variant, rx, base, k, snr, m), (c, *_) in store.items():
        rows.append(dict(encoder=variant, receiver=rx, base=base, k=k, snr_db=snr, m=m,
                         acc=c.mean()))
    acc = pd.DataFrame(rows)
    per_k = (acc.groupby(["encoder", "receiver", "k", "snr_db", "m"]).acc
             .agg(mean="mean", std="std", n="count").reset_index())
    kavg = (acc.groupby(["encoder", "receiver", "base", "snr_db", "m"]).acc.mean().reset_index()
            .groupby(["encoder", "receiver", "snr_db", "m"]).acc
            .agg(mean="mean", std="std", n="count").reset_index())
    kavg.insert(2, "k", "avg")
    agreed = acc[acc.base == 42].set_index(["encoder", "receiver", "k", "snr_db", "m"]).acc
    per_k["acc_agreed_seed42"] = [agreed.get((r.encoder, r.receiver, r.k, r.snr_db, r.m))
                                  for r in per_k.itertuples()]
    p = per_k["mean"]
    per_k["ci95_halfwidth"] = 1.96 * np.sqrt(p * (1 - p) / (N * len(BASES)))
    vs_m = pd.concat([kavg, per_k.astype({"k": str})], ignore_index=True)
    det = vs_m[vs_m.receiver.isin(["joint", "plain", "plain_wide"])]
    vs_m = pd.concat([vs_m[~vs_m.receiver.isin(["joint", "plain", "plain_wide"])].assign(note=""),
                      pd.concat([det.assign(m=mm, note="deterministic: identical to m=1")
                                 for mm in M_VALUES])], ignore_index=True)
    vs_m.insert(0, "split", "val")
    vs_m.sort_values(["encoder", "receiver", "k", "snr_db", "m"]).round(6).to_csv(
        OUT / "accuracy_vs_m.csv", index=False)

    # ---------------- encoder k sweep (m = 1) ----------------
    krows, steps, recs = [], [], []
    for variant in VARIANTS:
        for rx in ("joint", "plain", "plain_wide", "cvae_fb"):
            for snr in SNR_VALUES:
                corr = {k: pooled(variant, rx, k, snr, 1)[0].astype(float) for k in K_VALUES}
                best_k = max(K_VALUES, key=lambda k: corr[k].mean())
                for k in K_VALUES:
                    d = corr[k] - corr[best_k]
                    se = d.std(ddof=1) / np.sqrt(len(d))
                    krows.append(dict(split="val", encoder=variant, receiver=rx, k=k, snr_db=snr,
                                      bits_per_image=8 * k, accuracy=corr[k].mean(),
                                      acc_agreed_seed42=store[(variant, rx, 42, k, snr, 1)][0].mean(),
                                      best_k=best_k, gap_to_best=d.mean(), gap_se=se))
                for lo, hi in zip(K_VALUES[:-1], K_VALUES[1:]):
                    d = corr[hi] - corr[lo]
                    se = d.std(ddof=1) / np.sqrt(len(d))
                    steps.append(dict(split="val", encoder=variant, receiver=rx, snr_db=snr,
                                      from_k=lo, to_k=hi, extra_bits=8 * (hi - lo),
                                      gain=d.mean(), gain_se=se,
                                      gain_pp_per_100_bits=100 * d.mean() / (8 * (hi - lo)) * 100,
                                      significant=bool(d.mean() > 2 * se),
                                      justified=bool(d.mean() > max(TOL, 2 * se))))
                ok = [k for k in K_VALUES if corr[best_k].mean() - corr[k].mean() <= TOL]
                k_rec = min(ok)
                recs.append(dict(split="val", encoder=variant, receiver=rx, snr_db=snr,
                                 recommended_k=k_rec, bits=8 * k_rec,
                                 accuracy_at_recommended=corr[k_rec].mean(), best_k=best_k,
                                 best_accuracy=corr[best_k].mean(),
                                 accuracy_k64=corr[64].mean(), bits_saved_vs_k64=8 * (64 - k_rec),
                                 rule=f"smallest k within {TOL * 100:.1f} pp of the best k "
                                      f"(pooled over {len(BASES)} channel seeds x {N} images)"))
    pd.DataFrame(krows).round(6).to_csv(OUT / "encoder_k_validation.csv", index=False)
    pd.DataFrame(steps).round(6).to_csv(OUT / "encoder_k_steps_validation.csv", index=False)
    pd.DataFrame(recs).round(6).to_csv(OUT / "encoder_k_recommendation.csv", index=False)

    # ---------------- calibration + tau ----------------
    cal, taus = [], []
    for variant in VARIANTS:
        for rx in RECEIVERS:
            ms = (1,) if rx in ("joint", "plain", "plain_wide") else M_VALUES
            for m in ms:
                for snr in SNR_VALUES:
                    for k in list(K_VALUES) + ["avg"]:
                        ks = K_VALUES if k == "avg" else (k,)
                        parts = [pooled(variant, rx, kk, snr, m) for kk in ks]
                        c, cr, cc, ptrue = [np.concatenate([p[i] for p in parts]) for i in range(4)]
                        c = c.astype(float)
                        T = 1.0 if rx == "joint" else meta[f"receiver_{rx}_{variant}.onnx"][
                            "temperature_by_snr_db"][str(snr)]
                        row = dict(split="val", encoder=variant, receiver=rx, k=k, snr_db=snr, m=m,
                                   temperature=T, accuracy=c.mean(),
                                   mean_conf_raw=cr.mean(), ece_raw=ece(cr, c),
                                   mean_conf_cal=cc.mean(), ece_cal=ece(cc, c),
                                   nll_cal=float(-np.log(np.clip(ptrue, 1e-12, 1)).mean()))
                        order = np.argsort(-cc, kind="stable")
                        cum = np.cumsum(c[order]) / np.arange(1, len(c) + 1)
                        for cov in (0.8, 0.6):
                            j = int(round(cov * len(c))) - 1
                            row[f"acc_at_{int(cov * 100)}pct_coverage"] = cum[j]
                        cal.append(row)
                        if k == "avg":
                            continue
                        t = dict(split="val", encoder=variant, receiver=rx, temperature=T, k=k,
                                 snr_db=snr, m=m, accuracy=c.mean())
                        for cov in (80, 60):
                            j = int(round(cov / 100 * len(c))) - 1
                            t[f"tau_cov{cov}"], t[f"acc_cov{cov}"] = float(cc[order[j]]), cum[j]
                        for target in (85, 90, 95):
                            okj = np.flatnonzero((cum >= target / 100)
                                                 & (np.arange(1, len(c) + 1) >= 0.05 * len(c)))
                            if len(okj):
                                j = okj[-1]
                                t[f"tau_acc{target}"] = float(cc[order[j]])
                                t[f"coverage_acc{target}"] = (j + 1) / len(c)
                            else:
                                # Target unreachable on validation: tau = 1.0 rejects everything
                                # (send to fallback). Flagged so it is never mistaken for a fit.
                                t[f"tau_acc{target}"], t[f"coverage_acc{target}"] = 1.0, 0.0
                            t[f"acc{target}_attainable"] = bool(len(okj))
                        for name in ("acc90", "cov80"):
                            tau = t[f"tau_{name}"]
                            sel = cc >= tau
                            t[f"accepted_ece_{name}"] = ece(cc[sel], c[sel]) if sel.any() else np.nan
                            t[f"accepted_acc_{name}"] = c[sel].mean() if sel.any() else np.nan
                            t[f"coverage_{name}_at_tau"] = sel.mean()
                        taus.append(t)
    pd.DataFrame(cal).round(6).to_csv(OUT / "calibration_validation.csv", index=False)
    pd.DataFrame(taus).round(6).to_csv(OUT / "tau_recommendations.csv", index=False)

    # ---------------- lowest-cost receiver within tolerance ----------------
    cost_order = ["plain", "plain_wide", "cvae_fb", "cvae"]    # by inference params/MACs at m=1
    choice = []
    for variant in VARIANTS:
        for k in K_VALUES:
            for snr in SNR_VALUES:
                cands = {}
                for rx in cost_order:
                    for m in ((1,) if rx.startswith("plain") else M_VALUES):
                        cands[(rx, m)] = pooled(variant, rx, k, snr, m)[0].astype(float)
                best = max(cands, key=lambda key: cands[key].mean())
                plain_d = cands[("plain", 1)] - cands[best]
                se = plain_d.std(ddof=1) / np.sqrt(len(plain_d))
                pick = ("plain", 1)
                if -plain_d.mean() > max(TOL, 2 * se):
                    pick = best if best[0] != "plain_wide" else ("plain_wide", 1)
                choice.append(dict(split="val", encoder=variant, k=k, snr_db=snr,
                                   best_receiver=best[0], best_m=best[1],
                                   best_accuracy=cands[best].mean(),
                                   plain_accuracy=cands[("plain", 1)].mean(),
                                   plain_wide_accuracy=cands[("plain_wide", 1)].mean(),
                                   cvae_m8_accuracy=cands[("cvae", 8)].mean(),
                                   cvae_fb_m8_accuracy=cands[("cvae_fb", 8)].mean(),
                                   plain_gap_to_best=plain_d.mean(), plain_gap_se=se,
                                   recommended_receiver=pick[0], recommended_m=pick[1]))
    pd.DataFrame(choice).round(6).to_csv(OUT / "receiver_choice_validation.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-images", type=int, default=5000)
    args = ap.parse_args()
    meta = json.loads((ROOT / "checkpoints/receiver_export/receiver_meta.json").read_text())
    store, labels = evaluate(args)
    summarize(store, labels, meta)
    print("wrote validation tables to", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
