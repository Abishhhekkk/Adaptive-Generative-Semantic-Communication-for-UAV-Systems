"""cVAE vs. plain receiver ablation, accuracy-vs-m sweep, calibration and tau.

Encoders are frozen (checkpoints/{small,full}_joint.pt from train_cifar10.py).
Receivers are trained on cached encoder latents with the same channel as
``train_cifar10.transmit`` (unit total power over the k sent values, 8-bit
quantization, AWGN with per-dimension variance 1 / (64 * SNR), zero padding).

Steps (run in order):
    python experiments/receiver_ablation.py latents
    python experiments/receiver_ablation.py train
    python experiments/receiver_ablation.py evaluate
    python experiments/receiver_ablation.py export

Validation data (5,000 images held out of the training set, same split as
train_cifar10.py) is used for model selection, temperature scaling and tau.
The CIFAR-10 test set is evaluated once with the finalized settings.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from semantic_comm.data import load_cifar10_arrays, normalize, split_indices
from semantic_comm.models import make_encoder
from semantic_comm.receivers import (
    CVAEReceiver, cvae_loss, inference_parameter_count, make_receiver,
)

K_VALUES = (16, 32, 48, 64)
SNR_VALUES = (-5, 0, 5, 10, 15, 20)
M_VALUES = (1, 2, 4, 8)
LATENT_DIM = 64
VARIANTS = ("small", "full")
KINDS = ("plain", "plain_wide", "cvae", "cvae_fb")
TRAIN_SEEDS = (0, 1, 2)
CHANNEL_SEEDS = (100, 101, 102)
AUG_PASSES = 4
CKPT = ROOT / "checkpoints"
OUT = ROOT / "results" / "receiver"


# --------------------------------------------------------------------------
# Channel: identical to train_cifar10.transmit, but k and SNR may vary per row.
# --------------------------------------------------------------------------
def transmit_mixed(latent, k, snr_db, generator=None):
    n = latent.shape[0]
    k = torch.as_tensor(k).expand(n) if torch.as_tensor(k).dim() == 0 else torch.as_tensor(k)
    snr = torch.as_tensor(snr_db, dtype=torch.float32)
    snr = snr.expand(n) if snr.dim() == 0 else snr
    mask = (torch.arange(LATENT_DIM).unsqueeze(0) < k.unsqueeze(1)).float()
    z = latent * mask
    z = z / z.square().sum(1, keepdim=True).clamp_min(1e-8).sqrt()
    z = torch.round((z.clamp(-1, 1) + 1) * 127.5) / 127.5 - 1
    noise_std = (1.0 / (LATENT_DIM * 10.0 ** (snr / 10.0))).sqrt().unsqueeze(1)
    noise = torch.randn(z.shape, generator=generator) * noise_std
    return (z + noise) * mask


# --------------------------------------------------------------------------
# Step 1: cache encoder latents
# --------------------------------------------------------------------------
def augment(batch_uint8, rng):
    """Random crop (pad 4) + horizontal flip, as in train_cifar10.py."""
    n = batch_uint8.shape[0]
    padded = np.pad(batch_uint8, ((0, 0), (4, 4), (4, 4), (0, 0)))
    out = np.empty_like(batch_uint8)
    ox, oy = rng.integers(0, 9, n), rng.integers(0, 9, n)
    flip = rng.random(n) < 0.5
    for i in range(n):
        img = padded[i, oy[i]:oy[i] + 32, ox[i]:ox[i] + 32]
        out[i] = img[:, ::-1] if flip[i] else img
    return out


@torch.no_grad()
def encode(encoder, images_uint8, batch=500):
    outs = []
    for s in range(0, len(images_uint8), batch):
        outs.append(encoder(torch.from_numpy(normalize(images_uint8[s:s + batch]))))
    return torch.cat(outs).numpy().astype(np.float32)


def cmd_latents(args):
    torch.set_num_threads(args.threads)
    x_train, y_train, x_test, y_test = load_cifar10_arrays(ROOT / "data")
    train_idx, val_idx = split_indices(42)
    rng = np.random.default_rng(0)
    for variant in args.variants:
        ck = torch.load(CKPT / f"{variant}_joint.pt", map_location="cpu", weights_only=True)
        enc = make_encoder(variant, LATENT_DIM)
        enc.load_state_dict(ck["encoder_state_dict"])
        enc.eval()
        t = time.time()
        xt = x_train[train_idx]
        train_lat = np.concatenate([encode(enc, augment(xt, rng)) for _ in range(AUG_PASSES)])
        np.savez_compressed(
            CKPT / f"latents_{variant}.npz",
            train=train_lat, train_y=np.tile(y_train[train_idx], AUG_PASSES),
            val=encode(enc, x_train[val_idx]), val_y=y_train[val_idx],
            test=encode(enc, x_test), test_y=y_test,
        )
        print(f"{variant}: cached latents in {time.time() - t:.0f}s")


def load_latents(variant):
    d = np.load(CKPT / f"latents_{variant}.npz")
    return {k: torch.from_numpy(d[k]) for k in d.files}


# --------------------------------------------------------------------------
# Step 2: train receivers
# --------------------------------------------------------------------------
@torch.no_grad()
def grid_accuracy(model, kind, lat, y, seed=7, m=1):
    """Mean accuracy over the full (k, SNR) grid; used for model selection."""
    model.eval()
    g = torch.Generator().manual_seed(seed)
    accs = []
    for k in K_VALUES:
        for snr in SNR_VALUES:
            r = transmit_mixed(lat, k, snr, g)
            logits = model.sample_logits(r, m, g).softmax(-1).mean(0) if kind.startswith("cvae") else model(r)
            accs.append((logits.argmax(-1) == y).float().mean().item())
    return float(np.mean(accs))


def train_receiver(kind, variant, seed, data, epochs, log_rows):
    torch.manual_seed(seed)
    model = make_receiver(kind, LATENT_DIM, 10)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    steps = epochs * (len(data["train_y"]) // 256)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
    lat, ys = data["train"], data["train_y"]
    k_choices, snr_choices = torch.tensor(K_VALUES), torch.tensor(SNR_VALUES, dtype=torch.float32)
    best, best_state = -1.0, None
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(ys))
        loss_sum = n = 0
        for s in range(0, len(ys) - 255, 256):
            idx = perm[s:s + 256]
            z, y = lat[idx], ys[idx]
            k = k_choices[torch.randint(len(K_VALUES), (len(idx),))]
            snr = snr_choices[torch.randint(len(SNR_VALUES), (len(idx),))]
            r = transmit_mixed(z, k, snr)
            if kind.startswith("cvae"):
                beta = min(1.0, epoch / max(1, epochs // 3))  # KL warm-up
                loss = cvae_loss(model.training_outputs(r, z), y, z, beta=beta,
                                 free_bits=0.25 if kind == "cvae_fb" else 0.0)
            else:
                loss = F.cross_entropy(model(r), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += loss.item() * len(idx)
            n += len(idx)
        val = grid_accuracy(model, kind, data["val"], data["val_y"])
        log_rows.append([variant, kind, seed, epoch, loss_sum / n, val])
        if val > best:
            best, best_state = val, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, best


def cmd_train(args):
    torch.set_num_threads(args.threads)
    OUT.mkdir(parents=True, exist_ok=True)
    (CKPT / "receivers").mkdir(parents=True, exist_ok=True)
    log_rows, summary = [], []
    for variant in args.variants:
        data = load_latents(variant)
        for kind in KINDS:
            for seed in TRAIN_SEEDS:
                t = time.time()
                model, best = train_receiver(kind, variant, seed, data, args.epochs, log_rows)
                torch.save({"kind": kind, "variant": variant, "seed": seed,
                            "state_dict": model.state_dict(),
                            "val_grid_accuracy_m1": best},
                           CKPT / "receivers" / f"{kind}_{variant}_seed{seed}.pt")
                summary.append([variant, kind, seed, best, time.time() - t])
                print(f"{variant:5s} {kind:10s} seed={seed} val_grid_acc={best:.4f} "
                      f"({time.time() - t:.0f}s)", flush=True)
    write_csv(OUT / f"receiver_training_log_{'_'.join(args.variants)}.csv",
              ["encoder", "receiver", "train_seed", "epoch", "train_loss", "val_grid_accuracy_m1"],
              log_rows)


# --------------------------------------------------------------------------
# Step 3: evaluation helpers
# --------------------------------------------------------------------------
def load_receiver(kind, variant, seed):
    ck = torch.load(CKPT / "receivers" / f"{kind}_{variant}_seed{seed}.pt",
                    map_location="cpu", weights_only=True)
    model = make_receiver(kind, LATENT_DIM, 10)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model


@torch.no_grad()
def sample_logits(model, kind, received, m, generator, mc_dropout=False):
    """(m, N, 10) logits. Plain receivers are deterministic unless mc_dropout=True."""
    if kind.startswith("cvae"):
        return model.sample_logits(received, m, generator)
    if not mc_dropout:
        return model(received).unsqueeze(0).expand(m, -1, -1)
    model.train()  # enable dropout only
    torch.manual_seed(int(torch.randint(0, 2**31 - 1, (1,), generator=generator)))
    out = torch.stack([model(received) for _ in range(m)])
    model.eval()
    return out


def ece(conf, correct, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (conf > lo) & (conf <= hi)
        if sel.any():
            total += sel.mean() * abs(correct[sel].mean() - conf[sel].mean())
    return float(total)


def selective(conf, correct, coverage):
    """Accuracy on the most-confident `coverage` fraction and the tau that achieves it."""
    order = np.argsort(-conf, kind="stable")
    keep = max(1, int(round(coverage * len(conf))))
    return float(correct[order[:keep]].mean()), float(conf[order[keep - 1]])


def tau_for_accuracy(conf, correct, target, min_coverage=0.05):
    """Smallest tau whose accepted accuracy >= target (NaN if unattainable)."""
    order = np.argsort(-conf, kind="stable")
    c = np.cumsum(correct[order]) / np.arange(1, len(conf) + 1)
    ok = np.flatnonzero((c >= target) & (np.arange(1, len(conf) + 1) >= min_coverage * len(conf)))
    if not len(ok):
        return float("nan"), 0.0
    i = ok[-1]
    return float(conf[order[i]]), float((i + 1) / len(conf))


def fit_temperature(logit_sets, labels):
    """Grid-search one temperature minimising NLL of m-averaged probabilities."""
    best_t, best_nll = 1.0, np.inf
    for t in np.arange(0.3, 3.01, 0.05):
        nll = 0.0
        for lg, y in zip(logit_sets, labels):
            p = (lg / t).softmax(-1).mean(0).clamp_min(1e-12)
            nll += F.nll_loss(p.log(), y, reduction="sum").item()
        if nll < best_nll:
            best_t, best_nll = float(t), nll
    return round(best_t, 2)


def is_stochastic(kind, mc):
    return kind.startswith("cvae") or mc


def run_grid(model, kind, lat, y, temps, channel_seed, mc_dropout=False):
    """Yield (k, snr, m, correct(N), conf_raw(N), conf_cal(N)).
    ``temps`` maps SNR -> temperature (applied to each sample's logits before averaging)."""
    ms = M_VALUES if is_stochastic(kind, mc_dropout) else (1,)
    for k in K_VALUES:
        for snr in SNR_VALUES:
            g = torch.Generator().manual_seed(channel_seed * 1000 + k * 10 + snr + 5)
            r = transmit_mixed(lat, k, snr, g)
            lg = sample_logits(model, kind, r, max(ms), g, mc_dropout)
            p_raw, p_cal = lg.softmax(-1), (lg / temps.get(snr, 1.0)).softmax(-1)
            for m in ms:
                c_raw, pred = p_raw[:m].mean(0).max(-1)
                c_cal, _ = p_cal[:m].mean(0).max(-1)  # temperature never changes argmax of one
                # sample; for m>1 the calibrated average decides the prediction
                pred = p_cal[:m].mean(0).argmax(-1)
                yield k, snr, m, (pred == y).numpy().astype(float), c_raw.numpy(), c_cal.numpy()


CONFIGS = [(kind, False) for kind in KINDS] + [("plain", True)]


def cfg_name(kind, mc):
    return kind + ("_mcdropout" if mc else "")


def cmd_evaluate(args):
    torch.set_num_threads(args.threads)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = "_".join(args.variants)

    # ---- per-SNR temperatures on validation (seed-0 receivers) -----------
    temps = {}
    for variant in args.variants:
        data = load_latents(variant)
        sub = data["val"][:2500], data["val_y"][:2500]
        for kind, mc in CONFIGS:
            model = load_receiver(kind, variant, 0)
            ms = M_VALUES if is_stochastic(kind, mc) else (1,)
            per_snr = {}
            for snr in SNR_VALUES:
                g = torch.Generator().manual_seed(5 + snr)
                sets, labels = [], []
                for k in K_VALUES:
                    lg = sample_logits(model, kind, transmit_mixed(sub[0], k, snr, g), 8, g, mc)
                    for m in ms:
                        sets.append(lg[:m])
                        labels.append(sub[1])
                per_snr[snr] = fit_temperature(sets, labels)
            temps[f"{variant}/{cfg_name(kind, mc)}"] = per_snr
            print(f"T[{variant},{cfg_name(kind, mc)}] = {per_snr}", flush=True)

    # ---- full grid on validation and test --------------------------------
    rows, tau_rows, rel_rows = [], [], []
    for split in ("val", "test"):
        for variant in args.variants:
            data = load_latents(variant)
            lat, y = data[split], data[f"{split}_y"]
            for kind, mc in CONFIGS:
                nm = cfg_name(kind, mc)
                T = temps[f"{variant}/{nm}"]
                for tseed in (TRAIN_SEEDS if not mc else (0,)):
                    model = load_receiver(kind, variant, tseed)
                    for cseed in CHANNEL_SEEDS:
                        for k, snr, m, correct, c_raw, c_cal in run_grid(
                                model, kind, lat, y, T, cseed, mc):
                            rows.append([split, variant, nm, tseed, cseed, k, snr, m, correct.mean()])
                            if tseed != 0 or cseed != CHANNEL_SEEDS[0]:
                                continue
                            for label, conf in (("raw", c_raw), ("temperature", c_cal)):
                                rel_rows.append([split, variant, nm, k, snr, m, label,
                                                 T[snr] if label == "temperature" else 1.0,
                                                 correct.mean(), conf.mean(), ece(conf, correct),
                                                 selective(conf, correct, 0.8)[0],
                                                 selective(conf, correct, 0.6)[0]])
                            acc80, tau80 = selective(c_cal, correct, 0.8)
                            acc60, tau60 = selective(c_cal, correct, 0.6)
                            t85, c85 = tau_for_accuracy(c_cal, correct, 0.85)
                            t90, c90 = tau_for_accuracy(c_cal, correct, 0.90)
                            t95, c95 = tau_for_accuracy(c_cal, correct, 0.95)
                            tau_rows.append([split, variant, nm, T[snr], k, snr, m, correct.mean(),
                                             tau80, acc80, tau60, acc60, t85, c85, t90, c90, t95, c95])
                print(f"{split} {variant} {nm} done", flush=True)

    write_csv(OUT / f"accuracy_grid_{tag}.csv",
              ["split", "encoder", "receiver", "train_seed", "channel_seed", "k", "snr_db",
               "m", "accuracy"], rows)
    write_csv(OUT / f"calibration_{tag}.csv",
              ["split", "encoder", "receiver", "k", "snr_db", "m", "confidence", "temperature",
               "accuracy", "mean_confidence", "ece_15bin", "accuracy_at_80pct_coverage",
               "accuracy_at_60pct_coverage"], rel_rows)
    write_csv(OUT / f"tau_table_{tag}.csv",
              ["split", "encoder", "receiver", "temperature", "k", "snr_db", "m", "accuracy",
               "tau_cov80", "acc_cov80", "tau_cov60", "acc_cov60",
               "tau_acc85", "coverage_acc85", "tau_acc90", "coverage_acc90",
               "tau_acc95", "coverage_acc95"], tau_rows)
    (OUT / f"temperatures_{tag}.json").write_text(json.dumps(temps, indent=2))


# --------------------------------------------------------------------------
# Step 4: export ONNX + parameter/cost table
# --------------------------------------------------------------------------
class _CVAEExport(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, received, eps):
        return self.model(received, eps)


def cmd_export(args):
    import onnx
    import onnxruntime as ort
    torch.set_num_threads(1)
    temps = {}
    for f in OUT.glob("temperatures_*.json"):
        temps.update(json.loads(f.read_text()))
    dest = CKPT / "receiver_export"
    dest.mkdir(parents=True, exist_ok=True)
    cost_rows, meta = [], {}
    for variant in VARIANTS:
        for kind in KINDS:
            model = load_receiver(kind, variant, 0)
            cvae = isinstance(model, CVAEReceiver)
            wrapped = (_CVAEExport(model) if cvae else model).eval()
            path = dest / f"receiver_{kind}_{variant}.onnx"
            example = (torch.randn(8, 64), torch.randn(8, model.code_dim)) if cvae else (torch.randn(8, 64),)
            names = ["received", "eps"] if cvae else ["received"]
            torch.onnx.export(wrapped, example, str(path), input_names=names,
                              output_names=["logits"], opset_version=18, dynamo=False,
                              dynamic_axes={n: {0: "batch"} for n in names + ["logits"]})
            onnx.checker.check_model(onnx.load(str(path)))
            sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            feed = {n: e.numpy() for n, e in zip(names, example)}
            with torch.no_grad():
                np.testing.assert_allclose(sess.run(["logits"], feed)[0],
                                           wrapped(*example).numpy(), rtol=1e-4, atol=1e-5)
            for m in (M_VALUES if cvae else (1,)):
                f = {"received": np.random.randn(m, 64).astype(np.float32)}
                if cvae:
                    f["eps"] = np.random.randn(m, model.code_dim).astype(np.float32)
                for _ in range(50):
                    sess.run(["logits"], f)
                ts = []
                for _ in range(500):
                    t0 = time.perf_counter()
                    sess.run(["logits"], f)
                    ts.append((time.perf_counter() - t0) * 1e3)
                cost_rows.append([variant, kind, inference_parameter_count(model),
                                  sum(p.numel() for p in model.parameters()), m,
                                  inference_macs(model) * m,
                                  float(np.median(ts)), float(np.percentile(ts, 95))])
            meta[path.name] = {
                "encoder": variant, "receiver": kind, "stochastic": cvae,
                "inputs": names, "code_dim": getattr(model, "code_dim", None),
                "inference_params": inference_parameter_count(model),
                "temperature_by_snr_db": temps[f"{variant}/{kind}"],
                "note": "logits are uncalibrated; divide by temperature_by_snr_db[snr] "
                        "before softmax (OnnxReceiver does this)",
            }
            print(f"exported {path.name}")
    (dest / "receiver_meta.json").write_text(json.dumps(meta, indent=2))
    write_csv(OUT / "receiver_cost.csv",
              ["encoder", "receiver", "inference_params", "total_params_incl_training_only",
               "m", "macs_per_image", "onnx_median_ms_x86_1thread", "onnx_p95_ms_x86_1thread"],
              cost_rows)


def inference_macs(model):
    skip = {id(p) for p in model.posterior.parameters()} if isinstance(model, CVAEReceiver) else set()
    return sum(mod.in_features * mod.out_features for mod in model.modules()
               if isinstance(mod, torch.nn.Linear) and id(mod.weight) not in skip)


def write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow([round(x, 6) if isinstance(x, float) else x for x in r])
    print(f"wrote {path.relative_to(ROOT)} ({len(rows)} rows)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("latents", "train", "evaluate", "export"))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    args = ap.parse_args()
    {"latents": cmd_latents, "train": cmd_train,
     "evaluate": cmd_evaluate, "export": cmd_export}[args.step](args)


if __name__ == "__main__":
    main()
