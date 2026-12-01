"""Jointly train encoder + plain decoder through quantizer + AWGN.
Usage: python scripts/train_baseline.py --enc full --version v1
Random k and SNR per batch (nested prefix latents) so ONE checkpoint serves all k.
"""
import argparse, random, sys, os, csv, torch, torch.nn as nn, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from models import ENCODERS, PlainDecoder, tx_prepare, awgn, n_params
from data import load_cfg, get_loaders

@torch.no_grad()
def evaluate(enc, dec, loader, k, snr, cfg, dev):
    enc.eval(); dec.eval(); c = n = 0
    for x, y in loader:
        x, y = x.to(dev), y.to(dev)
        r = awgn(tx_prepare(enc(x), k, cfg["channel"]["total_power"], cfg["latent"]["bits_per_dim"]), snr)
        c += (dec(r, k, snr).argmax(1) == y).sum().item(); n += len(y)
    return c / n

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enc", choices=["small", "full"], required=True)
    ap.add_argument("--version", default="v1"); ap.add_argument("--epochs", type=int)
    ap.add_argument("--config", default="config.yaml")
    a = ap.parse_args(); cfg = load_cfg(a.config)
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"]); random.seed(cfg["seed"])
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    tr, va, _ = get_loaders(cfg)
    enc = ENCODERS[a.enc]().to(dev); dec = PlainDecoder().to(dev)
    print(f"encoder params {n_params(enc):,} | decoder params {n_params(dec):,} | device {dev}")
    E = a.epochs or cfg["train"]["epochs"]
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=cfg["train"]["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, E)
    lo, hi = cfg["train"]["snr_train_db"]; ks = cfg["latent"]["k_candidates"]
    P, B = cfg["channel"]["total_power"], cfg["latent"]["bits_per_dim"]
    for ep in range(E):
        enc.train(); dec.train()
        for x, y in tr:
            x, y = x.to(dev), y.to(dev)
            k, snr = random.choice(ks), random.uniform(lo, hi)
            loss = nn.functional.cross_entropy(dec(awgn(tx_prepare(enc(x), k, P, B), snr), k, snr), y)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        print(f"ep {ep+1}/{E} loss {loss.item():.3f} | val@k32,10dB {evaluate(enc, dec, va, 32, 10, cfg, dev):.3f}")
    torch.save(enc.state_dict(), f"checkpoints/encoder_{a.enc}_{a.version}.pt")
    torch.save(dec.state_dict(), f"checkpoints/decoder_plain_{a.enc}_{a.version}.pt")
    with open(f"results/baseline_val_{a.enc}_{a.version}.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["enc", "k", "snr_db", "val_acc", "bits"])
        for k in ks:
            for s in cfg["channel"]["snr_grid_db"]:
                w.writerow([a.enc, k, s, evaluate(enc, dec, va, k, s, cfg, dev), k * B])
    print("saved checkpoints + results CSV")

if __name__ == "__main__": main()
