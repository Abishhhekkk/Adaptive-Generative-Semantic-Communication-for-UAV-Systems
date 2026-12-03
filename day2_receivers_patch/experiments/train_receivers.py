"""Train the cVAE receiver and the parameter-matched plain control on a FROZEN encoder.

Run after train_cifar10.py has produced checkpoints/{small,full}_joint.pt:
    python experiments/train_receivers.py --variants small full
"""
import argparse
import csv
import random

import torch
import torch.nn.functional as F

from receiver_common import (
    ROOT, K_VALUES, SNR_VALUES, build_receivers, clean_target, count_parameters,
    extract_latents, load_checkpoint, make_side_info, transmit,
)


def train_one(variant, epochs, batch_size, seed, data_dir, beta_max, lam_rec):
    torch.manual_seed(seed); random.seed(seed)
    encoder, _ = load_checkpoint(variant)
    latents = extract_latents(variant, encoder, data_dir, seed)
    z_train, y_train = latents["train"]
    n = len(z_train)
    cvae, plain = build_receivers()
    print(f"[{variant}] cVAE params: total={count_parameters(cvae)} deployed={cvae.inference_parameters()}"
          f" | plain_si params={count_parameters(plain)}")
    opt_c = torch.optim.Adam(cvae.parameters(), lr=1e-3)
    opt_p = torch.optim.Adam(plain.parameters(), lr=1e-3)
    sched_c = torch.optim.lr_scheduler.CosineAnnealingLR(opt_c, epochs)
    sched_p = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p, epochs)

    log_path = ROOT / "results" / f"receiver_training_{variant}.csv"
    log_path.parent.mkdir(exist_ok=True)
    with log_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "beta", "cvae_loss", "cvae_ce_prior", "cvae_kl", "plain_loss"])
        for epoch in range(1, epochs + 1):
            beta = beta_max * min(1.0, epoch / max(1, epochs // 4))   # KL warm-up
            cvae.train(); plain.train()
            perm = torch.randperm(n)
            sums = [0.0] * 4
            for i in range(0, n, batch_size):
                idx = perm[i:i + batch_size]
                z, y = z_train[idx], y_train[idx]
                k, snr = random.choice(K_VALUES), random.choice(SNR_VALUES)
                received = transmit(z, k, snr)
                clean = clean_target(z, k)
                side = make_side_info(k, snr, len(idx))

                out = cvae(received, side, clean, y)
                ce_q = F.cross_entropy(out["logits_q"], y)
                ce_p = F.cross_entropy(out["logits_p"], y)
                rec = F.mse_loss(out["recon"], clean)
                kl = out["kl"].mean()
                loss_c = ce_q + ce_p + lam_rec * rec + beta * kl
                opt_c.zero_grad(); loss_c.backward(); opt_c.step()

                loss_p = F.cross_entropy(plain(received, side), y)
                opt_p.zero_grad(); loss_p.backward(); opt_p.step()

                b = len(idx)
                for j, v in enumerate((loss_c.item(), ce_p.item(), kl.item(), loss_p.item())):
                    sums[j] += v * b
            sched_c.step(); sched_p.step()
            row = [epoch, round(beta, 3)] + [round(s / n, 4) for s in sums]
            w.writerow(row); f.flush()
            if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
                print(f"[{variant}] epoch {epoch}/{epochs} beta={row[1]} cvae_loss={row[2]} "
                      f"ce_prior={row[3]} kl={row[4]} plain_loss={row[5]}")

    # Final-epoch weights are saved (no best-epoch picking), so validation stays untouched.
    torch.save({"state_dict": cvae.state_dict()}, ROOT / "checkpoints" / f"{variant}_cvae.pt")
    torch.save({"state_dict": plain.state_dict(), "hidden": plain.net[0].out_features},
               ROOT / "checkpoints" / f"{variant}_plain_si.pt")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variants", nargs="+", default=["small", "full"], choices=["small", "full"])
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--beta", type=float, default=0.5, help="final KL weight")
    p.add_argument("--lam-rec", type=float, default=1.0, help="weight on clean-latent reconstruction")
    a = p.parse_args()
    torch.set_num_threads(min(8, torch.get_num_threads()))
    for v in a.variants:
        train_one(v, a.epochs, a.batch_size, a.seed, a.data_dir, a.beta, a.lam_rec)


if __name__ == "__main__":
    main()
