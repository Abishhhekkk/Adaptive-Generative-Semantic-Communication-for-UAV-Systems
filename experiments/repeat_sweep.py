"""Repeat the encoder validation sweep with three AWGN random seeds."""
import csv
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from semantic_comm.models import make_encoder, PlainReceiver
from train_cifar10 import make_datasets, transmit

K_VALUES = (16, 32, 48, 64)
SNR_VALUES = (-5, 0, 5, 10, 15, 20)
SEEDS = (123, 456, 789)


@torch.no_grad()
def measure(encoder, receiver, loader, k, snr_db, seed):
    encoder.eval()
    receiver.eval()
    torch.manual_seed(seed)
    correct = total = 0

    for images, labels in loader:
        received = transmit(encoder(images), k, snr_db)
        correct += (receiver(received).argmax(dim=1) == labels).sum().item()
        total += labels.numel()

    return correct / total


def main():
    torch.set_num_threads(min(8, torch.get_num_threads()))
    _, validation_data = make_datasets("data", seed=42)
    loader = DataLoader(validation_data, batch_size=128, shuffle=False, num_workers=2)

    models = {}
    for variant in ("small", "full"):
        checkpoint = torch.load(f"checkpoints/{variant}_joint.pt", map_location="cpu")
        encoder = make_encoder(variant, latent_dim=64)
        receiver = PlainReceiver(latent_dim=64, num_classes=10)
        encoder.load_state_dict(checkpoint["encoder_state_dict"])
        receiver.load_state_dict(checkpoint["receiver_state_dict"])
        models[variant] = (encoder, receiver)

    output = Path("results/encoder_sweep_repeated.csv")
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "encoder", "k", "snr_db", "mean_validation_accuracy",
            "std_validation_accuracy", "bits_per_image",
        ])

        for k in K_VALUES:
            for snr_db in SNR_VALUES:
                for variant, (encoder, receiver) in models.items():
                    scores = [
                        measure(encoder, receiver, loader, k, snr_db, seed)
                        for seed in SEEDS
                    ]
                    avg = sum(scores) / len(scores)
                    variance = sum((score - avg) ** 2 for score in scores) / len(scores)
                    std = variance ** 0.5
                    writer.writerow([variant, k, snr_db, avg, std, k * 8])
                    print(
                        f"{variant:5s} k={k:2d} SNR={snr_db:3d} dB "
                        f"accuracy={avg:.4f} +/- {std:.4f}"
                    )

    print(f"Saved repeated sweep to {output}")


if __name__ == "__main__":
    main()
