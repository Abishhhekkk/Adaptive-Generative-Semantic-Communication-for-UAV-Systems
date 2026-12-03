"""Train one CIFAR-10 encoder and its plain classification receiver."""
import argparse
import csv
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from semantic_comm.models import make_encoder, PlainReceiver


K_VALUES = (16, 32, 48, 64)
SNR_VALUES = (-5, 0, 5, 10, 15, 20)
LATENT_DIM = 64


def transmit(latent, k, snr_db):
    """Use k values, normalize total power, quantize to 8 bits, add AWGN, pad."""
    z = latent[:, :k]
    power = z.square().sum(dim=1, keepdim=True).clamp_min(1e-8)
    z = z / power.sqrt()  # unit total power per image

    quantized = torch.round((z.clamp(-1, 1) + 1) * 127.5) / 127.5 - 1
    z = z + (quantized - z).detach()  # straight-through gradient for training

    noise_std = (1.0 / (LATENT_DIM * (10.0 ** (snr_db / 10.0)))) ** 0.5
    z = z + torch.randn_like(z) * noise_std
    return F.pad(z, (0, LATENT_DIM - k))


class _ArrayDataset(torch.utils.data.Dataset):
    """Same behaviour as torchvision's CIFAR10 (PIL image -> transform)."""
    def __init__(self, images, labels, transform):
        self.images, self.labels, self.transform = images, labels, transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        from PIL import Image
        return self.transform(Image.fromarray(self.images[index])), int(self.labels[index])


def _make_datasets_from_bin(data_dir, seed, train_transform, eval_transform):
    """Fallback for the official binary batches; identical split to the torchvision path."""
    from semantic_comm.data import load_cifar10_arrays, split_indices
    x_train, y_train, _, _ = load_cifar10_arrays(data_dir)
    train_indices, val_indices = split_indices(seed)
    return (
        Subset(_ArrayDataset(x_train, y_train, train_transform), train_indices),
        Subset(_ArrayDataset(x_train, y_train, eval_transform), val_indices),
    )


def make_datasets(data_dir, seed):
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    eval_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    # Use a fixed 5,000-image validation split from CIFAR-10's training set.
    if (Path(data_dir) / "cifar-10-batches-bin").exists():
        return _make_datasets_from_bin(data_dir, seed, train_transform, eval_transform)
    base = datasets.CIFAR10(data_dir, train=True, download=True)
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(base), generator=generator).tolist()
    val_indices, train_indices = order[:5000], order[5000:]

    train_set = Subset(
        datasets.CIFAR10(data_dir, train=True, download=False, transform=train_transform),
        train_indices,
    )
    val_set = Subset(
        datasets.CIFAR10(data_dir, train=True, download=False, transform=eval_transform),
        val_indices,
    )
    return train_set, val_set


@torch.no_grad()
def evaluate(encoder, receiver, loader, device, k=64, snr_db=10):
    encoder.eval()
    receiver.eval()
    correct = total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        latent = encoder(images)
        received = transmit(latent, k, snr_db)
        predictions = receiver(received).argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.numel()
    return correct / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("small", "full"), required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(8, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training {args.variant} encoder on {device}")

    train_set, val_set = make_datasets(args.data_dir, args.seed)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=2)

    encoder = make_encoder(args.variant, LATENT_DIM).to(device)
    receiver = PlainReceiver(LATENT_DIM, 10).to(device)
    optimizer = torch.optim.Adam(
        list(encoder.parameters()) + list(receiver.parameters()), lr=1e-3
    )

    Path("checkpoints").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    checkpoint_path = Path(f"checkpoints/{args.variant}_joint.pt")
    metrics_path = Path(f"results/training_{args.variant}.csv")
    best_val = -1.0

    with metrics_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "train_loss", "train_accuracy", "val_accuracy_k64_snr10"])

        for epoch in range(1, args.epochs + 1):
            encoder.train()
            receiver.train()
            loss_sum = correct = total = 0

            for images, labels in train_loader:
                images, labels = images.to(device), labels.to(device)
                k = random.choice(K_VALUES)
                snr_db = random.choice(SNR_VALUES)

                optimizer.zero_grad()
                latent = encoder(images)
                logits = receiver(transmit(latent, k, snr_db))
                loss = F.cross_entropy(logits, labels)
                loss.backward()
                optimizer.step()

                loss_sum += loss.item() * labels.size(0)
                correct += (logits.argmax(dim=1) == labels).sum().item()
                total += labels.numel()

            val_accuracy = evaluate(encoder, receiver, val_loader, device)
            train_loss = loss_sum / total
            train_accuracy = correct / total
            writer.writerow([epoch, train_loss, train_accuracy, val_accuracy])
            file.flush()

            print(
                f"epoch {epoch}/{args.epochs} "
                f"loss={train_loss:.4f} train_acc={train_accuracy:.4f} "
                f"val_acc(k=64,snr=10dB)={val_accuracy:.4f}"
            )

            if val_accuracy > best_val:
                best_val = val_accuracy
                torch.save({
                    "variant": args.variant,
                    "latent_dim": LATENT_DIM,
                    "encoder_state_dict": encoder.state_dict(),
                    "receiver_state_dict": receiver.state_dict(),
                    "epoch": epoch,
                    "validation_accuracy_k64_snr10": val_accuracy,
                }, checkpoint_path)

    print(f"Best checkpoint saved to {checkpoint_path}")
    print(f"Training measurements saved to {metrics_path}")


if __name__ == "__main__":
    main()
