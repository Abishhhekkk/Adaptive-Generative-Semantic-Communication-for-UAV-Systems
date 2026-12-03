"""Shared helpers for the Day 2 receiver experiments (training and evaluation)."""
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from semantic_comm.models import (  # noqa: E402
    ConditionalVAEReceiver, PlainReceiver, SideInfoPlainReceiver,
    count_parameters, make_encoder, matched_plain_hidden, make_side_info,
)
from train_cifar10 import transmit, LATENT_DIM, K_VALUES, SNR_VALUES  # noqa: E402

__all__ = [
    "ROOT", "ConditionalVAEReceiver", "PlainReceiver", "SideInfoPlainReceiver",
    "count_parameters", "make_encoder", "matched_plain_hidden", "make_side_info",
    "transmit", "LATENT_DIM", "K_VALUES", "SNR_VALUES",
    "clean_target", "load_checkpoint", "extract_latents", "build_receivers",
]


def clean_target(latent, k):
    """Noise-free version of what transmit() sends: first k values, unit power, zero-padded."""
    z = latent[:, :k]
    z = z / z.square().sum(dim=1, keepdim=True).clamp_min(1e-8).sqrt()
    return torch.nn.functional.pad(z, (0, LATENT_DIM - k))


def load_checkpoint(variant):
    path = ROOT / "checkpoints" / f"{variant}_joint.pt"
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    encoder = make_encoder(variant, LATENT_DIM)
    encoder.load_state_dict(ckpt["encoder_state_dict"])
    plain = PlainReceiver(LATENT_DIM, 10)
    plain.load_state_dict(ckpt["receiver_state_dict"])
    return encoder.eval(), plain.eval()


def _split_sets(data_dir, seed):
    """Same 45,000 / 5,000 split as train_cifar10.make_datasets, but with NO augmentation."""
    mean, std = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
    full = datasets.CIFAR10(data_dir, train=True, download=True, transform=tf)
    g = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(full), generator=g).tolist()
    return Subset(full, order[5000:]), Subset(full, order[:5000])


@torch.no_grad()
def extract_latents(variant, encoder, data_dir="data", seed=42):
    """Encode train/validation images once and cache the clean latents (64 values each)."""
    cache = ROOT / "checkpoints" / f"latents_{variant}.pt"
    if cache.exists():
        return torch.load(cache, weights_only=True)
    out = {}
    for name, subset in zip(("train", "val"), _split_sets(data_dir, seed)):
        zs, ys = [], []
        for x, y in DataLoader(subset, batch_size=500, shuffle=False, num_workers=0):
            zs.append(encoder(x)); ys.append(y)
        out[name] = (torch.cat(zs), torch.cat(ys))
    torch.save(out, cache)
    return out


def build_receivers():
    """Fresh cVAE and a plain control whose deployed parameter count is matched to it."""
    cvae = ConditionalVAEReceiver(LATENT_DIM)
    hidden = matched_plain_hidden(cvae.inference_parameters(), LATENT_DIM)
    return cvae, SideInfoPlainReceiver(LATENT_DIM, hidden)
