"""Small and full CIFAR-10 encoders with a shared 64-value output."""
import torch
from torch import nn


class SmallEncoder(nn.Module):
    """Lower-compute CNN encoder."""
    def __init__(self, latent_dim=64):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                 # 32x32 -> 16x16
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.projection = nn.Linear(64, latent_dim)

    def forward(self, images):
        return torch.tanh(self.projection(self.features(images)))


class FullEncoder(nn.Module):
    """Higher-compute CNN encoder."""
    def __init__(self, latent_dim=64):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                 # 32x32 -> 16x16
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.projection = nn.Linear(128, latent_dim)

    def forward(self, images):
        return torch.tanh(self.projection(self.features(images)))


class PlainReceiver(nn.Module):
    """Non-generative receiver that predicts one of the 10 CIFAR-10 classes."""
    def __init__(self, latent_dim=64, num_classes=10):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, latent):
        return self.classifier(latent)


def make_encoder(variant, latent_dim=64):
    if variant == "small":
        return SmallEncoder(latent_dim)
    if variant == "full":
        return FullEncoder(latent_dim)
    raise ValueError("variant must be 'small' or 'full'")


# --------------------------------------------------------------------------
# Day 2 receivers: side-information plain receiver and conditional VAE.
# Both take the received 64-value vector (zero-padded beyond k) plus two side
# values: k / 64 and snr_db / 20. A real system knows k (the controller chose
# it) and can estimate SNR from a pilot, so this is not cheating.
# --------------------------------------------------------------------------
import math
import torch.nn.functional as F

SIDE_DIM = 2


def make_side_info(k, snr_db, batch_size, device=None):
    """Side-information tensor (batch, 2) = [k/64, snr_db/20]."""
    side = torch.tensor([[k / 64.0, snr_db / 20.0]], dtype=torch.float32, device=device)
    return side.expand(batch_size, SIDE_DIM)


class SideInfoPlainReceiver(nn.Module):
    """Deterministic MLP control for the cVAE: same inputs, same data, no sampling."""
    def __init__(self, latent_dim=64, hidden=128, num_classes=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + SIDE_DIM, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(hidden, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, received, side):
        return self.net(torch.cat([received, side], dim=1))

    @torch.no_grad()
    def sample_logits(self, received, side, m):
        """Deterministic, so all m 'samples' are identical (m cannot help)."""
        return self.forward(received, side).unsqueeze(0).expand(m, -1, -1)


class ConditionalVAEReceiver(nn.Module):
    """Conditional VAE receiver.

    condition c    = (received vector, k, SNR)
    latent    z    ~ p(z | c)                       (learned prior, 16-D Gaussian)
    outputs        = class logits and a reconstruction of the clean latent
    training       : q(z | c, clean latent, label) is the posterior
    inference      : draw m samples z_i ~ p(z | c); each gives a class
                     distribution; the receiver averages them (m = 1, 2, 4, 8).
    """
    def __init__(self, latent_dim=64, z_dim=16, hidden=128, num_classes=10):
        super().__init__()
        self.z_dim, self.num_classes = z_dim, num_classes
        self.condition = nn.Sequential(nn.Linear(latent_dim + SIDE_DIM, hidden), nn.ReLU(inplace=True))
        self.prior = nn.Linear(hidden, 2 * z_dim)
        self.posterior = nn.Sequential(
            nn.Linear(hidden + latent_dim + num_classes, 64), nn.ReLU(inplace=True),
            nn.Linear(64, 2 * z_dim),
        )
        self.decoder = nn.Sequential(nn.Linear(hidden + z_dim, hidden), nn.ReLU(inplace=True))
        self.classifier = nn.Linear(hidden, num_classes)
        self.reconstruct = nn.Linear(hidden, latent_dim)   # training-only head

    @staticmethod
    def _gauss(params):
        mu, logvar = params.chunk(2, dim=1)
        return mu, logvar.clamp(-6.0, 2.0)

    def _decode(self, h, z):
        d = self.decoder(torch.cat([h, z], dim=1))
        return self.classifier(d), self.reconstruct(d)

    def forward(self, received, side, clean, labels):
        """Training pass. Returns a dict of everything the loss needs."""
        h = self.condition(torch.cat([received, side], dim=1))
        mu_p, lv_p = self._gauss(self.prior(h))
        onehot = F.one_hot(labels, self.num_classes).float()
        mu_q, lv_q = self._gauss(self.posterior(torch.cat([h, clean, onehot], dim=1)))
        z_q = mu_q + torch.randn_like(mu_q) * torch.exp(0.5 * lv_q)
        z_p = mu_p + torch.randn_like(mu_p) * torch.exp(0.5 * lv_p)
        logits_q, recon = self._decode(h, z_q)
        logits_p, _ = self._decode(h, z_p)   # test-time path, trained directly
        kl = 0.5 * torch.sum(
            lv_p - lv_q + (torch.exp(lv_q) + (mu_q - mu_p) ** 2) / torch.exp(lv_p) - 1.0, dim=1
        )
        return {"logits_q": logits_q, "logits_p": logits_p, "recon": recon, "kl": kl}

    @torch.no_grad()
    def sample_logits(self, received, side, m):
        """m class-logit samples with z ~ prior(c). Shape (m, batch, classes)."""
        h = self.condition(torch.cat([received, side], dim=1))
        mu, lv = self._gauss(self.prior(h))
        out = []
        for _ in range(m):
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
            out.append(self._decode(h, z)[0])
        return torch.stack(out, dim=0)

    def inference_parameters(self):
        """Parameters actually deployed at the receiver (posterior and recon head are training-only)."""
        used = [self.condition, self.prior, self.decoder, self.classifier]
        return sum(p.numel() for mod in used for p in mod.parameters())


def count_parameters(module):
    return sum(p.numel() for p in module.parameters())


def matched_plain_hidden(target_params, latent_dim=64, num_classes=10):
    """Hidden width of SideInfoPlainReceiver whose parameter count is closest to target."""
    best, best_gap = None, None
    for hidden in range(8, 512):
        gap = abs(count_parameters(SideInfoPlainReceiver(latent_dim, hidden, num_classes)) - target_params)
        if best_gap is None or gap < best_gap:
            best, best_gap = hidden, gap
    return best
