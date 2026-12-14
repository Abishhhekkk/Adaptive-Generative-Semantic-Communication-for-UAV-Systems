"""Receiver models for the cVAE vs. plain-decoder ablation.

All receivers take the same input: the received, zero-padded 64-value vector
produced by ``train_cifar10.transmit`` / ``run_pi.prepare_transmission``.

* ``PlainReceiver`` (in models.py): the original 64-128-10 MLP (non-generative).
* ``WidePlainReceiver``: non-generative MLP whose parameter count is matched to
  the cVAE's inference-time parameters, so the ablation is not a size effect.
* ``CVAEReceiver``: conditional VAE. A prior network p(u | y) proposes a latent
  code u from the received vector y, a decoder reconstructs the clean 64-value
  semantic latent z_hat = g(y, u) (including dimensions that were not sent),
  and a classifier maps [y, z_hat] to class logits. During training a
  posterior network q(u | y, z) sees the clean latent. At inference the
  receiver draws m codes u ~ p(u | y), averages the m softmax outputs, and
  takes the maximum averaged probability as confidence.
"""
import torch
from torch import nn
import torch.nn.functional as F

from .models import PlainReceiver


def _mlp(inp, hidden, out, dropout=0.0):
    layers = [nn.Linear(inp, hidden), nn.ReLU(inplace=True)]
    if dropout:
        layers.append(nn.Dropout(dropout))
    layers.append(nn.Linear(hidden, out))
    return nn.Sequential(*layers)


class WidePlainReceiver(nn.Module):
    """Two-hidden-layer non-generative receiver, parameter-matched to the cVAE."""
    def __init__(self, latent_dim=64, num_classes=10, hidden=186, dropout=0.2):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, hidden), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, received):
        return self.classifier(received)


class CVAEReceiver(nn.Module):
    def __init__(self, latent_dim=64, num_classes=10, code_dim=16, hidden=128,
                 classifier_sees_received=True):
        super().__init__()
        self.latent_dim, self.code_dim = latent_dim, code_dim
        self.classifier_sees_received = classifier_sees_received
        self.prior = _mlp(latent_dim, hidden, 2 * code_dim)
        self.posterior = _mlp(2 * latent_dim, hidden, 2 * code_dim)  # training only
        self.decoder = _mlp(latent_dim + code_dim, hidden, latent_dim)
        cls_in = 2 * latent_dim if classifier_sees_received else latent_dim
        self.classifier = _mlp(cls_in, hidden, num_classes)

    # --- pieces -----------------------------------------------------------
    @staticmethod
    def _split(stats):
        mu, logvar = stats.chunk(2, dim=-1)
        return mu, logvar.clamp(-8.0, 6.0)

    def decode(self, received, code):
        z_hat = torch.tanh(self.decoder(torch.cat([received, code], dim=-1)))
        feats = torch.cat([received, z_hat], dim=-1) if self.classifier_sees_received else z_hat
        return z_hat, self.classifier(feats)

    # --- training ---------------------------------------------------------
    def training_outputs(self, received, clean_latent):
        mu_p, lv_p = self._split(self.prior(received))
        mu_q, lv_q = self._split(self.posterior(torch.cat([received, clean_latent], -1)))
        u_q = mu_q + torch.randn_like(mu_q) * (0.5 * lv_q).exp()
        u_p = mu_p + torch.randn_like(mu_p) * (0.5 * lv_p).exp()
        z_q, logits_q = self.decode(received, u_q)
        z_p, logits_p = self.decode(received, u_p)
        kl_dims = 0.5 * (lv_p - lv_q + (lv_q.exp() + (mu_q - mu_p) ** 2) / lv_p.exp() - 1)
        return {"logits_q": logits_q, "logits_p": logits_p, "z_q": z_q, "z_p": z_p,
                "kl": kl_dims.sum(-1).mean(), "kl_per_dim": kl_dims.mean(0)}

    # --- inference --------------------------------------------------------
    def forward(self, received, eps=None):
        """One stochastic pass per row. ``eps`` ~ N(0, I) of shape (N, code_dim);
        passing eps explicitly keeps inference reproducible and ONNX-exportable."""
        mu_p, lv_p = self._split(self.prior(received))
        if eps is None:
            eps = torch.randn_like(mu_p)
        _, logits = self.decode(received, mu_p + eps * (0.5 * lv_p).exp())
        return logits

    @torch.no_grad()
    def sample_logits(self, received, m, generator=None):
        """Return logits of shape (m, N, classes)."""
        n = received.shape[0]
        eps = torch.randn(m, n, self.code_dim, generator=generator)
        rep = received.unsqueeze(0).expand(m, n, received.shape[1])
        return self.forward(rep.reshape(m * n, -1), eps.reshape(m * n, -1)).reshape(m, n, -1)


def inference_parameter_count(model):
    """Parameters used at inference time (excludes the cVAE's training-only posterior)."""
    skip = set()
    if isinstance(model, CVAEReceiver):
        skip = {id(p) for p in model.posterior.parameters()}
    return sum(p.numel() for p in model.parameters() if id(p) not in skip)


def make_receiver(kind, latent_dim=64, num_classes=10):
    if kind == "plain":
        return PlainReceiver(latent_dim, num_classes)
    if kind == "plain_wide":
        return WidePlainReceiver(latent_dim, num_classes)
    if kind == "cvae":
        return CVAEReceiver(latent_dim, num_classes)
    if kind == "cvae_fb":  # anti-collapse variant: free bits, classifier sees only z_hat
        return CVAEReceiver(latent_dim, num_classes, classifier_sees_received=False)
    raise ValueError("kind must be 'plain', 'plain_wide' or 'cvae'")


def cvae_loss(outputs, labels, clean_latent, beta=1.0, recon_weight=1.0, free_bits=0.0):
    """CE on posterior and prior samples + reconstruction of the clean latent + KL.
    ``free_bits`` (nats per code dimension) stops the KL from pushing the code to
    zero information (posterior collapse)."""
    ce = F.cross_entropy(outputs["logits_q"], labels) + F.cross_entropy(outputs["logits_p"], labels)
    recon = F.mse_loss(outputs["z_q"], clean_latent, reduction="none").sum(-1).mean()
    kl = outputs["kl_per_dim"].clamp_min(free_bits).sum() if free_bits else outputs["kl"]
    return ce + recon_weight * recon + beta * kl
