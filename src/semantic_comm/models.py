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
