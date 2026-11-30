"""Models are in this file"""

import torch.nn as nn


class SmallCNN(nn.Module):
    """Small CNN for 28x28 grayscale images (MNIST), in the style of Tramer & Boneh,
    the standard DP-SGD baseline used by Boenisch et al."""

    def __init__(self, num_classes=10): # 10 for mnist change for others
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=8, stride=2, padding=3),
            nn.Tanh(),
            nn.MaxPool2d(kernel_size=2, stride=1),
            nn.Conv2d(16, 32, kernel_size=4, stride=2),
            nn.Tanh(),
            nn.MaxPool2d(kernel_size=2, stride=1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 4 * 4, 32),
            nn.Tanh(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def get_model(name, num_classes=10):
    """Create a model by the name used in the config."""
    if name == "small_cnn":
        return SmallCNN(num_classes)
    raise ValueError(f"Unknown model: {name}")
