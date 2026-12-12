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

class CifarCNN(nn.Module):
    """Small CNN for 32x32 color images (CIFAR-10 / CIFAR-100), in the style of Tramer & Boneh's
    end-to-end CIFAR-10 CNN: three blocks of two 3x3 convolutions, Tanh, no BatchNorm.

    Shapes: 3x32x32 -> 32x16x16 -> 64x8x8 -> 128x4x4 -> 2048 -> 128 -> num_classes
    """

    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.Tanh(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.Tanh(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.Tanh(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.Tanh(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.Tanh(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.Tanh(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 128),
            nn.Tanh(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def get_model(name, num_classes=10):
    """Create a model by the name used in the config."""
    if name == "small_cnn":
        return SmallCNN(num_classes)
    if name == "cifar_cnn":
        return CifarCNN(num_classes)
    raise ValueError(f"Unknown model: {name}")
