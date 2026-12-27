"""CNN baseline models used for comparison with ViT."""
from __future__ import annotations

from torch import nn
from torchvision.models import resnet18


def build_resnet18_original(num_classes: int = 10) -> nn.Module:
    """Build the original ImageNet-style ResNet-18.

    This keeps the 7x7 stride-2 first convolution and max-pooling layer from the
    torchvision implementation. It is useful as a comparison point on CIFAR-10,
    where this aggressive early downsampling is usually suboptimal.
    """
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def build_resnet18(num_classes: int = 10) -> nn.Module:
    """Build a ResNet-18 adapted for 32x32 CIFAR images.

    We use torchvision's ResNet implementation, but modify the first convolution
    and remove the max-pooling layer so that small CIFAR images are not downsampled
    too aggressively.
    """
    model = resnet18(weights=None)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model
