"""Transfer-learning CNN backbones for Stone vs Non-Stone classification."""

from __future__ import annotations

import torch.nn as nn
from torchvision import models


def build_classifier(backbone: str = "resnet18", num_classes: int = 2,
                     pretrained: bool = True) -> nn.Module:
    """Return a torchvision backbone with a fresh classification head.

    Supported: resnet18, resnet34, efficientnet_b0, mobilenet_v3.
    """
    backbone = backbone.lower()

    if backbone in {"resnet18", "resnet34"}:
        ctor = getattr(models, backbone)
        weights = "IMAGENET1K_V1" if pretrained else None
        net = ctor(weights=weights)
        in_features = net.fc.in_features
        net.fc = nn.Linear(in_features, num_classes)
        return net

    if backbone == "efficientnet_b0":
        weights = "IMAGENET1K_V1" if pretrained else None
        net = models.efficientnet_b0(weights=weights)
        in_features = net.classifier[1].in_features
        net.classifier[1] = nn.Linear(in_features, num_classes)
        return net

    if backbone == "mobilenet_v3":
        weights = "IMAGENET1K_V1" if pretrained else None
        net = models.mobilenet_v3_large(weights=weights)
        in_features = net.classifier[3].in_features
        net.classifier[3] = nn.Linear(in_features, num_classes)
        return net

    raise ValueError(f"Unknown backbone: {backbone}")
