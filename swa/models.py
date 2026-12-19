"""Model zoo. Every model outputs ONE logit: sigmoid(logit) = P(eye is open).

Transfer learning: start from ImageNet weights and replace the last layer with a
1-unit layer for our binary task. ResNet50 is kept as the baseline; the MobileNetV3
variants are the "built for CPUs/phones" candidates we compare it against.
"""
from __future__ import annotations

import torch.nn as nn
from torchvision import models

ARCHS = ("resnet50", "mobilenet_v3_small", "mobilenet_v3_large")


def build_model(arch: str, pretrained: bool = True) -> nn.Module:
    if arch == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, 1)
    elif arch == "mobilenet_v3_small":
        m = models.mobilenet_v3_small(
            weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 1)
    elif arch == "mobilenet_v3_large":
        m = models.mobilenet_v3_large(
            weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 1)
    else:
        raise ValueError(f"unknown arch {arch!r}; choose from {ARCHS}")
    return m


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
