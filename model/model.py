"""
DeepfakeDetector — MobileNetV3-Small backbone.
Optimized for CPU training on laptops.
"""

import torch
import torch.nn as nn
from torchvision import models


class DeepfakeDetector(nn.Module):
    """
    MobileNetV3-Small backbonstreae with a custom binary classification head.
    ~2.5M params — fast on CPU, good accuracy with transfer learning.
    Output: P(fake) in [0, 1]
    """

    def __init__(self, pretrained: bool = True, dropout: float = 0.3):
        super().__init__()

        weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.mobilenet_v3_small(weights=weights)

        # Keep feature extractor, replace classifier
        self.features = backbone.features
        self.avgpool  = backbone.avgpool

        in_features = 576  # MobileNetV3-Small last channel count

        self.classifier = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.Hardswish(),
            nn.Dropout(p=dropout),
            nn.Linear(256, 64),
            nn.Hardswish(),
            nn.Linear(64, 1),
        )

        # Freeze all backbone layers initially — only train the head
        for param in self.features.parameters():
            param.requires_grad = False

    def unfreeze_last_n(self, n: int = 3):
        """Unfreeze last n feature blocks for fine-tuning."""
        blocks = list(self.features.children())
        for block in blocks[-n:]:
            for param in block.parameters():
                param.requires_grad = True

    def unfreeze_all(self):
        for param in self.parameters():
            param.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return torch.sigmoid(x).squeeze(1)


class FocalLoss(nn.Module):
    """Focal Loss to handle class imbalance."""
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = nn.functional.binary_cross_entropy(preds, targets.float(), reduction="none")
        pt  = torch.where(targets == 1, preds, 1 - preds)
        w   = self.alpha * (1 - pt) ** self.gamma
        return (w * bce).mean()