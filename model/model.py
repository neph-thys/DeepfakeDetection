"""
MobileNetV3-Small binary classifier.

LABEL CONVENTION (used everywhere in this project)
--------------------------------------------------
torchvision's ImageFolder sorts class folders alphabetically, so fake=0, real=1.
The network is trained so that   output = P(real).
Therefore                        P(fake) = 1 - output.
"""

import torch
import torch.nn as nn
from torchvision import models


class DeepfakeDetector(nn.Module):
    def __init__(self, pretrained: bool = True, dropout: float = 0.3):
        super().__init__()
        weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.mobilenet_v3_small(weights=weights)

        self.features = backbone.features
        self.avgpool = backbone.avgpool
        self.classifier = nn.Sequential(
            nn.Linear(576, 256),
            nn.Hardswish(),
            nn.Dropout(p=dropout),
            nn.Linear(256, 64),
            nn.Hardswish(),
            nn.Linear(64, 1),
        )

        # Start with the backbone frozen; only the head trains.
        for p in self.features.parameters():
            p.requires_grad = False

    # ── freezing helpers ───────────────────────────────────────────────────────
    def unfreeze_last_n(self, n: int = 3):
        for block in list(self.features.children())[-n:]:
            for p in block.parameters():
                p.requires_grad = True

    def unfreeze_all(self):
        for p in self.parameters():
            p.requires_grad = True

    def train(self, mode: bool = True):
        """Keep BatchNorm layers of frozen blocks in eval mode.

        Otherwise their running statistics keep drifting while the weights are
        frozen, which quietly changes what the frozen backbone computes.
        """
        super().train(mode)
        if mode:
            for m in self.features.modules():
                if isinstance(m, nn.BatchNorm2d) and not any(p.requires_grad for p in m.parameters()):
                    m.eval()
        return self

    # ── forward ────────────────────────────────────────────────────────────────
    def logits(self, x: torch.Tensor) -> torch.Tensor:
        """Raw score. Positive = 'real', negative = 'fake'."""
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x).squeeze(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """P(real)."""
        return torch.sigmoid(self.logits(x))
