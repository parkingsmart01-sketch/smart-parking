"""
model.py
--------
Définition du CNN qui classe une vignette de place (64x64) en
"libre" (0) ou "occupee" (1), et fonction de préparation d'une vignette.

Ce fichier est importé par train_cnn.py, evaluate_cnn.py et, plus tard,
par le système complet (vidéo + Flask) : la même préparation est ainsi
utilisée à l'entraînement et en fonctionnement réel.
"""

import cv2
import numpy as np
import torch
import torch.nn as nn

CLASSES = ["libre", "occupee"]
PATCH_SIZE = 64


def conv_block(c_in: int, c_out: int) -> nn.Sequential:
    """Convolution 3x3 -> normalisation -> ReLU -> réduction de moitié (max pooling)."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class ParkingCNN(nn.Module):
    """
    CNN léger :
        entrée 3x64x64
        -> bloc 16 filtres  -> 16x32x32
        -> bloc 32 filtres  -> 32x16x16
        -> bloc 64 filtres  -> 64x8x8
        -> couche dense 64 -> 2 sorties (libre, occupee)
    """

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 16),
            conv_block(16, 32),
            conv_block(32, 64),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, len(CLASSES)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - 0.5) / 0.5          # normalisation : [0, 1] -> [-1, 1]
        return self.classifier(self.features(x))


def to_tensor(patch_bgr: np.ndarray) -> torch.Tensor:
    """Vignette OpenCV (H x W x 3, BGR, 0-255) -> tenseur 3 x 64 x 64 (RGB, 0-1)."""
    if patch_bgr.shape[:2] != (PATCH_SIZE, PATCH_SIZE):
        patch_bgr = cv2.resize(patch_bgr, (PATCH_SIZE, PATCH_SIZE), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
