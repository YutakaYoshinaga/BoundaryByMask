from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .encoders import DEVICE


class PixelSDFHead(nn.Module):
    """Shared pixel-wise MLP, represented as 1x1 convolutions.

    Depth follows the experiment convention: MLP7 contains an input layer,
    two hidden 1x1 layers with GELU, and an output layer. The final tanh keeps
    the prediction in [-1, 1].
    """

    def __init__(self, input_channels: int, hidden_channels: int = 128, depth: int = 7):
        super().__init__()
        if depth < 1 or depth % 2 != 1:
            raise ValueError("depth must be a positive odd integer")
        layers: list[nn.Module] = []
        if depth == 1:
            layers.append(nn.Conv2d(input_channels, 1, 1))
        else:
            layers.extend((nn.Conv2d(input_channels, hidden_channels, 1), nn.GELU()))
            for _ in range((depth - 1) // 2 - 1):
                layers.extend((nn.Conv2d(hidden_channels, hidden_channels, 1), nn.GELU()))
            layers.append(nn.Conv2d(hidden_channels, 1, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.network(feature))


def save_head(path: str | Path, head: PixelSDFHead, *, input_channels: int, hidden_channels: int, depth: int) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": head.state_dict(),
            "in_ch": input_channels,
            "hidden": hidden_channels,
            "depth": depth,
        },
        path,
    )


def load_head(path: str | Path) -> PixelSDFHead:
    # Checkpoints written by save_head contain tensors and primitive metadata
    # only, so the restricted loader is sufficient and avoids pickle-based
    # code execution for untrusted files.
    checkpoint = torch.load(str(path), map_location=DEVICE, weights_only=True)
    head = PixelSDFHead(
        int(checkpoint.get("in_ch", 256)),
        int(checkpoint.get("hidden", 128)),
        int(checkpoint.get("depth", 7)),
    ).to(DEVICE)
    head.load_state_dict(checkpoint["model"], strict=True)
    return head.eval()


@torch.inference_mode()
def predict_feature_map(head: PixelSDFHead, feature: torch.Tensor) -> np.ndarray:
    prediction = head(feature.unsqueeze(0).to(DEVICE))
    return prediction.squeeze(0).squeeze(0).detach().cpu().numpy().astype(np.float32)
