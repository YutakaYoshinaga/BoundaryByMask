from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")
PATCH_MULTIPLE = 16


@dataclass(frozen=True)
class ResizeMetadata:
    original_height: int
    original_width: int
    resized_height: int
    resized_width: int
    padded_height: int
    padded_width: int


def resize_and_pad(image: np.ndarray, long_side: int, multiple: int = PATCH_MULTIPLE) -> tuple[np.ndarray, ResizeMetadata]:
    height, width = image.shape[:2]
    scale = float(long_side) / max(height, width)
    resized_height = int(round(height * scale))
    resized_width = int(round(width * scale))
    resized = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
    padded_height = ((resized_height + multiple - 1) // multiple) * multiple
    padded_width = ((resized_width + multiple - 1) // multiple) * multiple
    canvas = np.zeros((padded_height, padded_width, 3), dtype=np.uint8)
    canvas[:resized_height, :resized_width] = resized
    return canvas, ResizeMetadata(
        height, width, resized_height, resized_width, padded_height, padded_width
    )


def restore_prediction(prediction: torch.Tensor, metadata: ResizeMetadata) -> torch.Tensor:
    cropped = prediction[..., : metadata.resized_height, : metadata.resized_width]
    return F.interpolate(
        cropped,
        size=(metadata.original_height, metadata.original_width),
        mode="bilinear",
        align_corners=False,
    )


def _first_4d_tensor(value: Any) -> torch.Tensor | None:
    if torch.is_tensor(value):
        return value if value.ndim == 4 else None
    if isinstance(value, dict):
        values = value.values()
    elif isinstance(value, (list, tuple)):
        values = value
    else:
        return None
    for child in values:
        tensor = _first_4d_tensor(child)
        if tensor is not None:
            return tensor
    return None


class SAM2Encoder(nn.Module):
    """Frozen SAM2 image encoder used by the experiment implementation."""

    def __init__(self, config_name: str, checkpoint: str):
        super().__init__()
        from sam2.build_sam import build_sam2

        self.model = build_sam2(config_name, checkpoint, device=str(DEVICE)).eval()

    @torch.inference_mode()
    def encode(self, image_bgr: np.ndarray, target_long_side: int) -> tuple[torch.Tensor, ResizeMetadata]:
        padded, metadata = resize_and_pad(image_bgr, target_long_side)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0)
        output = self.model.image_encoder(tensor.unsqueeze(0).to(DEVICE))
        feature = _first_4d_tensor(output)
        if feature is None:
            raise RuntimeError("SAM2 image encoder did not return a four-dimensional feature map")
        if feature.shape[-1] > 8 and feature.shape[1] <= 8:
            feature = feature.permute(0, 3, 1, 2).contiguous()
        return feature.squeeze(0).detach().cpu().float().contiguous(), metadata


class SAM2FPNEncoder(SAM2Encoder):
    """Fuse selected SAM2 FPN maps at the finest selected resolution."""

    FPN_STRIDES = {0: 4, 1: 8, 2: 16}

    def __init__(self, config_name: str, checkpoint: str, levels: tuple[int, ...] | list[int]):
        super().__init__(config_name, checkpoint)
        self.levels = tuple(int(level) for level in levels)
        if not self.levels or len(set(self.levels)) != len(self.levels):
            raise ValueError("sam2_fpn_levels must contain unique levels")
        invalid = sorted(set(self.levels) - self.FPN_STRIDES.keys())
        if invalid:
            raise ValueError(f"Unsupported SAM2 FPN levels: {invalid}")

    @property
    def output_stride(self) -> int:
        return min(self.FPN_STRIDES[level] for level in self.levels)

    @torch.inference_mode()
    def encode(
        self, image_bgr: np.ndarray, target_long_side: int
    ) -> tuple[torch.Tensor, ResizeMetadata]:
        padded, metadata = resize_and_pad(image_bgr, target_long_side)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0)
        output = self.model.image_encoder(tensor.unsqueeze(0).to(DEVICE))
        fpn = output.get("backbone_fpn") if isinstance(output, dict) else None
        if not isinstance(fpn, (list, tuple)) or len(fpn) < 3:
            raise RuntimeError("SAM2 image encoder did not return the expected three FPN maps")
        target_size = max((fpn[level].shape[-2:] for level in self.levels), key=lambda size: size[0] * size[1])
        features = []
        # Coarse-to-fine ordering keeps the v2 checkpoint layout stable.
        for level in sorted(self.levels, reverse=True):
            feature = fpn[level]
            if feature.shape[-2:] != target_size:
                feature = F.interpolate(feature, size=target_size, mode="bilinear", align_corners=False)
            features.append(feature)
        fused = torch.cat(features, dim=1)
        return fused.squeeze(0).detach().cpu().float().contiguous(), metadata


class DINOv3Encoder:
    """DINOv3 patch-grid encoder used for object localization."""

    def __init__(self, model_name: str, fp16: bool = True):
        from transformers import AutoImageProcessor, AutoModel

        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(DEVICE).eval()
        self.patch_size = int(getattr(self.model.config, "patch_size", 16))
        self.register_tokens = int(getattr(self.model.config, "num_register_tokens", 0))
        self.fp16 = fp16 and DEVICE.type == "cuda"
        if self.fp16:
            self.model.half()

    @torch.inference_mode()
    def encode_grid(self, image_rgb: np.ndarray) -> torch.Tensor:
        pixels = self.processor(
            images=Image.fromarray(image_rgb),
            return_tensors="pt",
            do_resize=False,
            do_center_crop=False,
        )["pixel_values"].to(DEVICE)
        if self.fp16:
            pixels = pixels.half()
        tokens = self.model(pixel_values=pixels).last_hidden_state[:, 1 + self.register_tokens :, :]
        token_count, channels = tokens.shape[1:]
        grid_height = pixels.shape[-2] // self.patch_size
        grid_width = pixels.shape[-1] // self.patch_size
        if grid_height * grid_width != token_count:
            ratio = pixels.shape[-2] / max(pixels.shape[-1], 1)
            candidates = [(i, token_count // i) for i in range(1, int(math.sqrt(token_count)) + 1) if token_count % i == 0]
            grid_height, grid_width = min(candidates, key=lambda pair: abs(pair[0] / max(pair[1], 1) - ratio))
        grid = tokens[0].reshape(grid_height, grid_width, channels).permute(2, 0, 1).contiguous()
        return F.normalize(grid, dim=0)


def dino_preprocess(image_rgb: np.ndarray, long_side: int) -> tuple[np.ndarray, tuple[int, int]]:
    height, width = image_rgb.shape[:2]
    scale = float(long_side) / max(height, width)
    resized_height = int(round(height * scale))
    resized_width = int(round(width * scale))
    resized = cv2.resize(image_rgb, (resized_width, resized_height), interpolation=cv2.INTER_CUBIC)
    padded_height = ((resized_height + 15) // 16) * 16
    padded_width = ((resized_width + 15) // 16) * 16
    canvas = np.zeros((padded_height, padded_width, 3), np.uint8)
    canvas[:resized_height, :resized_width] = resized
    return canvas, (resized_height, resized_width)
