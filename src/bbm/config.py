from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class Config:
    sam2_config: str = "configs/sam2.1/sam2.1_hiera_l.yaml"
    sam2_checkpoint: str = "../sdf-project/checkpoints/sam2.1_hiera_large.pt"
    target_long_side: int = 896
    sam2_fpn_levels: tuple[int, ...] = (1, 2)
    head_depth: int = 7
    hidden_channels: int = 256
    epochs: int = 100
    batch_size: int = 1
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    loss: str = "smooth_l1"
    boundary_band: float = 0.15
    boundary_weight: float = 3.0
    eikonal_weight: float = 0.05
    seed: int = 42
    clip_alpha: float = 0.30
    clip_min_px: float = 30.0
    clip_max_px: float = 140.0
    use_object_crop: bool = True
    dino_model: str = "facebook/dinov3-vitb16-pretrain-lvd1689m"
    dino_long_side: int = 630
    dino_threshold: float | None = None
    dino_min_area: int = 800
    tau_object_fallback: float = 0.55
    tau_calibration_images: int = 2
    tau_calibration_min_area: int = 2000
    min_instance_area: int = 10000
    tau_grow: float = 0.0
    expand_px: int = -1
    edge_weight: float = -1.0

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        path = Path(path).resolve()
        raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        valid = {field.name for field in fields(cls)}
        unknown = sorted(set(raw) - valid)
        if unknown:
            raise ValueError(f"Unknown configuration keys: {', '.join(unknown)}")
        checkpoint = Path(str(raw.get("sam2_checkpoint", cls.sam2_checkpoint)))
        if not checkpoint.is_absolute():
            raw["sam2_checkpoint"] = str((path.parent / checkpoint).resolve())
        return cls(**raw)
