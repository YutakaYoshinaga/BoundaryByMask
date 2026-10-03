from __future__ import annotations

import argparse
import gc
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .calibration import calibrate_tau
from .config import Config
from .data import ImageMaskPair, find_training_pairs, read_bgr
from .encoders import DEVICE, DINOv3Encoder, ResizeMetadata, SAM2FPNEncoder, restore_prediction
from .localization import collect_object_prototype, save_prototype
from .model import PixelSDFHead, predict_feature_map, save_head
from .sdf import estimate_clip_width, normalized_sdf


@dataclass
class CachedReference:
    pair: ImageMaskPair
    feature: torch.Tensor
    target_sdf: torch.Tensor
    metadata: ResizeMetadata
    mask_bgr: np.ndarray


def _release_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def _cache_references(pairs: list[ImageMaskPair], config: Config, clip_px: float) -> list[CachedReference]:
    encoder = SAM2FPNEncoder(
        config.sam2_config, config.sam2_checkpoint, config.sam2_fpn_levels
    )
    references: list[CachedReference] = []
    for index, pair in enumerate(pairs, 1):
        image = read_bgr(pair.image)
        mask = read_bgr(pair.mask)
        if image.shape[:2] != mask.shape[:2]:
            raise ValueError(
                f"Image/mask size mismatch for {pair.stem}: "
                f"image={image.shape[:2]}, mask={mask.shape[:2]}"
            )
        feature, metadata = encoder.encode(image, config.target_long_side)
        target = normalized_sdf(mask, clip_px)
        references.append(
            CachedReference(pair, feature, torch.from_numpy(target).unsqueeze(0), metadata, mask)
        )
        print(f"[cache {index}/{len(pairs)}] {pair.stem}: feature={tuple(feature.shape)}")
    del encoder
    _release_cuda()
    return references


def _eikonal_loss(prediction: torch.Tensor) -> torch.Tensor:
    dx = prediction[..., 1:, :] - prediction[..., :-1, :]
    dy = prediction[..., :, 1:] - prediction[..., :, :-1]
    gradient_norm = torch.sqrt(dx.square().mean() + dy.square().mean() + 1e-12)
    return (gradient_norm - 1.0).abs()


def _pixel_loss(prediction: torch.Tensor, target: torch.Tensor, name: str) -> torch.Tensor:
    if name == "smooth_l1":
        return F.smooth_l1_loss(prediction, target, beta=0.1, reduction="none")
    if name == "l2":
        return F.mse_loss(prediction, target, reduction="none")
    if name == "l1":
        return F.l1_loss(prediction, target, reduction="none")
    raise ValueError(f"Unsupported loss: {name}")


def train_head(references: list[CachedReference], config: Config) -> PixelSDFHead:
    if config.batch_size != 1:
        raise ValueError("The published pipeline uses batch_size=1 because reference image sizes may differ")
    input_channels = int(references[0].feature.shape[0])
    if any(reference.feature.shape[0] != input_channels for reference in references):
        raise RuntimeError("SAM2 returned inconsistent channel dimensions")
    head = PixelSDFHead(input_channels, config.hidden_channels, config.head_depth).to(DEVICE)
    if DEVICE.type == "cuda":
        head = head.to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(head.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    generator = random.Random(config.seed)
    for epoch in range(config.epochs):
        head.train()
        order = list(range(len(references)))
        generator.shuffle(order)
        total_loss = 0.0
        for index in order:
            reference = references[index]
            feature = reference.feature.unsqueeze(0).to(DEVICE).float()
            target = reference.target_sdf.unsqueeze(0).to(DEVICE).float()
            if DEVICE.type == "cuda":
                feature = feature.to(memory_format=torch.channels_last)
            prediction = head(feature)
            prediction = F.interpolate(
                prediction,
                size=(reference.metadata.padded_height, reference.metadata.padded_width),
                mode="bilinear",
                align_corners=False,
            )
            prediction = restore_prediction(prediction, reference.metadata)
            weights = torch.where(
                target.abs() <= config.boundary_band,
                torch.full_like(target, config.boundary_weight),
                torch.ones_like(target),
            )
            loss = (weights * _pixel_loss(prediction, target, config.loss)).mean()
            loss = loss + config.eikonal_weight * _eikonal_loss(prediction)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
        print(f"[train {epoch + 1:03d}/{config.epochs:03d}] loss={total_loss / len(references):.6f}")
    return head.eval()


@torch.inference_mode()
def _reference_predictions(head: PixelSDFHead, references: list[CachedReference]) -> list[tuple[np.ndarray, np.ndarray]]:
    results = []
    for reference in references:
        low_resolution = predict_feature_map(head, reference.feature)
        tensor = torch.from_numpy(low_resolution).unsqueeze(0).unsqueeze(0)
        tensor = F.interpolate(
            tensor,
            size=(reference.metadata.padded_height, reference.metadata.padded_width),
            mode="bilinear",
            align_corners=False,
        )
        full_resolution = restore_prediction(tensor, reference.metadata).squeeze().numpy().astype(np.float32)
        results.append((full_resolution, reference.mask_bgr))
    return results


def run_training(data_root: Path, output_dir: Path, config: Config) -> None:
    pairs = find_training_pairs(data_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[data] {len(pairs)} reference pair(s)")

    prototype_path = output_dir / "object_prototype.npy"
    if config.use_object_crop:
        print("[1/4] Collecting the DINOv3 object prototype")
        dino = DINOv3Encoder(config.dino_model, fp16=True)
        prototype = collect_object_prototype(pairs, dino, config.dino_long_side)
        save_prototype(prototype_path, prototype)
        del dino
        _release_cuda()

    print("[2/4] Building normalized GT-SDF maps and caching SAM2 features")
    clip_px = estimate_clip_width(
        [pair.mask for pair in pairs], config.clip_alpha, config.clip_min_px, config.clip_max_px
    )
    print(f"[sdf] truncation radius={clip_px:.3f}px")
    references = _cache_references(pairs, config, clip_px)

    print("[3/4] Training the pixel-wise SDF head")
    head = train_head(references, config)
    weights_path = output_dir / "bbm_sdf_head.pth"
    save_head(
        weights_path,
        head,
        input_channels=int(references[0].feature.shape[0]),
        hidden_channels=config.hidden_channels,
        depth=config.head_depth,
    )

    print("[4/4] Calibrating the SDF seed threshold on references")
    tau_object = calibrate_tau(
        _reference_predictions(head, references),
        reference_count=config.tau_calibration_images,
        min_area=config.tau_calibration_min_area,
        seed=0,
    )
    metadata = {
        "method": "Boundary-by-Mask v2",
        "sdf_encoder": "sam2_fpn_fusion",
        "fpn_levels": list(config.sam2_fpn_levels),
        "feature_stride": min(SAM2FPNEncoder.FPN_STRIDES[level] for level in config.sam2_fpn_levels),
        "feature_shape": list(references[0].feature.shape),
        "reference_count": len(pairs),
        "clip_px": clip_px,
        "tau_object": tau_object,
        "prototype": prototype_path.name if config.use_object_crop else None,
        "weights": weights_path.name,
        "config": asdict(config),
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"[done] weights: {weights_path}")
    print(f"[done] calibrated tau_object={tau_object:.3f}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train Boundary-by-Mask from a few RGB/mask pairs")
    parser.add_argument("--data", type=Path, default=Path("data"), help="Dataset root")
    parser.add_argument("--output", type=Path, default=Path("artifacts"), help="Training artifact directory")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"), help="YAML configuration")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = Config.load(args.config)
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    run_training(args.data.resolve(), args.output.resolve(), config)


if __name__ == "__main__":
    main()
