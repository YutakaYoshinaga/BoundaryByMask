from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .config import Config
from .data import find_query_images, read_bgr
from .decoder import reconstruct_instances, save_segmentation
from .encoders import DINOv3Encoder, SAM2FPNEncoder
from .localization import localize_object
from .model import load_head, predict_feature_map


def _release_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def run_inference(data_root: Path, artifacts: Path, output_dir: Path, config: Config) -> None:
    images = find_query_images(data_root)
    metadata = json.loads((artifacts / "metadata.json").read_text(encoding="utf-8"))
    tau_object = float(metadata.get("tau_object", config.tau_object_fallback))
    output_dir.mkdir(parents=True, exist_ok=True)

    object_masks: dict[str, np.ndarray] = {}
    if config.use_object_crop:
        print("[1/2] Localizing query objects with DINOv3")
        prototype = np.load(artifacts / "object_prototype.npy").astype(np.float32)
        dino = DINOv3Encoder(config.dino_model, fp16=True)
        for image_path in images:
            image = read_bgr(image_path)
            mask, _, threshold = localize_object(
                image,
                prototype,
                dino,
                long_side=config.dino_long_side,
                threshold=config.dino_threshold,
                min_area=config.dino_min_area,
            )
            object_masks[image_path.stem] = mask
            print(f"[localize] {image_path.name}: threshold={threshold:.4f}")
        del dino
        _release_cuda()

    print("[2/2] Regressing SDF and reconstructing instances")
    levels = metadata.get("fpn_levels", list(config.sam2_fpn_levels))
    sam = SAM2FPNEncoder(config.sam2_config, config.sam2_checkpoint, levels)
    head = load_head(artifacts / "bbm_sdf_head.pth")
    sdf_dir = output_dir / "sdf"
    sdf_dir.mkdir(parents=True, exist_ok=True)
    for index, image_path in enumerate(images, 1):
        image = read_bgr(image_path)
        feature, resize_metadata = sam.encode(image, config.target_long_side)
        low_resolution = predict_feature_map(head, feature)
        prediction = torch.from_numpy(low_resolution).unsqueeze(0).unsqueeze(0)
        prediction = F.interpolate(
            prediction,
            size=(resize_metadata.padded_height, resize_metadata.padded_width),
            mode="bilinear",
            align_corners=False,
        )
        sdf_model = prediction[
            ..., : resize_metadata.resized_height, : resize_metadata.resized_width
        ].squeeze().numpy().astype(np.float32)
        model_image = cv2.resize(
            image,
            (resize_metadata.resized_width, resize_metadata.resized_height),
            interpolation=cv2.INTER_LINEAR,
        )
        if image_path.stem in object_masks:
            model_object_mask = cv2.resize(
                object_masks[image_path.stem].astype(np.uint8),
                (resize_metadata.resized_width, resize_metadata.resized_height),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
            sdf_model[~model_object_mask] = -1.0
        sdf = cv2.resize(
            sdf_model,
            (resize_metadata.original_width, resize_metadata.original_height),
            interpolation=cv2.INTER_LINEAR,
        )
        np.save(sdf_dir / f"{image_path.stem}.npy", sdf)
        visualization = ((sdf + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
        cv2.imwrite(str(sdf_dir / f"{image_path.stem}.png"), cv2.applyColorMap(visualization, cv2.COLORMAP_TURBO))
        spatial_scale = resize_metadata.resized_width / resize_metadata.original_width
        model_labels = reconstruct_instances(
            sdf_model,
            model_image,
            tau_object=tau_object,
            min_instance_area=config.min_instance_area,
            tau_grow=config.tau_grow,
            expand_px=config.expand_px,
            edge_weight=config.edge_weight,
            spatial_scale=spatial_scale,
        )
        labels = cv2.resize(
            model_labels,
            (resize_metadata.original_width, resize_metadata.original_height),
            interpolation=cv2.INTER_NEAREST,
        ).astype(np.int32)
        save_segmentation(output_dir, image_path.stem, labels, image)
        instance_count = sum(int(value) != 0 for value in np.unique(labels))
        print(f"[infer {index}/{len(images)}] {image_path.name}: instances={instance_count}")
    print(f"[done] segmentation results: {output_dir}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Boundary-by-Mask inference")
    parser.add_argument("--data", type=Path, default=Path("data"), help="Dataset root")
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"), help="Trained artifacts")
    parser.add_argument("--output", type=Path, default=Path("outputs"), help="Inference output directory")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"), help="YAML configuration")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run_inference(args.data.resolve(), args.artifacts.resolve(), args.output.resolve(), Config.load(args.config))


if __name__ == "__main__":
    main()
