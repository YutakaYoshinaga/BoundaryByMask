from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2


IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG")


@dataclass(frozen=True)
class ImageMaskPair:
    stem: str
    image: Path
    mask: Path


def _images_by_stem(directory: Path) -> dict[str, Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Directory not found: {directory}")
    result: dict[str, Path] = {}
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix in IMAGE_EXTENSIONS:
            result.setdefault(path.stem, path)
    return result


def find_training_pairs(data_root: str | Path) -> list[ImageMaskPair]:
    root = Path(data_root)
    images = _images_by_stem(root / "train" / "images")
    masks = _images_by_stem(root / "train" / "masks")
    pairs: list[ImageMaskPair] = []
    for stem, image in images.items():
        mask = masks.get(stem) or masks.get(f"part_{stem}")
        if mask is not None:
            pairs.append(ImageMaskPair(stem, image, mask))
    if not pairs:
        raise RuntimeError(
            "No image/mask pairs found. Expected data/train/images/<stem>.* and "
            "data/train/masks/<stem>.* (or part_<stem>.*)."
        )
    missing = sorted(set(images) - {pair.stem for pair in pairs})
    if missing:
        raise RuntimeError(f"Masks are missing for: {', '.join(missing)}")
    return pairs


def find_query_images(data_root: str | Path) -> list[Path]:
    images = list(_images_by_stem(Path(data_root) / "query" / "images").values())
    if not images:
        raise RuntimeError("No query images found under data/query/images")
    return images


def read_bgr(path: str | Path) -> "cv2.typing.MatLike":
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return image
