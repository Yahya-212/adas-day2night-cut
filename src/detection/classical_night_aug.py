"""Photometric-only classical night augmentation pipeline (Exp 2 control).

Applies brightness reduction, gamma darkening, sensor (Gaussian) noise, and
subtle color jitter without any geometric transforms so YOLO bounding boxes
stay pixel-exact at 640x360.
"""

from __future__ import annotations

import argparse
import inspect
from pathlib import Path
import random
import shutil
from typing import Any, Sequence

import albumentations as A
import numpy as np
from PIL import Image

from src.data.dataset import IMAGE_EXTENSIONS

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **_kwargs):
        return iterable


def _build_gauss_noise_transform(p: float = 0.8) -> A.BasicTransform:
    """Create GaussNoise compatible with both Albumentations 1.4.x and 2.x."""
    params = inspect.signature(A.GaussNoise.__init__).parameters
    if "std_range" in params:
        # Albumentations >= 2.0 expects normalized std_range in [0, 1].
        return A.GaussNoise(std_range=(0.015, 0.05), p=p)
    # Albumentations 1.4.x fallback.
    return A.GaussNoise(var_limit=(15.0, 120.0), p=p)


def build_classical_night_pipeline(seed: int | None = None) -> A.Compose:
    """Build strictly photometric night-simulation augmentation pipeline."""
    transforms_list: list[Any] = [
        A.RandomBrightnessContrast(
            brightness_limit=(-0.55, -0.30),
            contrast_limit=(-0.20, 0.20),
            p=1.0,
        ),
        A.RandomGamma(gamma_limit=(130, 210), p=0.9),
        A.ColorJitter(
            brightness=0.15,
            contrast=0.15,
            saturation=0.25,
            hue=0.05,
            p=0.8,
        ),
        _build_gauss_noise_transform(p=0.8),
    ]
    compose_kwargs: dict[str, Any] = {}
    if seed is not None and "seed" in inspect.signature(A.Compose.__init__).parameters:
        compose_kwargs["seed"] = int(seed)
    return A.Compose(transforms_list, **compose_kwargs)


def apply_classical_night_aug(
    image_rgb: np.ndarray,
    pipeline: A.Compose | None = None,
    seed: int | None = None,
) -> np.ndarray:
    """Apply photometric-only night augmentation preserving exact shape and dtype."""
    if not isinstance(image_rgb, np.ndarray) or image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(
            f"Expected RGB image array of shape (H, W, 3), got "
            f"{type(image_rgb).__name__} with shape {getattr(image_rgb, 'shape', None)}."
        )
    if image_rgb.dtype != np.uint8:
        raise ValueError(f"Expected uint8 image array, got {image_rgb.dtype}.")

    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    aug = pipeline if pipeline is not None else build_classical_night_pipeline(seed=seed)
    out = aug(image=image_rgb)["image"]
    out = np.asarray(out, dtype=np.uint8)

    if out.shape != image_rgb.shape:
        raise RuntimeError(
            f"Photometric augmentation unexpectedly altered image shape: "
            f"{image_rgb.shape} -> {out.shape}"
        )
    return out


def generate_classical_night_dataset(
    day_images_dir: Path | str,
    day_labels_dir: Path | str,
    output_dir: Path | str,
    night_prob: float = 0.5,
    seed: int = 42,
    jpeg_quality: int = 95,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Generate an N-image Exp 2 dataset keeping exact filenames, sizes, and YOLO labels.

    A deterministic fraction ``night_prob`` of daytime images is passed through
    the photometric night augmentation pipeline; remaining images are copied
    unchanged so total image count N matches ``day_train`` (Exp 1).
    """
    if not (0.0 <= night_prob <= 1.0):
        raise ValueError(f"night_prob must be in [0, 1], got {night_prob}")

    src_img_dir = Path(day_images_dir)
    src_lbl_dir = Path(day_labels_dir)
    if not src_img_dir.is_dir():
        raise FileNotFoundError(f"Day images directory not found: {src_img_dir}")
    if not src_lbl_dir.is_dir():
        raise FileNotFoundError(f"Day labels directory not found: {src_lbl_dir}")

    image_paths = sorted(
        p for p in src_img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise ValueError(f"No images found in {src_img_dir}")

    out_root = Path(output_dir)
    out_img_dir = out_root / "images"
    out_lbl_dir = out_root / "labels"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    pipeline = build_classical_night_pipeline(seed=seed)
    num_augmented = 0

    iterator = tqdm(image_paths, desc="Classical Night Aug (Exp 2)", unit="img") if show_progress else image_paths
    for idx, src_path in enumerate(iterator):
        src_lbl = src_lbl_dir / f"{src_path.stem}.txt"
        if not src_lbl.is_file():
            raise FileNotFoundError(f"Missing YOLO label for '{src_path.name}': {src_lbl}")

        dst_img = out_img_dir / src_path.name
        dst_lbl = out_lbl_dir / src_lbl.name

        if rng.random() < night_prob:
            with Image.open(src_path) as raw:
                arr = np.asarray(raw.convert("RGB"), dtype=np.uint8)
            aug_arr = apply_classical_night_aug(arr, pipeline=pipeline, seed=seed + idx)
            aug_img = Image.fromarray(aug_arr, mode="RGB")
            if dst_img.suffix.lower() in {".jpg", ".jpeg"}:
                aug_img.save(dst_img, format="JPEG", quality=jpeg_quality)
            else:
                aug_img.save(dst_img)
            num_augmented += 1
        else:
            shutil.copy2(src_path, dst_img)

        shutil.copy2(src_lbl, dst_lbl)

    return {
        "output_dir": str(out_root),
        "images_dir": str(out_img_dir),
        "labels_dir": str(out_lbl_dir),
        "total_images": len(image_paths),
        "augmented_images": num_augmented,
        "night_prob": float(night_prob),
        "seed": int(seed),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate photometric classical night dataset (Exp 2).")
    parser.add_argument("--day-images", type=Path, required=True, help="Source day_train images dir.")
    parser.add_argument("--day-labels", type=Path, required=True, help="Source day_train YOLO labels dir.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/classical_night_aug"))
    parser.add_argument("--night-prob", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    summary = generate_classical_night_dataset(
        day_images_dir=args.day_images,
        day_labels_dir=args.day_labels,
        output_dir=args.output_dir,
        night_prob=args.night_prob,
        seed=args.seed,
    )
    print(
        f"Generated Exp 2 dataset at {summary['output_dir']}: "
        f"{summary['augmented_images']}/{summary['total_images']} images augmented "
        f"(night_prob={summary['night_prob']})."
    )


if __name__ == "__main__":
    main()
