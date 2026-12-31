"""PyTorch datasets for unpaired CUT training and full-frame 640x360 inference."""

from __future__ import annotations

from pathlib import Path
import random
from typing import Any

from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode


IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png"})


def denormalize_tensor(x: torch.Tensor) -> torch.Tensor:
    """Map tensor from [-1, 1] back to [0, 1], clamped."""
    return ((x + 1.0) * 0.5).clamp(0.0, 1.0)


def _list_images(directory: Path | str, max_samples: int | None = None) -> list[Path]:
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(f"Image directory not found: {root}")
    paths = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not paths:
        raise ValueError(f"No images ({sorted(IMAGE_EXTENSIONS)}) found in directory: {root}")
    if max_samples is not None and max_samples > 0:
        paths = paths[:max_samples]
    return paths


def _ensure_min_size(img: Image.Image, min_size: int) -> Image.Image:
    """Defensively resize an image preserving aspect ratio if smaller than min_size."""
    w, h = img.size
    if w >= min_size and h >= min_size:
        return img
    scale = max(min_size / w, min_size / h)
    new_w = max(min_size, int(round(w * scale)))
    new_h = max(min_size, int(round(h * scale)))
    return img.resize((new_w, new_h), Image.Resampling.BICUBIC)


class UnpairedDayNightDataset(Dataset):
    """Unpaired day/night dataset yielding random 256x256 crops in [-1, 1].

    Day images are iterated sequentially (modulo length) while night images are
    sampled uniformly at random so pairings differ across epochs.
    """

    def __init__(
        self,
        day_dir: Path | str,
        night_dir: Path | str,
        crop_size: int = 256,
        horizontal_flip: bool = True,
        max_samples: int | None = None,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if crop_size <= 0:
            raise ValueError(f"crop_size must be > 0, got {crop_size}")
        self.day_paths = _list_images(day_dir, max_samples=max_samples)
        self.night_paths = _list_images(night_dir, max_samples=max_samples)
        self.crop_size = int(crop_size)
        self.rng = random.Random(seed)

        tf_ops: list[Any] = [
            transforms.RandomCrop((self.crop_size, self.crop_size)),
        ]
        if horizontal_flip:
            tf_ops.append(transforms.RandomHorizontalFlip(p=0.5))
        tf_ops.extend(
            [
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ]
        )
        self.transform = transforms.Compose(tf_ops)

    def __len__(self) -> int:
        return max(len(self.day_paths), len(self.night_paths))

    def _load_crop(self, path: Path) -> torch.Tensor:
        with Image.open(path) as raw:
            rgb = raw.convert("RGB")
            rgb = _ensure_min_size(rgb, self.crop_size)
            return self.transform(rgb)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        day_path = self.day_paths[idx % len(self.day_paths)]
        night_idx = self.rng.randint(0, len(self.night_paths) - 1)
        night_path = self.night_paths[night_idx]
        return {
            "day": self._load_crop(day_path),
            "night": self._load_crop(night_path),
            "day_path": str(day_path),
            "night_path": str(night_path),
        }


class DayInferenceDataset(Dataset):
    """Full-frame inference dataset (default 640x360, exact 16:9) in [-1, 1]."""

    def __init__(
        self,
        image_dir: Path | str,
        target_width: int = 640,
        target_height: int = 360,
        max_samples: int | None = None,
    ) -> None:
        super().__init__()
        if target_width <= 0 or target_height <= 0:
            raise ValueError(f"Invalid target size: {target_width}x{target_height}")
        self.image_paths = _list_images(image_dir, max_samples=max_samples)
        self.target_width = int(target_width)
        self.target_height = int(target_height)
        self.to_tensor = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ]
        )

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        path = self.image_paths[idx]
        with Image.open(path) as raw:
            rgb = raw.convert("RGB")
            if rgb.size != (self.target_width, self.target_height):
                rgb = transforms.functional.resize(
                    rgb,
                    size=[self.target_height, self.target_width],
                    interpolation=InterpolationMode.BICUBIC,
                )
            tensor = self.to_tensor(rgb)
        return {
            "image": tensor,
            "image_id": path.stem,
            "path": str(path),
        }
