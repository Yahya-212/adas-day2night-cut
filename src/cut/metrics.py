"""Generative quality metrics for CUT: FID, LPIPS, and SSIM.

Enforces strict input range conventions:
- FID   : ``torch.uint8`` CHW tensors in ``[0, 255]`` (``normalize=False``)
- LPIPS : ``torch.float32`` CHW tensors in ``[-1, 1]``
- SSIM  : ``np.float32`` HWC arrays in ``[0, 1]`` (``data_range=1.0``)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import lpips
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity
import torch
import torch.nn as nn
from torchmetrics.image.fid import FrechetInceptionDistance

from src.data.dataset import IMAGE_EXTENSIONS


def _index_images(directory: Path | str, max_samples: int | None = None) -> dict[str, Path]:
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(f"Image directory not found: {root}")
    paths = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if max_samples is not None and max_samples > 0:
        paths = paths[:max_samples]
    return {p.stem: p for p in paths}


def _match_image_pairs(
    dir_a: Path | str,
    dir_b: Path | str,
    max_samples: int | None = None,
) -> list[tuple[Path, Path]]:
    idx_a = _index_images(dir_a)
    idx_b = _index_images(dir_b)
    common = sorted(set(idx_a.keys()).intersection(idx_b.keys()))
    if not common:
        raise ValueError(f"No matching image stems found between {dir_a} and {dir_b}.")
    if max_samples is not None and max_samples > 0:
        common = common[:max_samples]
    return [(idx_a[k], idx_b[k]) for k in common]


def pil_to_uint8_chw(img: Image.Image) -> torch.Tensor:
    """Convert PIL RGB image to uint8 CHW tensor in [0, 255] for FID."""
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    return torch.from_numpy(arr.copy()).permute(2, 0, 1)


def pil_to_lpips_tensor(img: Image.Image) -> torch.Tensor:
    """Convert PIL RGB image to float32 CHW tensor in [-1, 1] for LPIPS."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr.copy()).permute(2, 0, 1)
    return tensor * 2.0 - 1.0


def pil_to_float01_hwc(img: Image.Image) -> np.ndarray:
    """Convert PIL RGB image to float32 HWC array in [0, 1] for SSIM."""
    return np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0


def compute_ssim(
    day_dir: Path | str,
    fake_night_dir: Path | str,
    max_samples: int | None = None,
) -> dict[str, Any]:
    """Compute mean/std SSIM between aligned daytime and fake_night pairs."""
    pairs = _match_image_pairs(day_dir, fake_night_dir, max_samples=max_samples)
    scores: list[float] = []

    for day_path, fake_path in pairs:
        with Image.open(day_path) as day_im, Image.open(fake_path) as fake_im:
            day_rgb = day_im.convert("RGB")
            fake_rgb = fake_im.convert("RGB")
            if fake_rgb.size != day_rgb.size:
                fake_rgb = fake_rgb.resize(day_rgb.size, Image.Resampling.BICUBIC)
            a = pil_to_float01_hwc(day_rgb)
            b = pil_to_float01_hwc(fake_rgb)
        score = float(structural_similarity(a, b, data_range=1.0, channel_axis=-1))
        scores.append(score)

    arr = np.asarray(scores, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "num_pairs": len(scores),
    }


@torch.no_grad()
def compute_lpips(
    day_dir: Path | str,
    fake_night_dir: Path | str,
    net: str = "alex",
    batch_size: int = 16,
    device_str: str | None = None,
    max_samples: int | None = None,
    pretrained: bool = True,
    pnet_rand: bool = False,
    lpips_model: nn.Module | None = None,
) -> dict[str, Any]:
    """Compute mean/std LPIPS between aligned daytime and fake_night pairs."""
    pairs = _match_image_pairs(day_dir, fake_night_dir, max_samples=max_samples)
    if device_str is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    model = (
        lpips_model.to(device).eval()
        if lpips_model is not None
        else lpips.LPIPS(net=net, pretrained=pretrained, pnet_rand=pnet_rand, verbose=False).to(device).eval()
    )

    scores: list[float] = []
    for start in range(0, len(pairs), batch_size):
        batch_pairs = pairs[start : start + batch_size]
        day_tensors: list[torch.Tensor] = []
        fake_tensors: list[torch.Tensor] = []

        for day_path, fake_path in batch_pairs:
            with Image.open(day_path) as day_im, Image.open(fake_path) as fake_im:
                day_rgb = day_im.convert("RGB")
                fake_rgb = fake_im.convert("RGB")
                if fake_rgb.size != day_rgb.size:
                    fake_rgb = fake_rgb.resize(day_rgb.size, Image.Resampling.BICUBIC)
                day_tensors.append(pil_to_lpips_tensor(day_rgb))
                fake_tensors.append(pil_to_lpips_tensor(fake_rgb))

        batch_day = torch.stack(day_tensors, dim=0).to(device)
        batch_fake = torch.stack(fake_tensors, dim=0).to(device)
        dist = model(batch_day, batch_fake).reshape(-1).detach().cpu().numpy()
        scores.extend(float(v) for v in dist)

    arr = np.asarray(scores, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "net": net,
        "num_pairs": len(scores),
    }


@torch.no_grad()
def compute_fid(
    fake_dir: Path | str,
    real_dir: Path | str,
    feature: int | nn.Module = 2048,
    batch_size: int = 32,
    device_str: str | None = None,
    max_samples: int | None = None,
    fid_metric: FrechetInceptionDistance | None = None,
) -> dict[str, Any]:
    """Compute Frechet Inception Distance using uint8 [0, 255] CHW inputs."""
    fake_paths = list(_index_images(fake_dir, max_samples=max_samples).values())
    real_paths = list(_index_images(real_dir, max_samples=max_samples).values())
    if len(fake_paths) < 2 or len(real_paths) < 2:
        raise ValueError(
            f"FID requires at least 2 images per directory "
            f"(got fake={len(fake_paths)}, real={len(real_paths)})."
        )

    if device_str is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    metric = (
        fid_metric.to(device)
        if fid_metric is not None
        else FrechetInceptionDistance(feature=feature, normalize=False).to(device)
    )
    metric.reset()

    def _feed(paths: Sequence[Path], real_flag: bool) -> None:
        for start in range(0, len(paths), batch_size):
            batch_tensors: list[torch.Tensor] = []
            for path in paths[start : start + batch_size]:
                with Image.open(path) as im:
                    batch_tensors.append(pil_to_uint8_chw(im))
            batch = torch.stack(batch_tensors, dim=0).to(device)
            metric.update(batch, real=real_flag)

    _feed(real_paths, real_flag=True)
    _feed(fake_paths, real_flag=False)
    value = float(metric.compute().detach().cpu().item())

    return {
        "value": value,
        "num_fake": len(fake_paths),
        "num_real": len(real_paths),
    }


def evaluate_cut_metrics(
    fake_dir: Path | str,
    day_dir: Path | str | None = None,
    real_night_dir: Path | str | None = None,
    output_json: Path | str | None = None,
    lpips_net: str = "alex",
    batch_size: int = 16,
    device_str: str | None = None,
    max_samples: int | None = None,
    skip_fid: bool = False,
    skip_lpips: bool = False,
    skip_ssim: bool = False,
    lpips_pretrained: bool = True,
    lpips_pnet_rand: bool = False,
    fid_feature: int | nn.Module = 2048,
) -> dict[str, Any]:
    """Compute requested generative metrics (FID, LPIPS, SSIM) and export JSON."""
    report: dict[str, Any] = {
        "fake_dir": str(fake_dir),
        "day_dir": str(day_dir) if day_dir is not None else None,
        "real_night_dir": str(real_night_dir) if real_night_dir is not None else None,
        "metrics": {},
    }

    if not skip_ssim and day_dir is not None:
        report["metrics"]["ssim"] = compute_ssim(
            day_dir=day_dir,
            fake_night_dir=fake_dir,
            max_samples=max_samples,
        )

    if not skip_lpips and day_dir is not None:
        report["metrics"]["lpips"] = compute_lpips(
            day_dir=day_dir,
            fake_night_dir=fake_dir,
            net=lpips_net,
            batch_size=batch_size,
            device_str=device_str,
            max_samples=max_samples,
            pretrained=lpips_pretrained,
            pnet_rand=lpips_pnet_rand,
        )

    if not skip_fid and real_night_dir is not None:
        report["metrics"]["fid"] = compute_fid(
            fake_dir=fake_dir,
            real_dir=real_night_dir,
            feature=fid_feature,
            batch_size=batch_size,
            device_str=device_str,
            max_samples=max_samples,
        )

    if output_json is not None:
        out_path = Path(output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute FID, LPIPS, and SSIM for CUT translations.")
    parser.add_argument("--fake-dir", type=Path, required=True, help="Directory of fake_night images.")
    parser.add_argument("--day-dir", type=Path, default=None, help="Directory of source day images (LPIPS/SSIM).")
    parser.add_argument("--real-night-dir", type=Path, default=None, help="Directory of real night images (FID).")
    parser.add_argument("--output-json", type=Path, default=Path("results/cut_metrics.json"))
    parser.add_argument("--lpips-net", type=str, default="alex", choices=["alex", "vgg", "squeeze"])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--skip-fid", action="store_true")
    parser.add_argument("--skip-lpips", action="store_true")
    parser.add_argument("--skip-ssim", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    report = evaluate_cut_metrics(
        fake_dir=args.fake_dir,
        day_dir=args.day_dir,
        real_night_dir=args.real_night_dir,
        output_json=args.output_json,
        lpips_net=args.lpips_net,
        batch_size=args.batch_size,
        device_str=args.device,
        max_samples=args.max_samples,
        skip_fid=args.skip_fid,
        skip_lpips=args.skip_lpips,
        skip_ssim=args.skip_ssim,
    )
    print(f"Saved CUT metrics to {args.output_json}:")
    print(json.dumps(report["metrics"], indent=2))


if __name__ == "__main__":
    main()
