"""2D quality filter (Image Mining) for CUT day-to-night translations.

Combines two orthogonal, interpretable axes:
- Axis X (``S_geom``): geometric preservation via ``dinov2_vits14`` patch tokens.
  Enforces Technical Constraint #2: dedicated resize from 640x360 to **448x252**
  (32x14 by 18x14, exact 16:9 ratio, 576 tokens) while keeping on-disk images
  untouched at 640x360.
- Axis Y (``S_night``): zero-shot nocturnal realism via ``OpenCLIP ViT-B-32``
  (night prompts minus day prompts cosine similarity), optionally calibrated
  against ``night_train`` (never ``night_test``).
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from src.data.dataset import IMAGE_EXTENSIONS
from src.data.prepare_bdd100k import load_config

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **_kwargs):
        return iterable


DINOV2_WIDTH: int = 448
DINOV2_HEIGHT: int = 252
DINOV2_PATCH_SIZE: int = 14
DINOV2_NUM_PATCHES: int = (DINOV2_WIDTH // DINOV2_PATCH_SIZE) * (DINOV2_HEIGHT // DINOV2_PATCH_SIZE)  # 576
DINOV2_VITS14_DIM: int = 384

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

DEFAULT_NIGHT_PROMPTS: tuple[str, ...] = (
    "a nighttime road driving scene with car headlights and streetlights",
)
DEFAULT_DAY_PROMPTS: tuple[str, ...] = (
    "a bright daytime road driving scene under sunlight",
)


def validate_dinov2_dimensions(
    width: int = DINOV2_WIDTH,
    height: int = DINOV2_HEIGHT,
    patch_size: int = DINOV2_PATCH_SIZE,
) -> tuple[int, int]:
    """Validate DINOv2 input dimensions are divisible by patch_size and exact 16:9."""
    if width <= 0 or height <= 0 or patch_size <= 0:
        raise ValueError(f"Invalid DINOv2 parameters: width={width}, height={height}, patch_size={patch_size}")
    if width % patch_size != 0 or height % patch_size != 0:
        raise ValueError(
            f"DINOv2 dimensions ({width}x{height}) must be strictly divisible by patch_size={patch_size}."
        )
    if width * 9 != height * 16:
        raise ValueError(
            f"DINOv2 dimensions ({width}x{height}) must preserve exact 16:9 aspect ratio "
            f"(got {width / height:.6f} instead of {16 / 9:.6f})."
        )
    return width // patch_size, height // patch_size


def build_dinov2_transform(
    width: int = DINOV2_WIDTH,
    height: int = DINOV2_HEIGHT,
    patch_size: int = DINOV2_PATCH_SIZE,
) -> transforms.Compose:
    """Build dedicated DINOv2 transform resizing 640x360 -> 448x252 (exact 16:9, /14)."""
    validate_dinov2_dimensions(width=width, height=height, patch_size=patch_size)
    return transforms.Compose(
        [
            # torchvision Resize expects (H, W).
            transforms.Resize((height, width), interpolation=InterpolationMode.BICUBIC, antialias=True),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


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


def _match_pairs(
    day_dir: Path | str,
    fake_dir: Path | str,
    max_samples: int | None = None,
) -> list[tuple[str, Path, Path]]:
    day_idx = _index_images(day_dir)
    fake_idx = _index_images(fake_dir)
    common = sorted(set(day_idx.keys()).intersection(fake_idx.keys()))
    if not common:
        raise ValueError(f"No matching image stems found between {day_dir} and {fake_dir}.")
    if max_samples is not None and max_samples > 0:
        common = common[:max_samples]
    return [(stem, day_idx[stem], fake_idx[stem]) for stem in common]


class DINOv2GeometricScorer:
    """Compute patch-level geometric preservation score (S_geom) using DINOv2."""

    def __init__(
        self,
        model_name: str = "dinov2_vits14",
        width: int = DINOV2_WIDTH,
        height: int = DINOV2_HEIGHT,
        patch_size: int = DINOV2_PATCH_SIZE,
        device_str: str | None = None,
        model: nn.Module | None = None,
    ) -> None:
        self.grid_w, self.grid_h = validate_dinov2_dimensions(width=width, height=height, patch_size=patch_size)
        self.width = int(width)
        self.height = int(height)
        self.patch_size = int(patch_size)
        self.expected_num_patches = self.grid_w * self.grid_h
        self.model_name = model_name
        self.transform = build_dinov2_transform(width=self.width, height=self.height, patch_size=self.patch_size)

        if device_str is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device_str)

        if model is not None:
            self.model = model.to(self.device).eval()
        else:
            self.model = self._load_dinov2_model(model_name).to(self.device).eval()

    @staticmethod
    def _load_dinov2_model(model_name: str) -> nn.Module:
        try:
            return torch.hub.load("facebookresearch/dinov2", model_name, pretrained=True)
        except Exception as hub_err:
            import timm

            timm_map = {
                "dinov2_vits14": "vit_small_patch14_dinov2.lvd142m",
                "dinov2_vitb14": "vit_base_patch14_dinov2.lvd142m",
                "dinov2_vitl14": "vit_large_patch14_dinov2.lvd142m",
            }
            if model_name not in timm_map:
                raise RuntimeError(f"Failed to load DINOv2 model '{model_name}': {hub_err}") from hub_err
            return timm.create_model(timm_map[model_name], pretrained=True, dynamic_img_size=True)

    @torch.no_grad()
    def extract_patch_tokens(self, batch_tensor: torch.Tensor) -> torch.Tensor:
        """Extract L2-normalized patch tokens of shape (B, 576, D) from (B, 3, 252, 448)."""
        if batch_tensor.ndim != 4 or batch_tensor.shape[2:] != (self.height, self.width):
            raise ValueError(
                f"Expected DINOv2 input shape (B, 3, {self.height}, {self.width}), "
                f"got {tuple(batch_tensor.shape)}."
            )

        x = batch_tensor.to(self.device)
        if hasattr(self.model, "forward_features"):
            out = self.model.forward_features(x)
        else:
            out = self.model(x)

        if isinstance(out, Mapping) and "x_norm_patchtokens" in out:
            tokens = out["x_norm_patchtokens"]
        elif isinstance(out, torch.Tensor) and out.ndim == 3:
            if out.shape[1] == self.expected_num_patches:
                tokens = out
            elif out.shape[1] > self.expected_num_patches:
                # Strip prefix tokens (CLS / register tokens).
                tokens = out[:, -self.expected_num_patches :, :]
            else:
                raise ValueError(
                    f"Expected at least {self.expected_num_patches} patch tokens, got shape {tuple(out.shape)}."
                )
        else:
            raise TypeError(f"Unsupported DINOv2 forward output type: {type(out).__name__}")

        if tokens.shape[1] != self.expected_num_patches:
            raise ValueError(
                f"Expected {self.expected_num_patches} patch tokens, got {tokens.shape[1]}."
            )
        return F.normalize(tokens.float(), p=2, dim=-1, eps=1e-7)

    @torch.no_grad()
    def score_pairs(
        self,
        day_paths: Sequence[Path],
        fake_paths: Sequence[Path],
        batch_size: int = 16,
        show_progress: bool = True,
    ) -> np.ndarray:
        """Return mean cosine similarity over 576 patch tokens for each (day, fake_night) pair."""
        if len(day_paths) != len(fake_paths):
            raise ValueError(f"Mismatched pair counts: day={len(day_paths)}, fake={len(fake_paths)}")
        if not day_paths:
            return np.empty((0,), dtype=np.float32)

        scores: list[float] = []
        indices = range(0, len(day_paths), batch_size)
        iterator = tqdm(indices, desc="DINOv2 S_geom", unit="batch") if show_progress else indices

        for start in iterator:
            d_batch: list[torch.Tensor] = []
            f_batch: list[torch.Tensor] = []
            for d_path, f_path in zip(day_paths[start : start + batch_size], fake_paths[start : start + batch_size]):
                with Image.open(d_path) as d_im, Image.open(f_path) as f_im:
                    d_batch.append(self.transform(d_im.convert("RGB")))
                    f_batch.append(self.transform(f_im.convert("RGB")))

            t_day = self.extract_patch_tokens(torch.stack(d_batch, dim=0))
            t_fake = self.extract_patch_tokens(torch.stack(f_batch, dim=0))
            sim = (t_day * t_fake).sum(dim=-1).mean(dim=-1)
            scores.extend(float(v) for v in sim.detach().cpu().tolist())

        return np.asarray(scores, dtype=np.float32)


class OpenCLIPNightScorer:
    """Compute zero-shot nocturnal realism score (S_night) using OpenCLIP."""

    def __init__(
        self,
        model_name: str = "ViT-B-32",
        pretrained: str = "laion2b_s34b_b79k",
        night_prompts: Sequence[str] = DEFAULT_NIGHT_PROMPTS,
        day_prompts: Sequence[str] = DEFAULT_DAY_PROMPTS,
        device_str: str | None = None,
        model: nn.Module | None = None,
        preprocess: Any = None,
        tokenizer: Any = None,
    ) -> None:
        if not night_prompts or not day_prompts:
            raise ValueError("Both night_prompts and day_prompts must be non-empty.")

        if device_str is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device_str)

        if model is None or preprocess is None or tokenizer is None:
            import open_clip

            loaded_model, _, loaded_preprocess = open_clip.create_model_and_transforms(
                model_name, pretrained=pretrained
            )
            loaded_tokenizer = open_clip.get_tokenizer(model_name)
            model = loaded_model if model is None else model
            preprocess = loaded_preprocess if preprocess is None else preprocess
            tokenizer = loaded_tokenizer if tokenizer is None else tokenizer

        self.model = model.to(self.device).eval()
        self.preprocess = preprocess
        self.tokenizer = tokenizer
        self.night_prompts = list(night_prompts)
        self.day_prompts = list(day_prompts)

        self.night_text_feat = self._encode_mean_text(self.night_prompts)
        self.day_text_feat = self._encode_mean_text(self.day_prompts)

    @torch.no_grad()
    def _encode_mean_text(self, prompts: Sequence[str]) -> torch.Tensor:
        tokens = self.tokenizer(list(prompts)).to(self.device)
        feats = self.model.encode_text(tokens).float()
        feats = F.normalize(feats, p=2, dim=-1, eps=1e-7)
        mean_feat = feats.mean(dim=0, keepdim=True)
        return F.normalize(mean_feat, p=2, dim=-1, eps=1e-7)

    @torch.no_grad()
    def score_images(
        self,
        image_paths: Sequence[Path],
        batch_size: int = 32,
        show_progress: bool = True,
    ) -> np.ndarray:
        """Return cos(img, night_prompt) - cos(img, day_prompt) for each image."""
        if not image_paths:
            return np.empty((0,), dtype=np.float32)

        scores: list[float] = []
        indices = range(0, len(image_paths), batch_size)
        iterator = tqdm(indices, desc="OpenCLIP S_night", unit="batch") if show_progress else indices

        for start in iterator:
            imgs: list[torch.Tensor] = []
            for path in image_paths[start : start + batch_size]:
                with Image.open(path) as im:
                    imgs.append(self.preprocess(im.convert("RGB")))
            batch = torch.stack(imgs, dim=0).to(self.device)
            feats = F.normalize(self.model.encode_image(batch).float(), p=2, dim=-1, eps=1e-7)
            sim_night = (feats * self.night_text_feat).sum(dim=-1)
            sim_day = (feats * self.day_text_feat).sum(dim=-1)
            diff = sim_night - sim_day
            scores.extend(float(v) for v in diff.detach().cpu().tolist())

        return np.asarray(scores, dtype=np.float32)


def calibrate_thresholds(
    s_geom_fake: np.ndarray,
    s_night_fake: np.ndarray,
    keep_quantile_geom: float = 0.25,
    keep_quantile_night: float = 0.25,
    s_night_real_ref: np.ndarray | None = None,
    night_threshold_mode: str = "fake_quantile",
    ref_quantile: float = 0.10,
    tau_geom_override: float | None = None,
    tau_night_override: float | None = None,
) -> dict[str, Any]:
    """Calibrate (tau_geom, tau_night) thresholds from fake and optional night_train scores."""
    tau_geom = (
        float(tau_geom_override)
        if tau_geom_override is not None
        else float(np.quantile(s_geom_fake, keep_quantile_geom))
    )

    if tau_night_override is not None:
        tau_night = float(tau_night_override)
    elif night_threshold_mode == "real_ref_quantile" and s_night_real_ref is not None and len(s_night_real_ref) > 0:
        tau_night = float(np.quantile(s_night_real_ref, ref_quantile))
    elif night_threshold_mode == "fake_quantile":
        tau_night = float(np.quantile(s_night_fake, keep_quantile_night))
    else:
        raise ValueError(
            f"Invalid night_threshold_mode='{night_threshold_mode}' "
            "(expected 'fake_quantile' or 'real_ref_quantile' with non-empty reference scores)."
        )

    info: dict[str, Any] = {
        "tau_geom": tau_geom,
        "tau_night": tau_night,
        "keep_quantile_geom": float(keep_quantile_geom),
        "keep_quantile_night": float(keep_quantile_night),
        "night_threshold_mode": night_threshold_mode,
        "s_geom_stats": {
            "mean": float(np.mean(s_geom_fake)),
            "std": float(np.std(s_geom_fake)),
            "min": float(np.min(s_geom_fake)),
            "max": float(np.max(s_geom_fake)),
        },
        "s_night_stats": {
            "mean": float(np.mean(s_night_fake)),
            "std": float(np.std(s_night_fake)),
            "min": float(np.min(s_night_fake)),
            "max": float(np.max(s_night_fake)),
        },
    }
    if s_night_real_ref is not None and len(s_night_real_ref) > 0:
        info["night_train_ref_stats"] = {
            "count": int(len(s_night_real_ref)),
            "mean": float(np.mean(s_night_real_ref)),
            "std": float(np.std(s_night_real_ref)),
            "q10": float(np.quantile(s_night_real_ref, 0.10)),
            "q50": float(np.quantile(s_night_real_ref, 0.50)),
            "q90": float(np.quantile(s_night_real_ref, 0.90)),
        }
    return info


def classify_quadrants(
    s_geom: Sequence[float] | np.ndarray,
    s_night: Sequence[float] | np.ndarray,
    tau_geom: float,
    tau_night: float,
) -> list[str]:
    """Assign each (S_geom, S_night) point to one of the 4 quality quadrants."""
    quadrants: list[str] = []
    for g, n in zip(s_geom, s_night):
        geom_ok = float(g) >= tau_geom
        night_ok = float(n) >= tau_night
        if geom_ok and night_ok:
            quadrants.append("kept")
        elif geom_ok and not night_ok:
            quadrants.append("reject_night")
        elif not geom_ok and night_ok:
            quadrants.append("reject_geom")
        else:
            quadrants.append("reject_both")
    return quadrants


def _link_or_copy(src: Path, dst: Path, use_symlink: bool) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if use_symlink:
        try:
            os.symlink(src.resolve(), dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def export_filtered_dataset(
    df: pd.DataFrame,
    output_dir: Path | str,
    labels_dir: Path | str | None = None,
    use_symlink: bool = False,
) -> dict[str, Any]:
    """Copy or symlink kept fake_night images and matching YOLO labels."""
    out_root = Path(output_dir)
    img_out_dir = out_root / "images"
    img_out_dir.mkdir(parents=True, exist_ok=True)
    lbl_out_dir = out_root / "labels" if labels_dir is not None else None
    if lbl_out_dir is not None:
        lbl_out_dir.mkdir(parents=True, exist_ok=True)

    lbl_in_dir = Path(labels_dir) if labels_dir is not None else None
    kept_df = df[df["kept"]].copy()
    copied_images = 0
    copied_labels = 0

    for row in kept_df.itertuples(index=False):
        src_img = Path(row.fake_path)
        dst_img = img_out_dir / src_img.name
        _link_or_copy(src_img, dst_img, use_symlink=use_symlink)
        copied_images += 1

        if lbl_in_dir is not None and lbl_out_dir is not None:
            src_lbl = lbl_in_dir / f"{row.image_id}.txt"
            if not src_lbl.is_file():
                raise FileNotFoundError(
                    f"Missing YOLO label for kept image '{row.image_id}': {src_lbl}"
                )
            dst_lbl = lbl_out_dir / src_lbl.name
            _link_or_copy(src_lbl, dst_lbl, use_symlink=use_symlink)
            copied_labels += 1

    return {
        "output_dir": str(out_root),
        "images_dir": str(img_out_dir),
        "labels_dir": str(lbl_out_dir) if lbl_out_dir is not None else None,
        "copied_images": copied_images,
        "copied_labels": copied_labels,
        "use_symlink": bool(use_symlink),
    }


def run_quality_filter(
    config: Mapping[str, Any],
    day_dir: Path | str,
    fake_dir: Path | str,
    output_dir: Path | str,
    labels_dir: Path | str | None = None,
    night_ref_dir: Path | str | None = None,
    scores_csv: Path | str | None = Path("results/quality_scores.csv"),
    summary_json: Path | str | None = Path("results/quality_filter_summary.json"),
    keep_quantile_geom: float | None = None,
    keep_quantile_night: float | None = None,
    night_threshold_mode: str = "fake_quantile",
    ref_quantile: float = 0.10,
    tau_geom_override: float | None = None,
    tau_night_override: float | None = None,
    batch_size: int = 16,
    device_str: str | None = None,
    max_samples: int | None = None,
    use_symlink: bool = False,
    dino_scorer: DINOv2GeometricScorer | None = None,
    clip_scorer: OpenCLIPNightScorer | None = None,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Run full 2D quality scoring, threshold calibration, CSV/JSON export, and filtering."""
    mining_cfg = config.get("mining", {})
    q_geom = float(mining_cfg.get("keep_quantile_geom", 0.25) if keep_quantile_geom is None else keep_quantile_geom)
    q_night = float(mining_cfg.get("keep_quantile_night", 0.25) if keep_quantile_night is None else keep_quantile_night)

    pairs = _match_pairs(day_dir=day_dir, fake_dir=fake_dir, max_samples=max_samples)
    stems = [p[0] for p in pairs]
    day_paths = [p[1] for p in pairs]
    fake_paths = [p[2] for p in pairs]

    if dino_scorer is None:
        dino_scorer = DINOv2GeometricScorer(
            model_name=str(mining_cfg.get("dinov2_model", "dinov2_vits14")),
            width=int(mining_cfg.get("dinov2_input_width", DINOV2_WIDTH)),
            height=int(mining_cfg.get("dinov2_input_height", DINOV2_HEIGHT)),
            patch_size=int(mining_cfg.get("dinov2_patch_size", DINOV2_PATCH_SIZE)),
            device_str=device_str,
        )
    if clip_scorer is None:
        clip_scorer = OpenCLIPNightScorer(
            model_name=str(mining_cfg.get("openclip_model", "ViT-B-32")),
            pretrained=str(mining_cfg.get("openclip_pretrained", "laion2b_s34b_b79k")),
            night_prompts=mining_cfg.get("night_prompts", DEFAULT_NIGHT_PROMPTS),
            day_prompts=mining_cfg.get("day_prompts", DEFAULT_DAY_PROMPTS),
            device_str=device_str,
        )

    s_geom = dino_scorer.score_pairs(day_paths, fake_paths, batch_size=batch_size, show_progress=show_progress)
    s_night = clip_scorer.score_images(fake_paths, batch_size=batch_size * 2, show_progress=show_progress)

    s_night_ref: np.ndarray | None = None
    if night_ref_dir is not None:
        ref_paths = list(_index_images(night_ref_dir, max_samples=max_samples).values())
        if ref_paths:
            s_night_ref = clip_scorer.score_images(ref_paths, batch_size=batch_size * 2, show_progress=show_progress)

    calibration = calibrate_thresholds(
        s_geom_fake=s_geom,
        s_night_fake=s_night,
        keep_quantile_geom=q_geom,
        keep_quantile_night=q_night,
        s_night_real_ref=s_night_ref,
        night_threshold_mode=night_threshold_mode,
        ref_quantile=ref_quantile,
        tau_geom_override=tau_geom_override,
        tau_night_override=tau_night_override,
    )
    tau_geom = calibration["tau_geom"]
    tau_night = calibration["tau_night"]
    quadrants = classify_quadrants(s_geom, s_night, tau_geom=tau_geom, tau_night=tau_night)

    df = pd.DataFrame(
        {
            "image_id": stems,
            "filename": [p.name for p in fake_paths],
            "day_path": [str(p) for p in day_paths],
            "fake_path": [str(p) for p in fake_paths],
            "s_geom": s_geom.astype(float),
            "s_night": s_night.astype(float),
            "quadrant": quadrants,
            "kept": [q == "kept" for q in quadrants],
        }
    )

    if scores_csv is not None:
        csv_path = Path(scores_csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(csv_path, index=False, encoding="utf-8")

    export_info = export_filtered_dataset(
        df=df,
        output_dir=output_dir,
        labels_dir=labels_dir,
        use_symlink=use_symlink,
    )

    quad_counts = Counter(quadrants)
    total = len(df)
    summary: dict[str, Any] = {
        "total_images": total,
        "kept_images": int(quad_counts.get("kept", 0)),
        "kept_ratio": float(quad_counts.get("kept", 0) / max(1, total)),
        "quadrant_counts": {
            "kept": int(quad_counts.get("kept", 0)),
            "reject_night": int(quad_counts.get("reject_night", 0)),
            "reject_geom": int(quad_counts.get("reject_geom", 0)),
            "reject_both": int(quad_counts.get("reject_both", 0)),
        },
        "dinov2_input_size": [dino_scorer.width, dino_scorer.height],
        "dinov2_num_patches": dino_scorer.expected_num_patches,
        "calibration": calibration,
        "export": export_info,
        "scores_csv": str(scores_csv) if scores_csv is not None else None,
    }

    if summary_json is not None:
        json_path = Path(summary_json)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="2D quality filter (DINOv2 448x252 + OpenCLIP zero-shot).")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--day-dir", type=Path, default=None, help="Source day_train images directory.")
    parser.add_argument("--fake-dir", type=Path, default=None, help="CUT fake_night images directory.")
    parser.add_argument("--labels-dir", type=Path, default=None, help="YOLO labels dir (default: labels/day_train).")
    parser.add_argument("--night-ref-dir", type=Path, default=None, help="Optional night_train dir for calibration.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output fake_night_filtered directory.")
    parser.add_argument("--scores-csv", type=Path, default=Path("results/quality_scores.csv"))
    parser.add_argument("--summary-json", type=Path, default=Path("results/quality_filter_summary.json"))
    parser.add_argument("--keep-quantile-geom", type=float, default=None)
    parser.add_argument("--keep-quantile-night", type=float, default=None)
    parser.add_argument("--tau-geom", type=float, default=None)
    parser.add_argument("--tau-night", type=float, default=None)
    parser.add_argument(
        "--night-threshold-mode",
        type=str,
        default="fake_quantile",
        choices=["fake_quantile", "real_ref_quantile"],
    )
    parser.add_argument("--ref-quantile", type=float, default=0.10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--symlink", action="store_true", help="Use symlinks instead of copying (fallback: copy).")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    config = load_config(args.config)
    paths_cfg = config.get("paths", {})
    processed_root = Path(paths_cfg.get("processed_root", "data/bdd100k_processed"))

    day_dir = args.day_dir if args.day_dir is not None else processed_root / "images" / "day_train"
    fake_dir = args.fake_dir if args.fake_dir is not None else Path(paths_cfg.get("fake_night_dir", "data/fake_night"))
    labels_dir = args.labels_dir if args.labels_dir is not None else processed_root / "labels" / "day_train"
    output_dir = (
        args.output_dir
        if args.output_dir is not None
        else Path(paths_cfg.get("fake_night_filtered_dir", "data/fake_night_filtered"))
    )

    summary = run_quality_filter(
        config=config,
        day_dir=day_dir,
        fake_dir=fake_dir,
        output_dir=output_dir,
        labels_dir=labels_dir,
        night_ref_dir=args.night_ref_dir,
        scores_csv=args.scores_csv,
        summary_json=args.summary_json,
        keep_quantile_geom=args.keep_quantile_geom,
        keep_quantile_night=args.keep_quantile_night,
        night_threshold_mode=args.night_threshold_mode,
        ref_quantile=args.ref_quantile,
        tau_geom_override=args.tau_geom,
        tau_night_override=args.tau_night,
        batch_size=args.batch_size,
        device_str=args.device,
        max_samples=args.max_samples,
        use_symlink=args.symlink,
    )
    print(
        f"2D filter complete: kept {summary['kept_images']}/{summary['total_images']} "
        f"({summary['kept_ratio'] * 100:.1f}%) | "
        f"tau_geom={summary['calibration']['tau_geom']:.4f}, "
        f"tau_night={summary['calibration']['tau_night']:.4f}"
    )
    print(f"Quadrants: {summary['quadrant_counts']}")


if __name__ == "__main__":
    main()
