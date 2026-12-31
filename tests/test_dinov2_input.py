"""Tests for J4: DINOv2 448x252 constraint, OpenCLIP scorer, 2D filter, and plots."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

from src.data.prepare_bdd100k import load_config
from src.mining.plot_2d_filter import plot_2d_scatter, plot_kept_vs_rejected_grid
from src.mining.quality_filter import (
    DINOV2_HEIGHT,
    DINOV2_NUM_PATCHES,
    DINOV2_PATCH_SIZE,
    DINOV2_VITS14_DIM,
    DINOV2_WIDTH,
    DINOv2GeometricScorer,
    OpenCLIPNightScorer,
    build_dinov2_transform,
    run_quality_filter,
    validate_dinov2_dimensions,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"


class _MockDINOv2ViTS14(nn.Module):
    """Lightweight offline DINOv2 ViT-S/14 mock returning (B, 576, 384) patch tokens."""

    def __init__(self, patch_size: int = 14, embed_dim: int = 384) -> None:
        super().__init__()
        self.proj = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size, bias=False)
        with torch.no_grad():
            torch.manual_seed(0)
            nn.init.normal_(self.proj.weight, std=0.1)
        self.eval()

    def forward_features(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        # (B, 384, H/14, W/14) -> (B, 576, 384)
        tokens = self.proj(x).flatten(2).transpose(1, 2)
        return {"x_norm_patchtokens": F.normalize(tokens, p=2, dim=-1)}


class _DeterministicGeomDINOv2Mock(nn.Module):
    """Mock returning lighting-invariant centered patch polarity for quadrant testing."""

    def __init__(self, patch_size: int = 14, embed_dim: int = 384) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.eval()

    def forward_features(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        gray = x.mean(dim=1, keepdim=True)
        centered = gray - gray.mean(dim=(2, 3), keepdim=True)
        pooled = F.avg_pool2d(centered, kernel_size=self.patch_size, stride=self.patch_size)  # (B, 1, 18, 32)
        flat = pooled.flatten(2).transpose(1, 2)  # (B, 576, 1)
        tokens = torch.zeros(x.shape[0], flat.shape[1], self.embed_dim, device=x.device, dtype=torch.float32)
        tokens[:, :, 0] = flat.squeeze(-1)
        return {"x_norm_patchtokens": F.normalize(tokens, p=2, dim=-1, eps=1e-7)}


def _save_checkerboard_image(
    path: Path,
    base_rgb: tuple[int, int, int],
    phase: int = 0,
    delta: int = 15,
    size: tuple[int, int] = (640, 360),
) -> None:
    """Save a 32x18 checkerboard image aligned to the DINOv2 448x252 patch grid."""
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = size
    cell_w, cell_h = w // 32, h // 18
    yy, xx = np.indices((h, w))
    mask = (((xx // cell_w) + (yy // cell_h) + phase) % 2 == 0).astype(np.int16)
    sign = mask * 2 - 1  # +1 / -1
    arr = np.empty((h, w, 3), dtype=np.uint8)
    for c in range(3):
        arr[:, :, c] = np.clip(int(base_rgb[c]) + sign * delta, 0, 255).astype(np.uint8)
    Image.fromarray(arr, mode="RGB").save(path, format="JPEG", quality=95)


class _MockCLIP(nn.Module):
    """Lightweight offline CLIP mock aligning dark images with night prompt & bright with day."""

    def __init__(self) -> None:
        super().__init__()
        self.eval()

    def encode_text(self, tokens: torch.Tensor) -> torch.Tensor:
        # tokens is shape (N, 1): 1 = night prompt, 0 = day prompt
        out = torch.zeros(tokens.shape[0], 2, device=tokens.device, dtype=torch.float32)
        for i, val in enumerate(tokens[:, 0].tolist()):
            if val == 1:
                out[i] = torch.tensor([1.0, 0.0])  # night axis
            else:
                out[i] = torch.tensor([0.0, 1.0])  # day axis
        return out

    def encode_image(self, batch: torch.Tensor) -> torch.Tensor:
        # Mean luminance in [0, 1]: dark -> night vector, bright -> day vector
        lum = batch.mean(dim=(1, 2, 3)).clamp(0.0, 1.0)
        night_score = 1.0 - lum
        day_score = lum
        return torch.stack([night_score, day_score], dim=-1)


def _mock_clip_tokenizer(prompts: list[str]) -> torch.Tensor:
    vals = [1 if "night" in p.lower() else 0 for p in prompts]
    return torch.tensor(vals, dtype=torch.long).unsqueeze(1)


def _save_pattern_image(path: Path, base_rgb: tuple[int, int, int], shift: int = 0, size: tuple[int, int] = (640, 360)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((size[1], size[0], 3), base_rgb, dtype=np.uint8)
    # Place deterministic high-contrast geometry so DINOv2 patch similarity reacts to shifts.
    x1 = max(0, min(size[0] - 120, 100 + shift))
    arr[120:260, x1 : x1 + 120] = (255 - base_rgb[0], 210, 40)
    x2 = max(0, min(size[0] - 80, 420 - shift))
    arr[60:200, x2 : x2 + 80] = (40, 230, 255 - base_rgb[2])
    Image.fromarray(arr, mode="RGB").save(path, format="JPEG", quality=92)


def test_dinov2_transform_448x252_and_patch_tokens_shape(tmp_path: Path) -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    w = cfg["mining"]["dinov2_input_width"]
    h = cfg["mining"]["dinov2_input_height"]
    p = cfg["mining"]["dinov2_patch_size"]
    assert (w, h, p) == (DINOV2_WIDTH, DINOV2_HEIGHT, DINOV2_PATCH_SIZE)
    assert validate_dinov2_dimensions(w, h, p) == (32, 18)

    # Non-multiple of 14 and non-16:9 ratios must fail explicitly.
    with pytest.raises(ValueError, match="divisible by patch_size"):
        validate_dinov2_dimensions(640, 360, 14)
    with pytest.raises(ValueError, match="16:9"):
        validate_dinov2_dimensions(448, 448, 14)

    img_path = tmp_path / "src_640x360.jpg"
    shifted_path = tmp_path / "shifted_640x360.jpg"
    _save_pattern_image(img_path, (130, 170, 210), shift=0, size=(640, 360))
    _save_pattern_image(shifted_path, (130, 170, 210), shift=140, size=(640, 360))

    tf = build_dinov2_transform()
    with Image.open(img_path) as im:
        tensor = tf(im.convert("RGB"))
    assert tensor.shape == (3, DINOV2_HEIGHT, DINOV2_WIDTH)
    # On-disk image must remain untouched at 640x360.
    with Image.open(img_path) as im:
        assert im.size == (640, 360)

    scorer = DINOv2GeometricScorer(model=_MockDINOv2ViTS14(), device_str="cpu")
    batch = torch.stack([tensor, tensor], dim=0)
    tokens = scorer.extract_patch_tokens(batch)
    assert tokens.shape == (2, DINOV2_NUM_PATCHES, DINOV2_VITS14_DIM)
    assert torch.allclose(tokens.norm(p=2, dim=-1), torch.ones(2, DINOV2_NUM_PATCHES), atol=1e-5)

    # Wrong spatial size must raise ValueError.
    with pytest.raises(ValueError, match="Expected DINOv2 input shape"):
        scorer.extract_patch_tokens(torch.randn(1, 3, 360, 640))

    # Identical pairs score ~1.0 while geometrically distorted pairs score strictly lower.
    s_same = scorer.score_pairs([img_path], [img_path], show_progress=False)
    s_shift = scorer.score_pairs([img_path], [shifted_path], show_progress=False)
    assert s_same[0] == pytest.approx(1.0, abs=1e-5)
    assert s_shift[0] < s_same[0]


def test_openclip_night_scorer_offline_mock(tmp_path: Path) -> None:
    dark_path = tmp_path / "night.jpg"
    bright_path = tmp_path / "day.jpg"
    Image.new("RGB", (640, 360), color=(15, 20, 30)).save(dark_path)
    Image.new("RGB", (640, 360), color=(220, 225, 235)).save(bright_path)

    scorer = OpenCLIPNightScorer(
        model=_MockCLIP(),
        preprocess=transforms.ToTensor(),
        tokenizer=_mock_clip_tokenizer,
        device_str="cpu",
    )
    scores = scorer.score_images([dark_path, bright_path], show_progress=False)
    assert scores[0] > 0.5
    assert scores[1] < -0.5
    assert scores[0] > scores[1]


def test_2d_filtering_quadrants_preserves_filenames_and_labels(tmp_path: Path) -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    day_dir = tmp_path / "day_train"
    fake_dir = tmp_path / "fake_night"
    labels_dir = tmp_path / "labels"
    ref_dir = tmp_path / "night_train"
    out_dir = tmp_path / "fake_night_filtered"
    scores_csv = tmp_path / "results" / "quality_scores.csv"
    summary_json = tmp_path / "results" / "quality_filter_summary.json"
    labels_dir.mkdir(parents=True, exist_ok=True)
    ref_dir.mkdir(parents=True, exist_ok=True)

    # Create 8 images spanning all 4 quadrants:
    # (phase=0 & dark) -> kept         (S_geom ~ +1.0, S_night > 0)
    # (phase=0 & bright) -> reject_night (S_geom ~ +1.0, S_night < 0)
    # (phase=1 & dark) -> reject_geom  (S_geom ~ -1.0, S_night > 0)
    # (phase=1 & bright) -> reject_both (S_geom ~ -1.0, S_night < 0)
    specs = [
        ("kept_0", 0, (22, 26, 36)),
        ("kept_1", 0, (25, 28, 38)),
        ("kept_2", 0, (22, 24, 34)),
        ("kept_3", 0, (28, 30, 40)),
        ("rej_night_0", 0, (215, 220, 230)),
        ("rej_night_1", 0, (205, 210, 220)),
        ("rej_geom_0", 1, (22, 24, 34)),
        ("rej_both_0", 1, (220, 225, 235)),
    ]
    for stem, phase, fake_rgb in specs:
        _save_checkerboard_image(day_dir / f"{stem}.jpg", (150, 170, 190), phase=0, size=(640, 360))
        _save_checkerboard_image(fake_dir / f"{stem}.jpg", fake_rgb, phase=phase, size=(640, 360))
        (labels_dir / f"{stem}.txt").write_text("0 0.500000 0.500000 0.200000 0.200000\n", encoding="utf-8")

    # Reference real night_train images (never night_test).
    for i in range(3):
        Image.new("RGB", (640, 360), color=(20 + i * 5, 22, 32)).save(ref_dir / f"real_n_{i}.jpg")

    dino_scorer = DINOv2GeometricScorer(model=_DeterministicGeomDINOv2Mock(), device_str="cpu")
    clip_scorer = OpenCLIPNightScorer(
        model=_MockCLIP(),
        preprocess=transforms.ToTensor(),
        tokenizer=_mock_clip_tokenizer,
        device_str="cpu",
    )

    summary = run_quality_filter(
        config=cfg,
        day_dir=day_dir,
        fake_dir=fake_dir,
        output_dir=out_dir,
        labels_dir=labels_dir,
        night_ref_dir=ref_dir,
        scores_csv=scores_csv,
        summary_json=summary_json,
        tau_geom_override=0.0,
        tau_night_override=0.0,
        dino_scorer=dino_scorer,
        clip_scorer=clip_scorer,
        show_progress=False,
    )

    assert scores_csv.is_file()
    assert summary_json.is_file()
    df = pd.read_csv(scores_csv)
    assert len(df) == 8

    # All 4 quadrants must be populated cleanly.
    assert summary["quadrant_counts"] == {
        "kept": 4,
        "reject_night": 2,
        "reject_geom": 1,
        "reject_both": 1,
    }
    assert "night_train_ref_stats" in summary["calibration"]

    # Check exact filenames & YOLO labels preserved in fake_night_filtered, still 640x360.
    kept_imgs = sorted(p.name for p in (out_dir / "images").iterdir())
    kept_lbls = sorted(p.name for p in (out_dir / "labels").iterdir())
    assert kept_imgs == [f"kept_{i}.jpg" for i in range(4)]
    assert kept_lbls == [f"kept_{i}.txt" for i in range(4)]
    for name in kept_imgs:
        with Image.open(out_dir / "images" / name) as im:
            assert im.size == (640, 360)


def test_plot_2d_scatter_and_kept_vs_rejected_grid(tmp_path: Path) -> None:
    fake_dir = tmp_path / "fakes"
    rows = []
    specs = [
        ("k0", 0.96, 0.45, "kept", True, (20, 25, 35)),
        ("k1", 0.92, 0.35, "kept", True, (25, 28, 40)),
        ("rn0", 0.95, -0.25, "reject_night", False, (200, 205, 215)),
        ("rg0", 0.62, 0.40, "reject_geom", False, (22, 26, 36)),
        ("rb0", 0.55, -0.30, "reject_both", False, (215, 220, 230)),
    ]
    for stem, sg, sn, quad, kept, rgb in specs:
        p = fake_dir / f"{stem}.jpg"
        _save_pattern_image(p, rgb, size=(640, 360))
        rows.append(
            {
                "image_id": stem,
                "filename": p.name,
                "day_path": str(p),
                "fake_path": str(p),
                "s_geom": sg,
                "s_night": sn,
                "quadrant": quad,
                "kept": kept,
            }
        )
    df = pd.DataFrame(rows)

    scatter_path = plot_2d_scatter(
        df,
        tau_geom=0.85,
        tau_night=0.0,
        output_path=tmp_path / "scatter.png",
        ref_night_stats={"q50": 0.32},
    )
    grid_path = plot_kept_vs_rejected_grid(
        df,
        output_path=tmp_path / "grid.png",
        samples_per_group=2,
    )

    assert scatter_path.is_file()
    assert grid_path.is_file()
    with Image.open(scatter_path) as im:
        assert im.width > 400 and im.height > 300
    with Image.open(grid_path) as im:
        assert im.width > 400 and im.height > 300
