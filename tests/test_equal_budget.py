"""Tests for J5: equal gradient-step budget, locked HSV params, Exp 2 aug, and eval aggregation."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from src.data.prepare_bdd100k import ADAS_CLASSES, load_config
from src.detection.classical_night_aug import (
    apply_classical_night_aug,
    generate_classical_night_dataset,
)
from src.detection.evaluate_night import (
    aggregate_seed_metrics,
    build_night_test_yaml,
    render_comparative_overlay,
)
from src.detection.train_ablation import (
    REGIMES,
    compute_equal_budget_epochs,
    extract_photometric_hparams,
    run_ablation,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"


def test_compute_equal_budget_epochs_four_regimes() -> None:
    batch_size = 16
    target_steps = 9375
    dataset_sizes = {
        "exp1_day_only": 3000,
        "exp2_classical_aug": 3000,
        "exp3_cut_raw": 6000,
        "exp4_cut_filtered": 4800,
    }
    expected = {
        "exp1_day_only": (50, 9400),
        "exp2_classical_aug": (50, 9400),
        "exp3_cut_raw": (25, 9375),
        "exp4_cut_filtered": (31, 9300),
    }

    for regime, num_images in dataset_sizes.items():
        epochs = compute_equal_budget_epochs(num_images=num_images, batch_size=batch_size, target_steps=target_steps)
        actual_steps = math.ceil(num_images / batch_size) * epochs
        exp_epochs, exp_steps = expected[regime]
        assert epochs == exp_epochs
        assert actual_steps == exp_steps
        assert abs(actual_steps - target_steps) / target_steps < 0.01

    with pytest.raises(ValueError):
        compute_equal_budget_epochs(0, 16, 9375)
    with pytest.raises(ValueError):
        compute_equal_budget_epochs(3000, 0, 9375)
    with pytest.raises(ValueError):
        compute_equal_budget_epochs(3000, 16, 0)


def test_train_ablation_dry_run_manifest_and_identical_hsv(tmp_path: Path) -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    expected_hsv = extract_photometric_hparams(cfg)
    assert expected_hsv == {"hsv_h": 0.015, "hsv_s": 0.7, "hsv_v": 0.4}

    manifest_path = tmp_path / "results" / "ablation_manifest.json"
    out_dir = tmp_path / "runs" / "ablation"

    manifest = run_ablation(
        config=cfg,
        processed_root=tmp_path / "nonexistent_bdd",
        fake_night_dir=tmp_path / "nonexistent_fake",
        fake_night_filtered_dir=tmp_path / "nonexistent_fake_filt",
        classical_aug_dir=tmp_path / "nonexistent_aug",
        output_dir=out_dir,
        manifest_path=manifest_path,
        dry_run=True,
    )

    assert manifest_path.is_file()
    loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert loaded["dry_run"] is True
    assert len(loaded["runs"]) == len(REGIMES) * len(cfg["detection"]["seeds"])

    # Every regime YAML exists and every run locks the exact same HSV params & equal step budget.
    for regime in REGIMES:
        assert Path(loaded["regime_yamls"][regime]).is_file()

    target = loaded["target_steps"]
    for run in loaded["runs"]:
        assert run["status"] == "dry_run"
        assert run["ultralytics_photometric"] == expected_hsv
        assert run["actual_gradient_steps"] == run["steps_per_epoch"] * run["epochs"]
        assert abs(run["actual_gradient_steps"] - target) / target < 0.02
        for field in ("regime", "num_images", "batch_size", "epochs", "actual_gradient_steps", "seed"):
            assert field in run

    assert manifest["ultralytics_photometric"] == expected_hsv


def test_classical_night_aug_preserves_640x360_and_labels(tmp_path: Path) -> None:
    day_arr = np.full((360, 640, 3), (175, 190, 210), dtype=np.uint8)
    aug_arr = apply_classical_night_aug(day_arr, seed=42)
    assert aug_arr.shape == (360, 640, 3)
    assert aug_arr.dtype == np.uint8
    assert aug_arr.mean() < day_arr.mean()

    day_imgs = tmp_path / "day" / "images"
    day_lbls = tmp_path / "day" / "labels"
    day_imgs.mkdir(parents=True, exist_ok=True)
    day_lbls.mkdir(parents=True, exist_ok=True)

    sample_label = "0 0.500000 0.500000 0.250000 0.300000\n1 0.200000 0.600000 0.100000 0.250000\n"
    expected_names = []
    for i in range(4):
        name = f"day_{i:02d}.jpg"
        expected_names.append(name)
        Image.fromarray(day_arr, mode="RGB").save(day_imgs / name, format="JPEG", quality=92)
        (day_lbls / f"day_{i:02d}.txt").write_text(sample_label, encoding="utf-8")

    out_dir = tmp_path / "exp2_aug"
    summary = generate_classical_night_dataset(
        day_images_dir=day_imgs,
        day_labels_dir=day_lbls,
        output_dir=out_dir,
        night_prob=1.0,
        seed=42,
        show_progress=False,
    )
    assert summary["total_images"] == 4
    assert summary["augmented_images"] == 4
    assert sorted(p.name for p in (out_dir / "images").iterdir()) == sorted(expected_names)

    for i in range(4):
        with Image.open(out_dir / "images" / f"day_{i:02d}.jpg") as im:
            assert im.size == (640, 360)
        lbl_text = (out_dir / "labels" / f"day_{i:02d}.txt").read_text(encoding="utf-8")
        assert lbl_text == sample_label


def test_evaluate_night_aggregation_and_overlays(tmp_path: Path) -> None:
    def _cls_map(base: float) -> dict[str, float]:
        return {name: base + idx * 0.01 for idx, name in enumerate(ADAS_CLASSES)}

    runs = [
        {"regime": "exp1_day_only", "seed": 42, "map50": 0.20, "map50_95": 0.10, "precision": 0.30, "recall": 0.25, "per_class_map50": _cls_map(0.15), "per_class_map50_95": _cls_map(0.08)},
        {"regime": "exp1_day_only", "seed": 123, "map50": 0.24, "map50_95": 0.12, "precision": 0.34, "recall": 0.27, "per_class_map50": _cls_map(0.19), "per_class_map50_95": _cls_map(0.10)},
        {"regime": "exp4_cut_filtered", "seed": 42, "map50": 0.38, "map50_95": 0.21, "precision": 0.48, "recall": 0.41, "per_class_map50": _cls_map(0.32), "per_class_map50_95": _cls_map(0.18)},
    ]

    summary, df = aggregate_seed_metrics(runs, classes=ADAS_CLASSES)
    assert len(df) == 2
    assert summary["exp1_day_only"]["global"]["map50"]["mean"] == pytest.approx(0.22, abs=1e-5)
    assert summary["exp1_day_only"]["global"]["map50"]["std"] == pytest.approx(np.std([0.20, 0.24], ddof=1), abs=1e-5)
    assert "±" in summary["exp1_day_only"]["global"]["map50"]["formatted"]
    assert set(summary["exp4_cut_filtered"]["per_class_map50"].keys()) == set(ADAS_CLASSES)

    img_path = tmp_path / "night_sample.jpg"
    Image.new("RGB", (640, 360), color=(20, 24, 34)).save(img_path)
    overlay_path = render_comparative_overlay(
        image_path=img_path,
        detections_by_regime={
            "exp1_day_only": [{"xyxy": [100, 120, 220, 240], "cls_id": 0, "conf": 0.51}],
            "exp2_classical_aug": [{"xyxy": [100, 120, 220, 240], "cls_id": 0, "conf": 0.63}],
            "exp4_cut_filtered": [
                {"xyxy": [100, 120, 220, 240], "cls_id": 0, "conf": 0.84},
                {"xyxy": [320, 140, 360, 260], "cls_id": 1, "conf": 0.72},
            ],
        },
        output_path=tmp_path / "compare.png",
        classes=ADAS_CLASSES,
    )
    assert overlay_path.is_file()
    with Image.open(overlay_path) as im:
        assert im.width == 640 * 3
        assert im.height == 360 + 28


def test_build_night_test_yaml_includes_required_ultralytics_keys(tmp_path: Path) -> None:
    import yaml

    yaml_path = build_night_test_yaml(
        processed_root=tmp_path / "bdd",
        classes=ADAS_CLASSES,
        output_path=tmp_path / "night_test_eval.yaml",
    )
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    for key in ("train", "val", "test", "names"):
        assert key in data
    assert data["train"] == data["val"] == data["test"]
    assert data["test"].endswith("images/night_test")
