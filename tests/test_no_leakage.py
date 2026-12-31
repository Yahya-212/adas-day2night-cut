"""Tests for J1: BDD100K preparation, 640x360 resize, YOLO labels, and zero leakage."""

from __future__ import annotations

import json
import os
from pathlib import Path

from PIL import Image
import pytest

from src.data.prepare_bdd100k import (
    ADAS_CLASSES,
    SPLIT_NAMES,
    load_config,
    prepare_bdd100k,
    save_bbox_visualization_grid,
    verify_no_leakage,
    verify_processed_dataset_no_leakage,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"


def _make_dummy_image(path: Path, size: tuple[int, int] = (1280, 720), color: tuple[int, int, int] = (100, 140, 180)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, color=color)
    img.save(path, format="JPEG", quality=90)


def _sample_objects() -> list[dict]:
    """Mix all 6 ADAS classes (with both 'person' and 'pedestrian') plus out-of-scope labels."""
    return [
        {"category": "car", "box2d": {"x1": 100.0, "y1": 200.0, "x2": 300.0, "y2": 400.0}},
        {"category": "person", "box2d": {"x1": 400.0, "y1": 250.0, "x2": 480.0, "y2": 500.0}},
        {"category": "pedestrian", "box2d": {"x1": 500.0, "y1": 260.0, "x2": 560.0, "y2": 480.0}},
        {"category": "truck", "box2d": {"x1": 600.0, "y1": 180.0, "x2": 820.0, "y2": 460.0}},
        {"category": "bus", "box2d": {"x1": 840.0, "y1": 150.0, "x2": 1040.0, "y2": 450.0}},
        {"category": "traffic light", "box2d": {"x1": 200.0, "y1": 40.0, "x2": 240.0, "y2": 120.0}},
        {"category": "traffic sign", "box2d": {"x1": 1100.0, "y1": 80.0, "x2": 1200.0, "y2": 180.0}},
        # Out-of-scope categories that must be dropped
        {"category": "train", "box2d": {"x1": 10.0, "y1": 10.0, "x2": 100.0, "y2": 100.0}},
        {"category": "bike", "box2d": {"x1": 20.0, "y1": 20.0, "x2": 90.0, "y2": 90.0}},
        {"category": "rider", "box2d": {"x1": 30.0, "y1": 30.0, "x2": 80.0, "y2": 80.0}},
        # Non-box geometry that must be ignored
        {"category": "car", "poly2d": []},
        # Tiny box whose projected area at 640x360 is < 4.0 px^2
        {"category": "car", "box2d": {"x1": 10.0, "y1": 10.0, "x2": 12.0, "y2": 12.0}},
    ]


def _build_consolidated_bdd_dataset(root: Path, duplicate_id_in_val: bool = False) -> Path:
    train_img_dir = root / "images" / "100k" / "train"
    val_img_dir = root / "images" / "100k" / "val"
    labels_dir = root / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)

    train_records = []
    for i in range(4):
        name = f"tr_day_{i:02d}.jpg"
        _make_dummy_image(train_img_dir / name, color=(180, 180, 120))
        train_records.append({"name": name, "attributes": {"timeofday": "daytime"}, "labels": _sample_objects()})
    for i in range(4):
        name = f"tr_night_{i:02d}.jpg"
        _make_dummy_image(train_img_dir / name, color=(20, 25, 45))
        train_records.append({"name": name, "attributes": {"timeofday": "night"}, "labels": _sample_objects()})
    # Non-target timeofday values must be excluded
    for idx, tod in enumerate(("dawn/dusk", "undefined")):
        name = f"tr_other_{idx:02d}.jpg"
        _make_dummy_image(train_img_dir / name)
        train_records.append({"name": name, "attributes": {"timeofday": tod}, "labels": _sample_objects()})

    val_records = []
    for i in range(3):
        name = f"va_day_{i:02d}.jpg"
        _make_dummy_image(val_img_dir / name, color=(170, 190, 210))
        val_records.append({"name": name, "attributes": {"timeofday": "daytime"}, "labels": _sample_objects()})
    for i in range(3):
        name = "tr_night_00.jpg" if (duplicate_id_in_val and i == 0) else f"va_night_{i:02d}.jpg"
        _make_dummy_image(val_img_dir / name, color=(15, 20, 35))
        val_records.append({"name": name, "attributes": {"timeofday": "night"}, "labels": _sample_objects()})

    (labels_dir / "bdd100k_labels_images_train.json").write_text(
        json.dumps(train_records), encoding="utf-8"
    )
    (labels_dir / "bdd100k_labels_images_val.json").write_text(
        json.dumps(val_records), encoding="utf-8"
    )
    return root


def _build_per_image_kaggle_dataset(root: Path) -> Path:
    """Simulate Kaggle layout: bdd100k/bdd100k/images/100k + bdd100k_labels/bdd100k/labels/100k."""
    for source_split, specs in (
        ("train", [("k_tr_day_0", "daytime"), ("k_tr_day_1", "daytime"), ("k_tr_night_0", "night"), ("k_tr_night_1", "night")]),
        ("val", [("k_va_day_0", "daytime"), ("k_va_night_0", "night"), ("k_va_night_1", "night")]),
    ):
        img_dir = root / "bdd100k" / "bdd100k" / "images" / "100k" / source_split
        lbl_dir = root / "bdd100k_labels" / "bdd100k" / "labels" / "100k" / source_split
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for image_id, tod in specs:
            _make_dummy_image(img_dir / f"{image_id}.jpg")
            payload = {
                "name": image_id,  # BDD100K per-image JSON omits '.jpg'
                "attributes": {"timeofday": tod},
                "frames": [{"objects": _sample_objects()}],
            }
            (lbl_dir / f"{image_id}.json").write_text(json.dumps(payload), encoding="utf-8")
    return root


def test_prepare_bdd100k_consolidated_json_no_leakage_and_yolo_labels(tmp_path: Path) -> None:
    bdd_root = _build_consolidated_bdd_dataset(tmp_path / "bdd_raw")
    out_a = tmp_path / "processed_a"
    out_b = tmp_path / "processed_b"
    cfg = load_config(DEFAULT_CONFIG_PATH)

    manifest_a = prepare_bdd100k(cfg, bdd_root=bdd_root, output_dir=out_a, max_samples_override=3, show_progress=False)
    manifest_b = prepare_bdd100k(cfg, bdd_root=bdd_root, output_dir=out_b, max_samples_override=3, show_progress=False)

    # Zero leakage verified directly from disk + manifest
    split_ids = verify_processed_dataset_no_leakage(out_a, expected_splits=SPLIT_NAMES)
    assert set(split_ids.keys()) == set(SPLIT_NAMES)
    assert len(split_ids["day_train"]) == 3
    assert len(split_ids["night_train"]) == 3
    assert len(split_ids["day_val"]) == 3
    assert len(split_ids["night_test"]) == 3

    # Exact reproducibility with the same seed
    for split in SPLIT_NAMES:
        assert manifest_a["splits"][split]["image_ids"] == manifest_b["splits"][split]["image_ids"]

    # Non-target timeofday excluded
    all_ids = set().union(*split_ids.values())
    assert not any(img_id.startswith("tr_other_") for img_id in all_ids)

    # All resized images are strictly 640x360 and labels match exactly
    for split in SPLIT_NAMES:
        for img_path in (out_a / "images" / split).glob("*.jpg"):
            with Image.open(img_path) as im:
                assert im.size == (640, 360)

            lbl_path = out_a / "labels" / split / f"{img_path.stem}.txt"
            lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            # Expected: 7 kept boxes (car, person->1, pedestrian->1, truck, bus, traffic light, traffic sign)
            assert len(lines) == 7
            parsed = []
            for ln in lines:
                parts = ln.split()
                cls_id = int(parts[0])
                coords = [float(x) for x in parts[1:]]
                assert 0 <= cls_id < len(ADAS_CLASSES)
                assert all(0.0 <= c <= 1.0 for c in coords)
                parsed.append((cls_id, coords))

            # Verify 'car' box coordinates: x1=100, y1=200, x2=300, y2=400 on 1280x720
            car_cls, car_coords = parsed[0]
            assert car_cls == 0
            assert car_coords == pytest.approx(
                [200.0 / 1280.0, 300.0 / 720.0, 200.0 / 1280.0, 200.0 / 720.0],
                abs=1e-5,
            )
            # Both 'person' and 'pedestrian' map to class 1 ('pedestrian')
            assert parsed[1][0] == 1
            assert parsed[2][0] == 1
            # Remaining ADAS classes
            assert [p[0] for p in parsed[3:]] == [2, 3, 4, 5]

    assert (out_a / "yolo_base.yaml").is_file()


def test_prepare_bdd100k_per_image_json_kaggle_layout(tmp_path: Path) -> None:
    bdd_root = _build_per_image_kaggle_dataset(tmp_path / "kaggle_bdd")
    out_dir = tmp_path / "processed_kaggle"
    cfg = load_config(DEFAULT_CONFIG_PATH)

    prepare_bdd100k(cfg, bdd_root=bdd_root, output_dir=out_dir, show_progress=False)
    split_ids = verify_processed_dataset_no_leakage(out_dir, expected_splits=SPLIT_NAMES)

    assert len(split_ids["day_train"]) == 2
    assert len(split_ids["night_train"]) == 2
    assert len(split_ids["day_val"]) == 1
    assert len(split_ids["night_test"]) == 2

    for split in SPLIT_NAMES:
        for img_path in (out_dir / "images" / split).glob("*.jpg"):
            with Image.open(img_path) as im:
                assert im.size == (640, 360)


def test_verify_no_leakage_catches_overlap(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="night_train ∩ night_test"):
        verify_no_leakage(
            {
                "day_train": {"a", "b"},
                "night_train": {"c", "shared_1"},
                "day_val": {"d"},
                "night_test": {"e", "shared_1"},
            }
        )

    with pytest.raises(ValueError, match="day_train ∩ night_test"):
        verify_no_leakage(
            {
                "day_train": {"a", "leak_x"},
                "night_train": {"c"},
                "day_val": {"d"},
                "night_test": {"e", "leak_x"},
            }
        )

    # End-to-end check: duplicate image ID between train and val raises ValueError
    bdd_root = _build_consolidated_bdd_dataset(tmp_path / "bdd_leaked", duplicate_id_in_val=True)
    cfg = load_config(DEFAULT_CONFIG_PATH)
    with pytest.raises(ValueError, match="Data leakage detected"):
        prepare_bdd100k(cfg, bdd_root=bdd_root, output_dir=tmp_path / "out_leaked", show_progress=False)


def test_default_config_constraints() -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)

    assert cfg["data"]["classes"] == list(ADAS_CLASSES)
    assert len(cfg["data"]["classes"]) == 6
    assert cfg["data"]["image_width"] == 640
    assert cfg["data"]["image_height"] == 360

    # Constraint #2: DINOv2 448x252 divisible by 14 with exact 16:9 ratio
    dino_w = cfg["mining"]["dinov2_input_width"]
    dino_h = cfg["mining"]["dinov2_input_height"]
    patch = cfg["mining"]["dinov2_patch_size"]
    assert dino_w == 448 and dino_h == 252 and patch == 14
    assert dino_w % patch == 0 and dino_h % patch == 0
    assert dino_w * 9 == dino_h * 16

    # Constraint #3: named semantic PatchNCE blocks
    nce_layers = cfg["cut"]["nce_layers"]
    assert isinstance(nce_layers, list) and len(nce_layers) >= 4
    assert all(isinstance(layer, str) and not layer.isdigit() for layer in nce_layers)

    # Constraint #1 & J5 rule: equal gradient step budget + Ultralytics default HSV params
    assert cfg["detection"]["target_steps"] > 0
    photo = cfg["detection"]["ultralytics_photometric"]
    assert photo == {"hsv_h": 0.015, "hsv_s": 0.7, "hsv_v": 0.4}


def test_bbox_visualization_grid_smoke(tmp_path: Path) -> None:
    bdd_root = _build_consolidated_bdd_dataset(tmp_path / "bdd_vis")
    out_dir = tmp_path / "processed_vis"
    cfg = load_config(DEFAULT_CONFIG_PATH)
    prepare_bdd100k(cfg, bdd_root=bdd_root, output_dir=out_dir, max_samples_override=2, show_progress=False)

    grid_path = save_bbox_visualization_grid(
        processed_root=out_dir,
        split="day_train",
        output_path=tmp_path / "grid.png",
        classes=ADAS_CLASSES,
        num_samples=2,
        seed=42,
    )
    assert grid_path.is_file()
    with Image.open(grid_path) as im:
        assert im.size == (1280, 360)


def test_real_processed_dataset_no_leakage_if_present() -> None:
    env_dir = os.environ.get("ADAS_PROCESSED_DATA_DIR")
    processed_dir = Path(env_dir) if env_dir else PROJECT_ROOT / "data" / "bdd100k_processed"
    if not processed_dir.exists():
        pytest.skip(f"Processed dataset not found locally at {processed_dir} (run prepare_bdd100k.py first).")
    verify_processed_dataset_no_leakage(processed_dir, expected_splits=SPLIT_NAMES)
