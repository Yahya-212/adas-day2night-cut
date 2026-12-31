"""Prepare BDD100K into 4 hermetic 640x360 splits with YOLO labels.

Supports common Kaggle and official BDD100K directory layouts as well as both
label formats:
  - Format A: Consolidated JSON list (``bdd100k_labels_images_<split>.json``,
    ``det_<split>.json``, ``bdd100k_det_20_labels_<split>.json``) using
    ``entry["labels"]``.
  - Format B: Directory of per-image JSON files using
    ``entry["frames"][0]["objects"]``.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
import json
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

from PIL import Image, ImageDraw
import yaml

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - optional fallback if tqdm isn't installed
    def tqdm(iterable, **_kwargs):
        return iterable


ADAS_CLASSES: tuple[str, ...] = (
    "car",
    "pedestrian",
    "truck",
    "bus",
    "traffic light",
    "traffic sign",
)
DEFAULT_CLASS_ALIASES: dict[str, str] = {"person": "pedestrian"}
SPLIT_NAMES: tuple[str, ...] = ("day_train", "night_train", "day_val", "night_test")
IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png"})
YoloBox = tuple[int, float, float, float, float]


@dataclass(frozen=True)
class BDDImageRecord:
    """Normalized representation of one BDD100K image annotation."""

    image_id: str
    filename: str
    timeofday: str
    objects: list[dict[str, Any]]


@dataclass(frozen=True)
class SplitSources:
    """Discovered image directory and label source for one BDD100K split."""

    images_dir: Path
    labels_path: Path


def load_config(config_path: Path) -> dict[str, Any]:
    """Load YAML configuration using UTF-8 encoding."""
    with Path(config_path).open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise ValueError(f"Expected YAML mapping in {config_path}, got {type(config).__name__}.")
    return config


def build_class_mapping(
    classes: Sequence[str] = ADAS_CLASSES,
    class_aliases: Mapping[str, str] | None = None,
) -> dict[str, int]:
    """Build lowercase category-name -> class-id mapping including aliases."""
    mapping: dict[str, int] = {}
    for idx, name in enumerate(classes):
        canonical = str(name).strip().lower()
        mapping[canonical] = idx

    aliases = DEFAULT_CLASS_ALIASES if class_aliases is None else class_aliases
    for raw_alias, raw_target in aliases.items():
        alias = str(raw_alias).strip().lower()
        target = str(raw_target).strip().lower()
        if target in mapping:
            mapping[alias] = mapping[target]
    return mapping


def _find_images_dir(bdd_root: Path, source_split: str) -> Path | None:
    """Return the first existing image directory matching known BDD100K layouts."""
    candidates = [
        bdd_root / "bdd100k" / "bdd100k" / "images" / "100k" / source_split,
        bdd_root / "bdd100k_images_100k" / "bdd100k" / "images" / "100k" / source_split,
        bdd_root / "bdd100k" / "images" / "100k" / source_split,
        bdd_root / "images" / "100k" / source_split,
        bdd_root / "100k" / source_split,
        bdd_root / "images" / source_split,
        bdd_root / source_split,
    ]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return None


def _find_labels_path(bdd_root: Path, source_split: str) -> Path | None:
    """Return the first existing consolidated JSON file or per-image label dir."""
    json_dirs = [
        bdd_root / "bdd100k_labels_release" / "bdd100k" / "labels",
        bdd_root / "bdd100k" / "bdd100k" / "labels",
        bdd_root / "bdd100k" / "labels" / "det_20",
        bdd_root / "bdd100k" / "labels",
        bdd_root / "labels" / "det_20",
        bdd_root / "labels",
        bdd_root,
    ]
    json_names = [
        f"bdd100k_labels_images_{source_split}.json",
        f"det_{source_split}.json",
        f"bdd100k_det_20_labels_{source_split}.json",
    ]
    for directory in json_dirs:
        if not directory.is_dir():
            continue
        for filename in json_names:
            candidate = directory / filename
            if candidate.is_file():
                return candidate

    label_dir_candidates = [
        bdd_root / "bdd100k_labels" / "bdd100k" / "labels" / "100k" / source_split,
        bdd_root / "bdd100k" / "bdd100k" / "labels" / "100k" / source_split,
        bdd_root / "bdd100k" / "labels" / "100k" / source_split,
        bdd_root / "labels" / "100k" / source_split,
        bdd_root / "labels" / source_split,
    ]
    for candidate in label_dir_candidates:
        if candidate.is_dir():
            return candidate
    return None


def discover_bdd100k_sources(
    bdd_root: Path | str,
    train_images: Path | str | None = None,
    val_images: Path | str | None = None,
    train_labels: Path | str | None = None,
    val_labels: Path | str | None = None,
) -> dict[str, SplitSources]:
    """Discover image directories and label paths for BDD100K train and val."""
    root = Path(bdd_root)
    overrides: dict[str, tuple[Path | str | None, Path | str | None]] = {
        "train": (train_images, train_labels),
        "val": (val_images, val_labels),
    }
    discovered: dict[str, SplitSources] = {}

    for split, (img_override, lbl_override) in overrides.items():
        if img_override is not None:
            img_dir = Path(img_override)
            if not img_dir.is_dir():
                raise FileNotFoundError(f"Explicit {split} images dir not found: {img_dir}")
        else:
            img_dir = _find_images_dir(root, split)
            if img_dir is None:
                raise FileNotFoundError(
                    f"Could not locate BDD100K '{split}' images under {root}. "
                    f"Pass --{split}-images explicitly."
                )

        if lbl_override is not None:
            lbl_path = Path(lbl_override)
            if not lbl_path.exists():
                raise FileNotFoundError(f"Explicit {split} labels path not found: {lbl_path}")
        else:
            lbl_path = _find_labels_path(root, split)
            if lbl_path is None:
                raise FileNotFoundError(
                    f"Could not locate BDD100K '{split}' labels under {root}. "
                    f"Pass --{split}-labels explicitly."
                )

        discovered[split] = SplitSources(images_dir=img_dir, labels_path=lbl_path)

    return discovered


def index_images(images_dir: Path) -> dict[str, Path]:
    """Recursively index image files in ``images_dir`` by lowercase-safe stem."""
    index: dict[str, Path] = {}
    for path in sorted(images_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        stem = path.stem
        if stem not in index:
            index[stem] = path
    return index


def _parse_annotation_entry(entry: Mapping[str, Any], fallback_stem: str | None = None) -> BDDImageRecord | None:
    """Parse one BDD100K annotation object (Format A or Format B)."""
    raw_name = entry.get("name")
    if raw_name is None and fallback_stem is None:
        return None
    filename = str(raw_name) if raw_name is not None else fallback_stem
    assert filename is not None
    image_id = Path(filename).stem
    if not image_id:
        return None

    attributes = entry.get("attributes") or {}
    timeofday = str(attributes.get("timeofday", "")).strip().lower()

    if isinstance(entry.get("labels"), list):
        objects = [obj for obj in entry["labels"] if isinstance(obj, dict)]
    elif isinstance(entry.get("frames"), list) and entry["frames"]:
        first_frame = entry["frames"][0]
        raw_objects = first_frame.get("objects", []) if isinstance(first_frame, dict) else []
        objects = [obj for obj in raw_objects if isinstance(obj, dict)]
    else:
        objects = []

    return BDDImageRecord(
        image_id=image_id,
        filename=filename,
        timeofday=timeofday,
        objects=objects,
    )


def load_bdd100k_annotations(labels_path: Path | str) -> list[BDDImageRecord]:
    """Load BDD100K annotations from a consolidated JSON file or per-image JSON dir."""
    path = Path(labels_path)
    records_by_id: dict[str, BDDImageRecord] = {}

    if path.is_file():
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        entries = payload if isinstance(payload, list) else [payload]
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            record = _parse_annotation_entry(entry)
            if record is not None and record.image_id not in records_by_id:
                records_by_id[record.image_id] = record
    elif path.is_dir():
        json_files = sorted(path.rglob("*.json"))
        for json_file in json_files:
            with json_file.open("r", encoding="utf-8") as f:
                entry = json.load(f)
            if not isinstance(entry, dict):
                continue
            record = _parse_annotation_entry(entry, fallback_stem=json_file.stem)
            if record is not None and record.image_id not in records_by_id:
                records_by_id[record.image_id] = record
    else:
        raise FileNotFoundError(f"Labels path does not exist: {path}")

    return [records_by_id[k] for k in sorted(records_by_id)]


def convert_boxes_to_yolo(
    objects: Sequence[Mapping[str, Any]],
    orig_w: int,
    orig_h: int,
    target_w: int,
    target_h: int,
    class_to_id: Mapping[str, int],
    min_box_area_px: float = 4.0,
) -> list[YoloBox]:
    """Convert BDD100K ``box2d`` annotations into normalized YOLO boxes."""
    if orig_w <= 0 or orig_h <= 0:
        raise ValueError(f"Invalid original image dimensions: {orig_w}x{orig_h}")

    yolo_boxes: list[YoloBox] = []
    scale_x = target_w / orig_w
    scale_y = target_h / orig_h

    for obj in objects:
        box2d = obj.get("box2d")
        if not isinstance(box2d, Mapping):
            continue

        raw_category = str(obj.get("category", "")).strip().lower()
        if raw_category not in class_to_id:
            continue

        try:
            x1 = float(box2d["x1"])
            y1 = float(box2d["y1"])
            x2 = float(box2d["x2"])
            y2 = float(box2d["y2"])
        except (KeyError, TypeError, ValueError):
            continue

        x1 = max(0.0, min(float(orig_w), x1))
        x2 = max(0.0, min(float(orig_w), x2))
        y1 = max(0.0, min(float(orig_h), y1))
        y2 = max(0.0, min(float(orig_h), y2))

        if x2 <= x1 or y2 <= y1:
            continue

        proj_area = (x2 - x1) * scale_x * (y2 - y1) * scale_y
        if proj_area < min_box_area_px:
            continue

        xc = ((x1 + x2) / 2.0) / orig_w
        yc = ((y1 + y2) / 2.0) / orig_h
        bw = (x2 - x1) / orig_w
        bh = (y2 - y1) / orig_h

        # Clamp strictly into [0, 1] against floating-point edge rounding.
        xc = max(0.0, min(1.0, xc))
        yc = max(0.0, min(1.0, yc))
        bw = max(0.0, min(1.0, bw))
        bh = max(0.0, min(1.0, bh))

        yolo_boxes.append((class_to_id[raw_category], xc, yc, bw, bh))

    return yolo_boxes


def verify_no_leakage(split_to_ids: Mapping[str, set[str]]) -> None:
    """Raise ValueError if any pair of splits shares one or more image IDs."""
    overlaps: list[str] = []
    for s1, s2 in combinations(split_to_ids.keys(), 2):
        shared = sorted(split_to_ids[s1].intersection(split_to_ids[s2]))
        if shared:
            preview = ", ".join(shared[:5])
            overlaps.append(f"{s1} ∩ {s2}: {len(shared)} overlapping IDs (e.g. {preview})")

    if overlaps:
        raise ValueError("Data leakage detected between splits! " + "; ".join(overlaps))


def select_hermetic_splits(
    records_by_source: Mapping[str, Sequence[BDDImageRecord]],
    image_indices: Mapping[str, Mapping[str, Path]],
    splits_cfg: Mapping[str, Mapping[str, Any]],
    seed: int = 42,
    max_samples_override: int | None = None,
) -> dict[str, list[BDDImageRecord]]:
    """Deterministically select hermetic splits matching config criteria."""
    selected: dict[str, list[BDDImageRecord]] = {}
    rng = random.Random(seed)

    for split_name, spec in splits_cfg.items():
        source_split = str(spec["source_split"]).strip().lower()
        target_tod = str(spec["timeofday"]).strip().lower()
        max_samples = int(spec["max_samples"])
        if max_samples_override is not None:
            max_samples = min(max_samples, int(max_samples_override))

        if source_split not in records_by_source or source_split not in image_indices:
            raise KeyError(f"Unknown source_split '{source_split}' for split '{split_name}'.")

        available_images = image_indices[source_split]
        candidates = [
            rec
            for rec in records_by_source[source_split]
            if rec.timeofday == target_tod and rec.image_id in available_images
        ]
        candidates.sort(key=lambda r: r.image_id)

        if max_samples > 0 and len(candidates) > max_samples:
            chosen = rng.sample(candidates, k=max_samples)
            chosen.sort(key=lambda r: r.image_id)
        else:
            chosen = candidates

        selected[split_name] = chosen

    verify_no_leakage({name: {r.image_id for r in recs} for name, recs in selected.items()})
    return selected


def _collect_dir_stems(directory: Path, allowed_suffixes: frozenset[str]) -> set[str]:
    return {
        p.stem
        for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in allowed_suffixes
    }


def verify_processed_dataset_no_leakage(
    processed_root: Path | str,
    expected_splits: Sequence[str] = SPLIT_NAMES,
) -> dict[str, set[str]]:
    """Verify on-disk splits and manifest are complete, aligned, and disjoint."""
    root = Path(processed_root)
    manifest_path = root / "splits_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing splits manifest: {manifest_path}")

    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    manifest_splits = manifest.get("splits", {})
    split_to_ids: dict[str, set[str]] = {}

    for split in expected_splits:
        images_dir = root / "images" / split
        labels_dir = root / "labels" / split
        if not images_dir.is_dir():
            raise FileNotFoundError(f"Missing images directory for split '{split}': {images_dir}")
        if not labels_dir.is_dir():
            raise FileNotFoundError(f"Missing labels directory for split '{split}': {labels_dir}")

        image_ids = _collect_dir_stems(images_dir, IMAGE_EXTENSIONS)
        label_ids = _collect_dir_stems(labels_dir, frozenset({".txt"}))

        missing_labels = sorted(image_ids - label_ids)
        extra_labels = sorted(label_ids - image_ids)
        if missing_labels or extra_labels:
            raise ValueError(
                f"Image/label mismatch in split '{split}': "
                f"{len(missing_labels)} missing labels, {len(extra_labels)} orphan labels."
            )

        if split not in manifest_splits:
            raise KeyError(f"Split '{split}' missing from {manifest_path}.")
        manifest_ids = set(manifest_splits[split].get("image_ids", []))
        if image_ids != manifest_ids:
            raise ValueError(
                f"Manifest mismatch in split '{split}': "
                f"{len(image_ids)} images on disk vs {len(manifest_ids)} in manifest."
            )

        split_to_ids[split] = image_ids

    verify_no_leakage(split_to_ids)
    return split_to_ids


def _write_yolo_label_file(label_path: Path, boxes: Sequence[YoloBox]) -> None:
    lines = [
        f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}"
        for cls_id, xc, yc, bw, bh in boxes
    ]
    content = ("\n".join(lines) + "\n") if lines else ""
    label_path.write_text(content, encoding="utf-8")


def _write_yolo_base_yaml(output_dir: Path, classes: Sequence[str]) -> Path:
    yaml_path = output_dir / "yolo_base.yaml"
    payload = {
        "path": output_dir.resolve().as_posix(),
        "train": "images/day_train",
        "val": "images/day_val",
        "test": "images/night_test",
        "names": {idx: name for idx, name in enumerate(classes)},
    }
    with yaml_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False, allow_unicode=True)
    return yaml_path


def prepare_bdd100k(
    config: Mapping[str, Any],
    bdd_root: Path | str,
    output_dir: Path | str,
    train_images: Path | str | None = None,
    val_images: Path | str | None = None,
    train_labels: Path | str | None = None,
    val_labels: Path | str | None = None,
    seed_override: int | None = None,
    max_samples_override: int | None = None,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Extract, resize (640x360), convert labels, and verify 4 hermetic splits."""
    data_cfg = config["data"]
    target_w = int(data_cfg["image_width"])
    target_h = int(data_cfg["image_height"])
    jpeg_quality = int(data_cfg.get("jpeg_quality", 95))
    min_box_area_px = float(data_cfg.get("min_box_area_px", 4.0))
    seed = int(data_cfg.get("seed", 42) if seed_override is None else seed_override)
    classes = list(data_cfg.get("classes", ADAS_CLASSES))
    class_aliases = dict(data_cfg.get("class_aliases", DEFAULT_CLASS_ALIASES))
    splits_cfg = dict(data_cfg["splits"])

    class_to_id = build_class_mapping(classes, class_aliases)
    sources = discover_bdd100k_sources(
        bdd_root=bdd_root,
        train_images=train_images,
        val_images=val_images,
        train_labels=train_labels,
        val_labels=val_labels,
    )

    image_indices: dict[str, dict[str, Path]] = {}
    records_by_source: dict[str, list[BDDImageRecord]] = {}
    for source_split, split_sources in sources.items():
        image_indices[source_split] = index_images(split_sources.images_dir)
        records_by_source[source_split] = load_bdd100k_annotations(split_sources.labels_path)

    selected = select_hermetic_splits(
        records_by_source=records_by_source,
        image_indices=image_indices,
        splits_cfg=splits_cfg,
        seed=seed,
        max_samples_override=max_samples_override,
    )

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    manifest_splits: dict[str, Any] = {}
    for split_name, records in selected.items():
        source_split = str(splits_cfg[split_name]["source_split"]).strip().lower()
        img_out_dir = out_root / "images" / split_name
        lbl_out_dir = out_root / "labels" / split_name
        img_out_dir.mkdir(parents=True, exist_ok=True)
        lbl_out_dir.mkdir(parents=True, exist_ok=True)

        class_counts: Counter[int] = Counter()
        images_without_labels = 0
        iterator = (
            tqdm(records, desc=f"Preparing {split_name}", unit="img")
            if show_progress
            else records
        )

        for rec in iterator:
            src_img_path = image_indices[source_split][rec.image_id]
            with Image.open(src_img_path) as raw_img:
                rgb_img = raw_img.convert("RGB")
                orig_w, orig_h = rgb_img.size
                resized = rgb_img.resize((target_w, target_h), Image.Resampling.LANCZOS)
                dst_img_path = img_out_dir / f"{rec.image_id}.jpg"
                resized.save(dst_img_path, format="JPEG", quality=jpeg_quality)

            boxes = convert_boxes_to_yolo(
                objects=rec.objects,
                orig_w=orig_w,
                orig_h=orig_h,
                target_w=target_w,
                target_h=target_h,
                class_to_id=class_to_id,
                min_box_area_px=min_box_area_px,
            )
            if not boxes:
                images_without_labels += 1
            for box in boxes:
                class_counts[box[0]] += 1

            _write_yolo_label_file(lbl_out_dir / f"{rec.image_id}.txt", boxes)

        manifest_splits[split_name] = {
            "source_split": source_split,
            "timeofday": str(splits_cfg[split_name]["timeofday"]).strip().lower(),
            "count": len(records),
            "images_without_labels": images_without_labels,
            "class_counts": {classes[idx]: int(class_counts.get(idx, 0)) for idx in range(len(classes))},
            "image_ids": [rec.image_id for rec in records],
        }

    manifest: dict[str, Any] = {
        "version": 1,
        "seed": seed,
        "target_size": {"width": target_w, "height": target_h},
        "classes": classes,
        "class_aliases": class_aliases,
        "min_box_area_px": min_box_area_px,
        "splits": manifest_splits,
    }
    manifest_path = out_root / "splits_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    _write_yolo_base_yaml(out_root, classes)
    verify_processed_dataset_no_leakage(out_root, expected_splits=tuple(splits_cfg.keys()))
    return manifest


def save_bbox_visualization_grid(
    processed_root: Path | str,
    split: str,
    output_path: Path | str,
    classes: Sequence[str] = ADAS_CLASSES,
    num_samples: int = 4,
    seed: int = 42,
) -> Path:
    """Render YOLO bounding boxes from disk onto a visual QA grid PNG."""
    root = Path(processed_root)
    images_dir = root / "images" / split
    labels_dir = root / "labels" / split
    image_paths = sorted(p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if not image_paths:
        raise ValueError(f"No images found in {images_dir} to visualize.")

    rng = random.Random(seed)
    k = min(max(1, num_samples), len(image_paths))
    chosen = sorted(rng.sample(image_paths, k=k))

    palette = [
        (0, 220, 120),
        (255, 80, 80),
        (80, 180, 255),
        (255, 200, 50),
        (255, 100, 255),
        (100, 255, 255),
    ]

    rendered_tiles: list[Image.Image] = []
    for img_path in chosen:
        with Image.open(img_path) as raw:
            tile = raw.convert("RGB")
        w, h = tile.size
        draw = ImageDraw.Draw(tile)
        label_path = labels_dir / f"{img_path.stem}.txt"
        if label_path.is_file():
            for line in label_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cls_id = int(parts[0])
                xc, yc, bw, bh = (float(v) for v in parts[1:])
                x1 = max(0, int(round((xc - bw / 2.0) * w)))
                y1 = max(0, int(round((yc - bh / 2.0) * h)))
                x2 = min(w - 1, int(round((xc + bw / 2.0) * w)))
                y2 = min(h - 1, int(round((yc + bh / 2.0) * h)))
                color = palette[cls_id % len(palette)]
                cls_name = classes[cls_id] if 0 <= cls_id < len(classes) else str(cls_id)
                draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
                text_y = max(0, y1 - 12)
                draw.text((x1 + 2, text_y), cls_name, fill=color)
        draw.text((6, 6), f"{split}: {img_path.stem}", fill=(255, 255, 255))
        rendered_tiles.append(tile)

    tile_w, tile_h = rendered_tiles[0].size
    cols = 1 if k == 1 else 2
    rows = (k + cols - 1) // cols
    canvas = Image.new("RGB", (cols * tile_w, rows * tile_h), color=(20, 20, 20))
    for idx, tile in enumerate(rendered_tiles):
        row, col = divmod(idx, cols)
        canvas.paste(tile, (col * tile_w, row * tile_h))

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")
    return out_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare BDD100K into 4 hermetic 640x360 splits with YOLO labels."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"), help="Path to YAML config.")
    parser.add_argument("--bdd-root", type=Path, default=None, help="Override BDD100K root directory.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Override processed output directory.")
    parser.add_argument("--train-images", type=Path, default=None, help="Explicit train images directory.")
    parser.add_argument("--val-images", type=Path, default=None, help="Explicit val images directory.")
    parser.add_argument("--train-labels", type=Path, default=None, help="Explicit train labels JSON or directory.")
    parser.add_argument("--val-labels", type=Path, default=None, help="Explicit val labels JSON or directory.")
    parser.add_argument("--seed", type=int, default=None, help="Override sampling seed.")
    parser.add_argument(
        "--max-samples-override",
        type=int,
        default=None,
        help="Optional cap per split for fast smoke runs.",
    )
    parser.add_argument(
        "--visualize-samples",
        type=int,
        default=0,
        help="If > 0, save a bbox QA grid PNG per split in results/.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    config = load_config(args.config)
    paths_cfg = config.get("paths", {})

    bdd_root = args.bdd_root if args.bdd_root is not None else Path(paths_cfg["bdd100k_root"])
    output_dir = args.output_dir if args.output_dir is not None else Path(paths_cfg["processed_root"])
    results_dir = Path(paths_cfg.get("results_dir", "results"))

    manifest = prepare_bdd100k(
        config=config,
        bdd_root=bdd_root,
        output_dir=output_dir,
        train_images=args.train_images,
        val_images=args.val_images,
        train_labels=args.train_labels,
        val_labels=args.val_labels,
        seed_override=args.seed,
        max_samples_override=args.max_samples_override,
    )

    print(f"Prepared BDD100K splits at {output_dir} (zero leakage verified):")
    for split_name, info in manifest["splits"].items():
        print(
            f"  - {split_name}: {info['count']} images "
            f"(no labels: {info['images_without_labels']}), classes={info['class_counts']}"
        )

    if args.visualize_samples > 0:
        classes = manifest["classes"]
        seed = manifest["seed"]
        for split_name in manifest["splits"]:
            grid_path = results_dir / f"j1_bbox_check_{split_name}.png"
            save_bbox_visualization_grid(
                processed_root=output_dir,
                split=split_name,
                output_path=grid_path,
                classes=classes,
                num_samples=args.visualize_samples,
                seed=seed,
            )
            print(f"Saved bbox QA grid: {grid_path}")


if __name__ == "__main__":
    main()
