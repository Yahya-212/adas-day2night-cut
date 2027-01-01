"""Evaluation of YOLOv8n ablation checkpoints on frozen ``night_test``.

Computes:
- Global ``mAP@50``, ``mAP@50-95``, precision, recall (mean ± std across seeds)
- Per-class ``mAP@50`` and ``mAP@50-95`` across the 6 ADAS classes
- Structured JSON and CSV summary tables
- Side-by-side visual detection overlays (e.g. Exp 1 vs Exp 2 vs Exp 4)
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import yaml

from src.data.dataset import IMAGE_EXTENSIONS
from src.data.prepare_bdd100k import ADAS_CLASSES, load_config


CLASS_COLORS: list[tuple[int, int, int]] = [
    (0, 220, 120),   # car
    (255, 80, 80),   # pedestrian
    (80, 180, 255),  # truck
    (255, 200, 50),  # bus
    (255, 100, 255), # traffic light
    (100, 255, 255), # traffic sign
]


def build_night_test_yaml(
    processed_root: Path | str,
    classes: Sequence[str] = ADAS_CLASSES,
    output_path: Path | str = Path("results/night_test_eval.yaml"),
) -> Path:
    """Create a strict evaluation YAML pointing exclusively to frozen ``night_test``."""
    night_test_imgs = (Path(processed_root) / "images" / "night_test").resolve().as_posix()
    payload = {
        "train": night_test_imgs,
        "val": night_test_imgs,
        "test": night_test_imgs,
        "names": {idx: name for idx, name in enumerate(classes)},
    }
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False, allow_unicode=True)
    return out


def evaluate_checkpoint_on_night_test(
    weights_path: Path | str,
    eval_yaml: Path | str,
    classes: Sequence[str] = ADAS_CLASSES,
    imgsz: int = 640,
    batch_size: int = 16,
    device: str | None = None,
) -> dict[str, Any]:
    """Evaluate one YOLOv8 checkpoint on frozen ``night_test`` (imgsz=640, rect letterbox)."""
    from ultralytics import YOLO

    yolo = YOLO(str(weights_path))
    val_kwargs: dict[str, Any] = {
        "data": str(eval_yaml),
        "split": "test",
        "imgsz": int(imgsz),
        "batch": int(batch_size),
        "rect": True,
        "plots": False,
        "verbose": False,
    }
    if device is not None:
        val_kwargs["device"] = device

    metrics = yolo.val(**val_kwargs)
    box = metrics.box
    per_class_map50: dict[str, float] = {}
    per_class_map50_95: dict[str, float] = {}

    ap_class_index = list(getattr(box, "ap_class_index", []))
    ap50_arr = list(getattr(box, "ap50", []))
    ap_arr = list(getattr(box, "ap", []))

    for name in classes:
        per_class_map50[name] = float("nan")
        per_class_map50_95[name] = float("nan")
    for cls_idx, val50, val5095 in zip(ap_class_index, ap50_arr, ap_arr):
        idx = int(cls_idx)
        if 0 <= idx < len(classes):
            per_class_map50[classes[idx]] = float(val50)
            per_class_map50_95[classes[idx]] = float(val5095)

    return {
        "map50": float(box.map50),
        "map50_95": float(box.map),
        "precision": float(box.mp),
        "recall": float(box.mr),
        "per_class_map50": per_class_map50,
        "per_class_map50_95": per_class_map50_95,
    }


def _mean_std(values: Sequence[float]) -> tuple[float, float]:
    clean = [float(v) for v in values if v is not None and not np.isnan(v)]
    if not clean:
        return float("nan"), float("nan")
    mean_val = float(np.mean(clean))
    std_val = float(np.std(clean, ddof=1)) if len(clean) > 1 else 0.0
    return mean_val, std_val


def _fmt_mean_std(mean_val: float, std_val: float) -> str:
    if np.isnan(mean_val):
        return "N/A"
    return f"{mean_val:.4f} ± {std_val:.4f}"


def aggregate_seed_metrics(
    run_results: Sequence[Mapping[str, Any]],
    classes: Sequence[str] = ADAS_CLASSES,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Aggregate per-seed metrics into mean ± std per regime (global + 6 ADAS classes)."""
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for res in run_results:
        grouped[str(res["regime"])].append(res)

    summary_by_regime: dict[str, Any] = {}
    table_rows: list[dict[str, Any]] = []

    for regime in sorted(grouped.keys()):
        entries = grouped[regime]
        reg_summary: dict[str, Any] = {
            "num_seeds": len(entries),
            "seeds": [int(e["seed"]) for e in entries if "seed" in e],
            "global": {},
            "per_class_map50": {},
            "per_class_map50_95": {},
        }
        row: dict[str, Any] = {"regime": regime, "num_seeds": len(entries)}

        for metric_key in ("map50", "map50_95", "precision", "recall"):
            m, s = _mean_std([float(e[metric_key]) for e in entries])
            reg_summary["global"][metric_key] = {"mean": m, "std": s, "formatted": _fmt_mean_std(m, s)}
            row[f"{metric_key}_mean"] = m
            row[f"{metric_key}_std"] = s
            row[metric_key] = _fmt_mean_std(m, s)

        for cls_name in classes:
            m50, s50 = _mean_std([float(e["per_class_map50"].get(cls_name, float("nan"))) for e in entries])
            m95, s95 = _mean_std([float(e["per_class_map50_95"].get(cls_name, float("nan"))) for e in entries])
            reg_summary["per_class_map50"][cls_name] = {"mean": m50, "std": s50, "formatted": _fmt_mean_std(m50, s50)}
            reg_summary["per_class_map50_95"][cls_name] = {"mean": m95, "std": s95, "formatted": _fmt_mean_std(m95, s95)}
            row[f"map50_{cls_name}"] = _fmt_mean_std(m50, s50)

        summary_by_regime[regime] = reg_summary
        table_rows.append(row)

    df = pd.DataFrame(table_rows)
    return summary_by_regime, df


def render_comparative_overlay(
    image_path: Path | str,
    detections_by_regime: Mapping[str, Sequence[Mapping[str, Any]]],
    output_path: Path | str,
    classes: Sequence[str] = ADAS_CLASSES,
) -> Path:
    """Render side-by-side detection overlays for multiple regimes on the same night image."""
    with Image.open(image_path) as raw:
        base_img = raw.convert("RGB")
    w, h = base_img.size
    header_h = 28

    panels: list[Image.Image] = []
    for regime_name, boxes in detections_by_regime.items():
        panel = Image.new("RGB", (w, h + header_h), color=(20, 24, 30))
        panel.paste(base_img, (0, header_h))
        draw = ImageDraw.Draw(panel)
        draw.text((8, 7), f"{regime_name}  |  {len(boxes)} detections", fill=(245, 245, 245))

        for det in boxes:
            x1, y1, x2, y2 = (int(round(v)) for v in det["xyxy"])
            cls_id = int(det["cls_id"])
            conf = float(det.get("conf", 1.0))
            cls_name = classes[cls_id] if 0 <= cls_id < len(classes) else str(cls_id)
            color = CLASS_COLORS[cls_id % len(CLASS_COLORS)]
            draw.rectangle([x1, y1 + header_h, x2, y2 + header_h], outline=color, width=2)
            label_y = max(header_h, y1 + header_h - 12)
            draw.text((x1 + 2, label_y), f"{cls_name} {conf:.2f}", fill=color)
        panels.append(panel)

    if not panels:
        raise ValueError("detections_by_regime must contain at least one regime.")

    canvas = Image.new("RGB", (w * len(panels), h + header_h), color=(15, 15, 15))
    for idx, panel in enumerate(panels):
        canvas.paste(panel, (idx * w, 0))

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")
    return out_path


def generate_comparative_overlays(
    night_test_dir: Path | str,
    weights_by_regime: Mapping[str, Path | str],
    output_dir: Path | str,
    classes: Sequence[str] = ADAS_CLASSES,
    num_images: int = 6,
    imgsz: int = 640,
    conf: float = 0.25,
    device: str | None = None,
) -> list[Path]:
    """Run prediction on the same night_test scenes and save comparative PNG overlays."""
    from ultralytics import YOLO

    img_paths = sorted(
        p for p in Path(night_test_dir).iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )[:num_images]
    if not img_paths:
        raise ValueError(f"No images found in {night_test_dir}")

    models = {regime: YOLO(str(w_path)) for regime, w_path in weights_by_regime.items()}
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    for img_path in img_paths:
        dets_by_regime: dict[str, list[dict[str, Any]]] = {}
        for regime, model in models.items():
            pred_kwargs: dict[str, Any] = {
                "source": str(img_path),
                "imgsz": int(imgsz),
                "conf": float(conf),
                "verbose": False,
            }
            if device is not None:
                pred_kwargs["device"] = device
            result = model.predict(**pred_kwargs)[0]
            boxes: list[dict[str, Any]] = []
            if result.boxes is not None:
                for b in result.boxes:
                    boxes.append(
                        {
                            "xyxy": b.xyxy[0].cpu().tolist(),
                            "cls_id": int(b.cls[0].item()),
                            "conf": float(b.conf[0].item()),
                        }
                    )
            dets_by_regime[regime] = boxes

        out_file = out_root / f"compare_{img_path.stem}.png"
        saved.append(render_comparative_overlay(img_path, dets_by_regime, out_file, classes=classes))

    return saved


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate YOLOv8n ablation checkpoints on frozen night_test.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--manifest", type=Path, default=Path("results/ablation_manifest.json"))
    parser.add_argument("--processed-root", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, default=Path("results/night_eval_summary.json"))
    parser.add_argument("--output-csv", type=Path, default=Path("results/night_eval_table.csv"))
    parser.add_argument("--overlays-dir", type=Path, default=Path("results/night_overlays"))
    parser.add_argument("--num-overlays", type=int, default=6)
    parser.add_argument(
        "--compare-regimes",
        nargs="+",
        default=["exp1_day_only", "exp2_classical_aug", "exp4_cut_filtered"],
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    config = load_config(args.config)
    classes = list(config.get("data", {}).get("classes", ADAS_CLASSES))
    proc_root = (
        args.processed_root
        if args.processed_root is not None
        else Path(config.get("paths", {}).get("processed_root", "data/bdd100k_processed"))
    )

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    eval_yaml = build_night_test_yaml(
        processed_root=proc_root,
        classes=classes,
        output_path=args.output_json.parent / "night_test_eval.yaml",
    )

    run_results: list[dict[str, Any]] = []
    first_weights_by_regime: dict[str, Path] = {}
    for run in manifest.get("runs", []):
        weights = Path(run["weights_best"])
        if not weights.is_file():
            continue
        metrics = evaluate_checkpoint_on_night_test(
            weights_path=weights,
            eval_yaml=eval_yaml,
            classes=classes,
            imgsz=args.imgsz,
            batch_size=args.batch_size,
            device=args.device,
        )
        run_results.append({"regime": run["regime"], "seed": run["seed"], "weights_best": str(weights), **metrics})
        first_weights_by_regime.setdefault(run["regime"], weights)

    if not run_results:
        raise RuntimeError(
            f"No trained checkpoint files found in manifest {args.manifest}. "
            "Run train_ablation.py without --dry-run first."
        )

    summary_by_regime, df = aggregate_seed_metrics(run_results, classes=classes)
    payload = {
        "eval_split": "night_test",
        "imgsz": args.imgsz,
        "classes": classes,
        "runs": run_results,
        "summary_by_regime": summary_by_regime,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    df.to_csv(args.output_csv, index=False, encoding="utf-8")

    compare_weights = {
        reg: first_weights_by_regime[reg]
        for reg in args.compare_regimes
        if reg in first_weights_by_regime
    }
    if compare_weights and args.num_overlays > 0:
        generate_comparative_overlays(
            night_test_dir=proc_root / "images" / "night_test",
            weights_by_regime=compare_weights,
            output_dir=args.overlays_dir,
            classes=classes,
            num_images=args.num_overlays,
            imgsz=args.imgsz,
            conf=args.conf,
            device=args.device,
        )

    print(f"Saved night_test evaluation JSON: {args.output_json}")
    print(f"Saved night_test evaluation CSV : {args.output_csv}")


if __name__ == "__main__":
    main()
