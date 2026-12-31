"""YOLOv8n ablation runner with strictly equal gradient-step budgets.

Enforces:
- Technical Constraint #1: ``compute_equal_budget_epochs(num_images, batch_size, target_steps)``
  equalizes total gradient steps across all 4 regimes despite different dataset sizes.
- J5 Rule: identical Ultralytics default photometric hyperparameters (``hsv_h``, ``hsv_s``,
  ``hsv_v``) are locked across all 4 regimes so the only difference between Exp 1 and Exp 2
  is ``classical_night_aug.py``.
- Full transparency: every run records ``(regime, num_images, batch_size, epochs,
  actual_gradient_steps, seed, ultralytics_photometric)`` in ``results/ablation_manifest.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
from typing import Any, Mapping, Sequence

import yaml

from src.data.dataset import IMAGE_EXTENSIONS
from src.data.prepare_bdd100k import ADAS_CLASSES, load_config
from src.detection.classical_night_aug import generate_classical_night_dataset


REGIMES: tuple[str, ...] = (
    "exp1_day_only",
    "exp2_classical_aug",
    "exp3_cut_raw",
    "exp4_cut_filtered",
)

DEFAULT_SIMULATED_COUNTS: dict[str, int] = {
    "exp1_day_only": 3000,
    "exp2_classical_aug": 3000,
    "exp3_cut_raw": 6000,
    "exp4_cut_filtered": 4800,
}

REQUIRED_HSV_KEYS: tuple[str, ...] = ("hsv_h", "hsv_s", "hsv_v")


def compute_equal_budget_epochs(num_images: int, batch_size: int, target_steps: int) -> int:
    """Compute epoch count so all regimes train for the same gradient-step budget."""
    if num_images <= 0:
        raise ValueError(f"num_images must be > 0, got {num_images}")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")
    if target_steps <= 0:
        raise ValueError(f"target_steps must be > 0, got {target_steps}")
    steps_per_epoch = math.ceil(num_images / batch_size)
    return max(1, round(target_steps / steps_per_epoch))


def extract_photometric_hparams(config: Mapping[str, Any]) -> dict[str, float]:
    """Read and validate locked Ultralytics HSV photometric parameters from config."""
    det_cfg = config.get("detection", {})
    photo = det_cfg.get("ultralytics_photometric", {})
    missing = [k for k in REQUIRED_HSV_KEYS if k not in photo]
    if missing:
        raise KeyError(
            f"Missing required Ultralytics photometric keys in config['detection']['ultralytics_photometric']: {missing}"
        )
    return {k: float(photo[k]) for k in REQUIRED_HSV_KEYS}


def _count_images_in_dir(directory: Path) -> int:
    if not directory.is_dir():
        return 0
    return sum(1 for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        return
    try:
        os.symlink(src.resolve(), dst)
    except OSError:
        shutil.copy2(src, dst)


def _stage_flat_images_with_labels(
    images_dir: Path,
    labels_dir: Path,
    staged_root: Path,
) -> Path:
    """Stage flat images into ``staged_root/images`` with matching ``staged_root/labels``."""
    out_img_dir = staged_root / "images"
    out_lbl_dir = staged_root / "labels"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    for img_path in sorted(images_dir.iterdir()):
        if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        if not lbl_path.is_file():
            raise FileNotFoundError(f"Missing YOLO label for '{img_path.name}': {lbl_path}")
        _link_or_copy(img_path, out_img_dir / img_path.name)
        _link_or_copy(lbl_path, out_lbl_dir / lbl_path.name)

    return out_img_dir


def build_regime_yaml(
    regime: str,
    train_image_dirs: Sequence[Path],
    val_images_dir: Path,
    test_images_dir: Path,
    classes: Sequence[str],
    output_path: Path,
) -> Path:
    """Write an Ultralytics dataset YAML for one ablation regime."""
    train_entries = [p.resolve().as_posix() for p in train_image_dirs]
    payload: dict[str, Any] = {
        "train": train_entries[0] if len(train_entries) == 1 else train_entries,
        "val": val_images_dir.resolve().as_posix(),
        "test": test_images_dir.resolve().as_posix(),
        "names": {idx: name for idx, name in enumerate(classes)},
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False, allow_unicode=True)
    return output_path


def _resolve_regime_train_dirs(
    regime: str,
    processed_root: Path,
    fake_night_dir: Path,
    fake_night_filtered_dir: Path,
    classical_aug_dir: Path,
    staged_root: Path,
    dry_run: bool,
    night_prob: float,
    seed: int,
) -> tuple[list[Path], int, bool]:
    """Resolve training image directories and count for one regime.

    Returns ``(train_image_dirs, num_images, is_simulated)``.
    """
    day_train_imgs = processed_root / "images" / "day_train"
    day_train_lbls = processed_root / "labels" / "day_train"

    def _fallback_or_error() -> tuple[list[Path], int, bool]:
        if dry_run:
            return [day_train_imgs], DEFAULT_SIMULATED_COUNTS[regime], True
        raise FileNotFoundError(
            f"Required training data for regime '{regime}' not found under "
            f"processed_root={processed_root}."
        )

    day_count = _count_images_in_dir(day_train_imgs)
    if day_count == 0:
        return _fallback_or_error()

    if regime == "exp1_day_only":
        return [day_train_imgs], day_count, False

    if regime == "exp2_classical_aug":
        aug_imgs = classical_aug_dir / "images"
        aug_count = _count_images_in_dir(aug_imgs)
        if aug_count == 0:
            if dry_run:
                return [aug_imgs], day_count, True
            generate_classical_night_dataset(
                day_images_dir=day_train_imgs,
                day_labels_dir=day_train_lbls,
                output_dir=classical_aug_dir,
                night_prob=night_prob,
                seed=seed,
            )
            aug_count = _count_images_in_dir(aug_imgs)
        return [aug_imgs], aug_count, False

    if regime == "exp3_cut_raw":
        candidate_imgs = fake_night_dir / "images" if (fake_night_dir / "images").is_dir() else fake_night_dir
        fake_count = _count_images_in_dir(candidate_imgs)
        if fake_count == 0:
            if dry_run:
                return [day_train_imgs, candidate_imgs], DEFAULT_SIMULATED_COUNTS[regime], True
            raise FileNotFoundError(f"fake_night directory is missing or empty: {candidate_imgs}")
        if (candidate_imgs.parent / "labels").is_dir() and candidate_imgs.name == "images":
            fake_train_imgs = candidate_imgs
        elif dry_run:
            fake_train_imgs = candidate_imgs
        else:
            fake_train_imgs = _stage_flat_images_with_labels(
                images_dir=candidate_imgs,
                labels_dir=day_train_lbls,
                staged_root=staged_root / "fake_night_raw",
            )
        return [day_train_imgs, fake_train_imgs], day_count + fake_count, False

    if regime == "exp4_cut_filtered":
        filt_imgs = fake_night_filtered_dir / "images" if (fake_night_filtered_dir / "images").is_dir() else fake_night_filtered_dir
        filt_count = _count_images_in_dir(filt_imgs)
        if filt_count == 0:
            if dry_run:
                return [day_train_imgs, filt_imgs], DEFAULT_SIMULATED_COUNTS[regime], True
            raise FileNotFoundError(f"fake_night_filtered directory is missing or empty: {filt_imgs}")
        return [day_train_imgs, filt_imgs], day_count + filt_count, False

    raise ValueError(f"Unknown ablation regime '{regime}'. Valid regimes: {REGIMES}")


def run_ablation(
    config: Mapping[str, Any],
    regimes: Sequence[str] = REGIMES,
    seeds: Sequence[int] | None = None,
    processed_root: Path | str | None = None,
    fake_night_dir: Path | str | None = None,
    fake_night_filtered_dir: Path | str | None = None,
    classical_aug_dir: Path | str | None = None,
    output_dir: Path | str = Path("runs/ablation"),
    manifest_path: Path | str = Path("results/ablation_manifest.json"),
    batch_size_override: int | None = None,
    target_steps_override: int | None = None,
    imgsz_override: int | None = None,
    model_override: str | None = None,
    device: str | None = None,
    workers: int = 2,
    night_prob: float = 0.5,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run or dry-run the 4-regime multi-seed YOLOv8n ablation study."""
    paths_cfg = config.get("paths", {})
    det_cfg = config["detection"]
    data_cfg = config.get("data", {})

    classes = list(data_cfg.get("classes", ADAS_CLASSES))
    proc_root = Path(processed_root if processed_root is not None else paths_cfg.get("processed_root", "data/bdd100k_processed"))
    fn_dir = Path(fake_night_dir if fake_night_dir is not None else paths_cfg.get("fake_night_dir", "data/fake_night"))
    fn_filt_dir = Path(
        fake_night_filtered_dir
        if fake_night_filtered_dir is not None
        else paths_cfg.get("fake_night_filtered_dir", "data/fake_night_filtered")
    )
    aug_dir = Path(classical_aug_dir if classical_aug_dir is not None else "data/classical_night_aug")

    batch_size = int(det_cfg.get("batch_size", 16) if batch_size_override is None else batch_size_override)
    target_steps = int(det_cfg.get("target_steps", 9375) if target_steps_override is None else target_steps_override)
    imgsz = int(det_cfg.get("imgsz", 640) if imgsz_override is None else imgsz_override)
    model_name = str(det_cfg.get("model", "yolov8n.pt") if model_override is None else model_override)
    run_seeds = [int(s) for s in (det_cfg.get("seeds", [42, 123, 2024]) if seeds is None else seeds)]
    photometric = extract_photometric_hparams(config)

    out_root = Path(output_dir)
    yamls_dir = out_root / "dataset_yamls"
    staged_root = out_root / "staged_datasets"
    val_imgs_dir = proc_root / "images" / "day_val"
    test_imgs_dir = proc_root / "images" / "night_test"

    runs_list: list[dict[str, Any]] = []
    regime_yamls: dict[str, str] = {}

    for regime in regimes:
        if regime not in REGIMES:
            raise ValueError(f"Unknown regime '{regime}'. Expected one of {REGIMES}.")

        train_dirs, num_images, is_simulated = _resolve_regime_train_dirs(
            regime=regime,
            processed_root=proc_root,
            fake_night_dir=fn_dir,
            fake_night_filtered_dir=fn_filt_dir,
            classical_aug_dir=aug_dir,
            staged_root=staged_root,
            dry_run=dry_run,
            night_prob=night_prob,
            seed=run_seeds[0],
        )
        yaml_path = build_regime_yaml(
            regime=regime,
            train_image_dirs=train_dirs,
            val_images_dir=val_imgs_dir,
            test_images_dir=test_imgs_dir,
            classes=classes,
            output_path=yamls_dir / f"{regime}.yaml",
        )
        regime_yamls[regime] = str(yaml_path)

        steps_per_epoch = math.ceil(num_images / batch_size)
        epochs = compute_equal_budget_epochs(num_images=num_images, batch_size=batch_size, target_steps=target_steps)
        actual_steps = steps_per_epoch * epochs

        for seed in run_seeds:
            run_name = f"{regime}_seed{seed}"
            run_dir = out_root / run_name
            weights_best = run_dir / "weights" / "best.pt"

            entry: dict[str, Any] = {
                "regime": regime,
                "seed": seed,
                "model": model_name,
                "imgsz": imgsz,
                "num_images": num_images,
                "simulated_count": is_simulated,
                "batch_size": batch_size,
                "target_steps": target_steps,
                "steps_per_epoch": steps_per_epoch,
                "epochs": epochs,
                "actual_gradient_steps": actual_steps,
                "ultralytics_photometric": dict(photometric),
                "dataset_yaml": str(yaml_path),
                "run_dir": str(run_dir),
                "weights_best": str(weights_best),
                "status": "dry_run" if dry_run else "pending",
            }

            if not dry_run:
                from ultralytics import YOLO

                yolo = YOLO(model_name)
                train_kwargs: dict[str, Any] = {
                    "data": str(yaml_path),
                    "epochs": epochs,
                    "batch": batch_size,
                    "imgsz": imgsz,
                    "seed": seed,
                    "project": str(out_root),
                    "name": run_name,
                    "exist_ok": True,
                    "workers": workers,
                    "hsv_h": photometric["hsv_h"],
                    "hsv_s": photometric["hsv_s"],
                    "hsv_v": photometric["hsv_v"],
                }
                if device is not None:
                    train_kwargs["device"] = device
                yolo.train(**train_kwargs)
                entry["status"] = "completed"

            runs_list.append(entry)

    manifest: dict[str, Any] = {
        "dry_run": bool(dry_run),
        "model": model_name,
        "imgsz": imgsz,
        "batch_size": batch_size,
        "target_steps": target_steps,
        "seeds": run_seeds,
        "classes": classes,
        "ultralytics_photometric": dict(photometric),
        "regime_yamls": regime_yamls,
        "runs": runs_list,
    }
    m_path = Path(manifest_path)
    m_path.parent.mkdir(parents=True, exist_ok=True)
    m_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="YOLOv8n 4-regime ablation with equal gradient-step budget.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--regimes", nargs="+", default=list(REGIMES), choices=list(REGIMES))
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--processed-root", type=Path, default=None)
    parser.add_argument("--fake-night-dir", type=Path, default=None)
    parser.add_argument("--fake-night-filtered-dir", type=Path, default=None)
    parser.add_argument("--classical-aug-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/ablation"))
    parser.add_argument("--manifest-path", type=Path, default=Path("results/ablation_manifest.json"))
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--target-steps", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--night-prob", type=float, default=0.5)
    parser.add_argument("--dry-run", action="store_true", help="Generate YAMLs and manifest without GPU training.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    config = load_config(args.config)
    manifest = run_ablation(
        config=config,
        regimes=args.regimes,
        seeds=args.seeds,
        processed_root=args.processed_root,
        fake_night_dir=args.fake_night_dir,
        fake_night_filtered_dir=args.fake_night_filtered_dir,
        classical_aug_dir=args.classical_aug_dir,
        output_dir=args.output_dir,
        manifest_path=args.manifest_path,
        batch_size_override=args.batch_size,
        target_steps_override=args.target_steps,
        imgsz_override=args.imgsz,
        model_override=args.model,
        device=args.device,
        workers=args.workers,
        night_prob=args.night_prob,
        dry_run=args.dry_run,
    )
    print(
        f"Ablation {'DRY-RUN' if manifest['dry_run'] else 'COMPLETE'} "
        f"| manifest={args.manifest_path} | hsv={manifest['ultralytics_photometric']}"
    )
    seen: set[str] = set()
    for r in manifest["runs"]:
        if r["regime"] in seen:
            continue
        seen.add(r["regime"])
        print(
            f"  - {r['regime']}: N={r['num_images']} (sim={r['simulated_count']}), "
            f"batch={r['batch_size']}, epochs={r['epochs']}, "
            f"actual_steps={r['actual_gradient_steps']} (target={r['target_steps']})"
        )


if __name__ == "__main__":
    main()
