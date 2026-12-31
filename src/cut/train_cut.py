"""Training script for CUT (Day -> Night unpaired translation).

Features:
- Mixed-precision AMP FP16 support (enabled automatically on CUDA, toggleable via --no-amp)
- Named semantic PatchNCE blocks (Technical Constraint #3)
- Periodic checkpoint saving + resume support
- Full-frame 640x360 visual Day -> Night grid export after every epoch
- Fast ``--overfit-sanity`` and ``--dry-run`` modes for local/CI verification
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from src.cut.losses import LSGANLoss, PatchNCELoss, compute_multilayer_nce_loss
from src.cut.networks import (
    CUTGenerator,
    DEFAULT_NCE_LAYERS,
    PatchGANDiscriminator,
    PatchSampleF,
    init_weights,
)
from src.data.dataset import DayInferenceDataset, UnpairedDayNightDataset, denormalize_tensor
from src.data.prepare_bdd100k import load_config

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **_kwargs):
        return iterable


def set_seed(seed: int) -> None:
    """Set Python, NumPy, and PyTorch seeds for reproducible training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _set_requires_grad(module: torch.nn.Module, requires_grad: bool) -> None:
    for param in module.parameters():
        param.requires_grad_(requires_grad)


def _linear_decay_lambda(total_epochs: int, decay_start_epoch: int):
    def _lr_lambda(epoch_idx: int) -> float:
        if epoch_idx < decay_start_epoch:
            return 1.0
        denom = max(1, total_epochs - decay_start_epoch)
        return max(0.0, 1.0 - (epoch_idx - decay_start_epoch + 1) / float(denom + 1))

    return _lr_lambda


@torch.no_grad()
def save_day2night_grid(
    net_g: CUTGenerator,
    day_images: torch.Tensor,
    output_path: Path | str,
    device: torch.device,
) -> Path:
    """Save a 2-row comparison PNG: top=real day, bottom=CUT fake night."""
    was_training = net_g.training
    net_g.eval()
    try:
        x = day_images.to(device)
        fake = net_g(x)
        # Concatenate top row (real day) and bottom row (generated night).
        top = denormalize_tensor(x.detach().cpu())
        bottom = denormalize_tensor(fake.detach().cpu())
        grid = torch.cat([top, bottom], dim=0)

        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        save_image(grid, out_path, nrow=x.shape[0], padding=4, pad_value=0.1)
    finally:
        if was_training:
            net_g.train()
    return out_path


def create_synthetic_sanity_dataset(
    root_dir: Path | str,
    num_images: int = 10,
    width: int = 640,
    height: int = 360,
    seed: int = 42,
) -> tuple[Path, Path]:
    """Generate a tiny synthetic 640x360 day/night dataset for sanity checks."""
    rng = random.Random(seed)
    root = Path(root_dir)
    day_dir = root / "day"
    night_dir = root / "night"
    day_dir.mkdir(parents=True, exist_ok=True)
    night_dir.mkdir(parents=True, exist_ok=True)

    for idx in range(num_images):
        # Synthetic daytime driving frame: bright sky, gray asphalt, vehicle rectangles.
        day_img = Image.new("RGB", (width, height), color=(135, 190, 235))
        draw_d = ImageDraw.Draw(day_img)
        draw_d.rectangle([0, height // 2, width, height], fill=(95, 95, 100))
        draw_d.line([width // 2, height // 2, width // 2, height], fill=(235, 225, 120), width=4)
        for _ in range(3):
            car_w = rng.randint(50, 90)
            car_h = rng.randint(35, 60)
            x1 = rng.randint(40, width - car_w - 40)
            y1 = rng.randint(height // 2 + 10, height - car_h - 20)
            color = (rng.randint(150, 230), rng.randint(40, 120), rng.randint(40, 120))
            draw_d.rectangle([x1, y1, x1 + car_w, y1 + car_h], fill=color, outline=(30, 30, 30), width=2)
        day_img.save(day_dir / f"synth_day_{idx:03d}.jpg", format="JPEG", quality=92)

        # Synthetic nighttime driving frame: dark sky, dark road, streetlights & headlights.
        night_img = Image.new("RGB", (width, height), color=(10, 14, 28))
        draw_n = ImageDraw.Draw(night_img)
        draw_n.rectangle([0, height // 2, width, height], fill=(24, 26, 32))
        for _ in range(4):
            lx = rng.randint(30, width - 30)
            ly = rng.randint(30, height // 2 - 20)
            draw_n.ellipse([lx - 8, ly - 8, lx + 8, ly + 8], fill=(255, 235, 170))
        for _ in range(2):
            hx = rng.randint(60, width - 100)
            hy = rng.randint(height // 2 + 25, height - 45)
            draw_n.ellipse([hx - 10, hy - 6, hx + 10, hy + 6], fill=(255, 250, 210))
            draw_n.ellipse([hx + 22, hy - 6, hx + 42, hy + 6], fill=(255, 250, 210))
        night_img.save(night_dir / f"synth_night_{idx:03d}.jpg", format="JPEG", quality=92)

    return day_dir, night_dir


def _save_checkpoint(
    path: Path,
    epoch: int,
    net_g: CUTGenerator,
    net_d: PatchGANDiscriminator,
    net_f: PatchSampleF,
    opt_g: torch.optim.Optimizer,
    opt_d: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    cut_cfg: Mapping[str, Any],
    history: list[dict[str, float]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "net_g_state": net_g.state_dict(),
            "net_d_state": net_d.state_dict(),
            "net_f_state": net_f.state_dict(),
            "opt_g_state": opt_g.state_dict(),
            "opt_d_state": opt_d.state_dict(),
            "scaler_state": scaler.state_dict(),
            "cut_cfg": dict(cut_cfg),
            "history": history,
        },
        path,
    )


def train_cut(
    config: Mapping[str, Any],
    day_dir: Path | str,
    night_dir: Path | str,
    output_dir: Path | str,
    epochs_override: int | None = None,
    batch_size_override: int | None = None,
    num_workers: int = 0,
    resume_path: Path | str | None = None,
    save_every: int = 5,
    use_amp: bool | None = None,
    device_str: str | None = None,
    max_samples: int | None = None,
    max_steps_per_epoch: int | None = None,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Train CUT generator, PatchGAN discriminator, and PatchSampleF MLP."""
    cut_cfg = dict(config["cut"])
    seed = int(config.get("project", {}).get("seed", 42))
    set_seed(seed)

    if device_str is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    amp_enabled = (device.type == "cuda") if use_amp is None else (bool(use_amp) and device.type == "cuda")

    crop_size = int(cut_cfg.get("crop_size", 256))
    infer_w = int(cut_cfg.get("infer_width", 640))
    infer_h = int(cut_cfg.get("infer_height", 360))
    epochs = int(cut_cfg.get("epochs", 50) if epochs_override is None else epochs_override)
    batch_size = int(cut_cfg.get("batch_size", 4) if batch_size_override is None else batch_size_override)
    lr = float(cut_cfg.get("lr", 2e-4))
    betas = tuple(float(b) for b in cut_cfg.get("betas", [0.5, 0.999]))

    nce_layers = list(cut_cfg.get("nce_layers", DEFAULT_NCE_LAYERS))
    nce_num_patches = int(cut_cfg.get("nce_num_patches", 256))
    nce_feat_dim = int(cut_cfg.get("nce_feat_dim", 256))
    nce_temperature = float(cut_cfg.get("nce_temperature", 0.07))
    lambda_gan = float(cut_cfg.get("lambda_gan", 1.0))
    lambda_nce = float(cut_cfg.get("lambda_nce", 1.0))
    lambda_idt = float(cut_cfg.get("lambda_idt", 1.0))

    train_ds = UnpairedDayNightDataset(
        day_dir=day_dir,
        night_dir=night_dir,
        crop_size=crop_size,
        horizontal_flip=True,
        max_samples=max_samples,
        seed=seed,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=min(batch_size, len(train_ds)),
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    preview_ds = DayInferenceDataset(
        image_dir=day_dir,
        target_width=infer_w,
        target_height=infer_h,
        max_samples=4,
    )
    preview_batch = torch.stack([preview_ds[i]["image"] for i in range(len(preview_ds))], dim=0)

    net_g = CUTGenerator(
        ngf=int(cut_cfg.get("ngf", 64)),
        num_res_blocks=int(cut_cfg.get("num_res_blocks", 6)),
    ).to(device)
    in_channels_list = net_g.get_feature_channels(nce_layers)
    net_d = PatchGANDiscriminator(ndf=int(cut_cfg.get("ndf", 64))).to(device)
    net_f = PatchSampleF(in_channels_list=in_channels_list, feat_dim=nce_feat_dim).to(device)

    init_weights(net_g)
    init_weights(net_d)
    init_weights(net_f)

    criterion_gan = LSGANLoss().to(device)
    criterion_nce = PatchNCELoss(temperature=nce_temperature).to(device)

    opt_g = torch.optim.Adam(
        list(net_g.parameters()) + list(net_f.parameters()),
        lr=lr,
        betas=betas,
    )
    opt_d = torch.optim.Adam(net_d.parameters(), lr=lr, betas=betas)

    decay_start = max(1, epochs // 2)
    sched_g = torch.optim.lr_scheduler.LambdaLR(opt_g, _linear_decay_lambda(epochs, decay_start))
    sched_d = torch.optim.lr_scheduler.LambdaLR(opt_d, _linear_decay_lambda(epochs, decay_start))
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    start_epoch = 1
    history: list[dict[str, float]] = []

    if resume_path is not None:
        ckpt = torch.load(Path(resume_path), map_location=device, weights_only=False)
        net_g.load_state_dict(ckpt["net_g_state"])
        net_d.load_state_dict(ckpt["net_d_state"])
        net_f.load_state_dict(ckpt["net_f_state"])
        opt_g.load_state_dict(ckpt["opt_g_state"])
        opt_d.load_state_dict(ckpt["opt_d_state"])
        if "scaler_state" in ckpt:
            scaler.load_state_dict(ckpt["scaler_state"])
        start_epoch = int(ckpt["epoch"]) + 1
        history = list(ckpt.get("history", []))

    out_root = Path(output_dir)
    ckpt_dir = out_root / "checkpoints"
    grids_dir = out_root / "grids"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    grids_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(start_epoch, epochs + 1):
        net_g.train()
        net_d.train()
        net_f.train()

        running = {"loss_d": 0.0, "loss_g_gan": 0.0, "loss_g_nce": 0.0, "loss_g_idt": 0.0, "loss_g_total": 0.0}
        steps = 0

        iterator = (
            tqdm(train_loader, desc=f"CUT Epoch {epoch}/{epochs}", unit="batch")
            if show_progress
            else train_loader
        )

        for batch in iterator:
            real_day = batch["day"].to(device, non_blocking=True)
            real_night = batch["night"].to(device, non_blocking=True)

            # 1) Forward pass through G
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                fake_night = net_g(real_day)
                idt_night = net_g(real_night) if lambda_idt > 0.0 else None

            # 2) Update Discriminator D
            _set_requires_grad(net_d, True)
            opt_d.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                pred_real = net_d(real_night)
                pred_fake = net_d(fake_night.detach())
                loss_d = 0.5 * (criterion_gan(pred_real, True) + criterion_gan(pred_fake, False))
            scaler.scale(loss_d).backward()
            scaler.step(opt_d)

            # 3) Update Generator G + PatchSampleF MLP
            _set_requires_grad(net_d, False)
            opt_g.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                pred_fake_g = net_d(fake_night)
                loss_g_gan = criterion_gan(pred_fake_g, True)
                loss_g_nce = compute_multilayer_nce_loss(
                    net_g=net_g,
                    net_f=net_f,
                    criterion_nce=criterion_nce,
                    src_img=real_day,
                    tgt_img=fake_night,
                    nce_layers=nce_layers,
                    num_patches=nce_num_patches,
                )
                if lambda_idt > 0.0 and idt_night is not None:
                    loss_g_idt = compute_multilayer_nce_loss(
                        net_g=net_g,
                        net_f=net_f,
                        criterion_nce=criterion_nce,
                        src_img=real_night,
                        tgt_img=idt_night,
                        nce_layers=nce_layers,
                        num_patches=nce_num_patches,
                    )
                    loss_nce_term = 0.5 * (lambda_nce * loss_g_nce + lambda_idt * loss_g_idt)
                else:
                    loss_g_idt = torch.zeros((), device=device)
                    loss_nce_term = lambda_nce * loss_g_nce

                loss_g_total = lambda_gan * loss_g_gan + loss_nce_term

            scaler.scale(loss_g_total).backward()
            scaler.step(opt_g)
            scaler.update()

            running["loss_d"] += float(loss_d.detach().item())
            running["loss_g_gan"] += float(loss_g_gan.detach().item())
            running["loss_g_nce"] += float(loss_g_nce.detach().item())
            running["loss_g_idt"] += float(loss_g_idt.detach().item())
            running["loss_g_total"] += float(loss_g_total.detach().item())
            steps += 1

            if max_steps_per_epoch is not None and steps >= max_steps_per_epoch:
                break

        sched_g.step()
        sched_d.step()

        epoch_metrics = {"epoch": epoch, "lr": float(opt_g.param_groups[0]["lr"])}
        for key, total_val in running.items():
            avg_val = total_val / max(1, steps)
            if not math.isfinite(avg_val):
                raise RuntimeError(f"Non-finite loss '{key}' at epoch {epoch}: {avg_val}")
            epoch_metrics[key] = avg_val
        history.append(epoch_metrics)

        grid_path = grids_dir / f"epoch_{epoch:03d}.png"
        save_day2night_grid(net_g, preview_batch, grid_path, device=device)

        _save_checkpoint(
            ckpt_dir / "latest.pt",
            epoch=epoch,
            net_g=net_g,
            net_d=net_d,
            net_f=net_f,
            opt_g=opt_g,
            opt_d=opt_d,
            scaler=scaler,
            cut_cfg=cut_cfg,
            history=history,
        )
        if save_every > 0 and (epoch % save_every == 0 or epoch == epochs):
            _save_checkpoint(
                ckpt_dir / f"epoch_{epoch:03d}.pt",
                epoch=epoch,
                net_g=net_g,
                net_d=net_d,
                net_f=net_f,
                opt_g=opt_g,
                opt_d=opt_d,
                scaler=scaler,
                cut_cfg=cut_cfg,
                history=history,
            )

        print(
            f"[Epoch {epoch:03d}/{epochs:03d}] "
            f"device={device.type} amp={amp_enabled} | "
            f"D={epoch_metrics['loss_d']:.4f} "
            f"G_gan={epoch_metrics['loss_g_gan']:.4f} "
            f"G_nce={epoch_metrics['loss_g_nce']:.4f} "
            f"G_idt={epoch_metrics['loss_g_idt']:.4f} "
            f"G_tot={epoch_metrics['loss_g_total']:.4f}"
        )

    history_path = out_root / "train_history.json"
    summary = {
        "device": str(device),
        "amp_enabled": amp_enabled,
        "crop_size": crop_size,
        "infer_size": [infer_w, infer_h],
        "nce_layers": nce_layers,
        "epochs": epochs,
        "batch_size": batch_size,
        "history": history,
        "latest_checkpoint": str(ckpt_dir / "latest.pt"),
        "last_grid": str(grids_dir / f"epoch_{epochs:03d}.png"),
    }
    history_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CUT (Day -> Night).")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--day-dir", type=Path, default=None, help="Path to day_train images.")
    parser.add_argument("--night-dir", type=Path, default=None, help="Path to night_train images.")
    parser.add_argument("--output-dir", type=Path, default=Path("results/cut_train"))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--no-amp", action="store_true", help="Disable AMP FP16 even on CUDA.")
    parser.add_argument("--device", type=str, default=None, help="Force device (e.g. 'cuda' or 'cpu').")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument(
        "--overfit-sanity",
        action="store_true",
        help="Run a quick sanity check on 10 synthetic 640x360 images if data dirs are omitted.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run only 1 epoch with 2 steps to validate the training loop.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    config = load_config(args.config)
    processed_root = Path(config.get("paths", {}).get("processed_root", "data/bdd100k_processed"))

    if args.day_dir is not None and args.night_dir is not None:
        day_dir, night_dir = args.day_dir, args.night_dir
    elif args.overfit_sanity or args.dry_run:
        synth_root = args.output_dir / "synthetic_data"
        day_dir, night_dir = create_synthetic_sanity_dataset(
            synth_root,
            num_images=10,
            width=int(config["cut"].get("infer_width", 640)),
            height=int(config["cut"].get("infer_height", 360)),
            seed=int(config.get("project", {}).get("seed", 42)),
        )
    else:
        day_dir = processed_root / "images" / "day_train"
        night_dir = processed_root / "images" / "night_train"

    epochs = args.epochs
    max_steps = None
    if args.dry_run:
        epochs = 1 if epochs is None else epochs
        max_steps = 2
    elif args.overfit_sanity and epochs is None:
        epochs = 5

    summary = train_cut(
        config=config,
        day_dir=day_dir,
        night_dir=night_dir,
        output_dir=args.output_dir,
        epochs_override=epochs,
        batch_size_override=args.batch_size,
        num_workers=args.num_workers,
        resume_path=args.resume,
        save_every=args.save_every,
        use_amp=(False if args.no_amp else None),
        device_str=args.device,
        max_samples=args.max_samples,
        max_steps_per_epoch=max_steps,
    )
    print(
        f"CUT training complete. Checkpoint: {summary['latest_checkpoint']} | "
        f"Grid: {summary['last_grid']}"
    )


if __name__ == "__main__":
    main()
