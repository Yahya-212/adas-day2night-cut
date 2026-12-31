"""CUT full-frame 640x360 inference, ONNX export, parity check, and latency benchmark."""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image
import torch
from torch.utils.data import DataLoader

from src.cut.networks import CUTGenerator
from src.data.dataset import DayInferenceDataset, denormalize_tensor
from src.data.prepare_bdd100k import load_config

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **_kwargs):
        return iterable


def load_generator_from_checkpoint(
    checkpoint_path: Path | str,
    device: torch.device | str = "cpu",
    config: Mapping[str, Any] | None = None,
) -> tuple[CUTGenerator, dict[str, Any]]:
    """Load a ``CUTGenerator`` in eval mode from a training checkpoint."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    dev = torch.device(device)
    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
    cut_cfg = dict(ckpt.get("cut_cfg") or (config["cut"] if config is not None else {}))
    ngf = int(cut_cfg.get("ngf", 64))
    num_res_blocks = int(cut_cfg.get("num_res_blocks", 6))

    net_g = CUTGenerator(ngf=ngf, num_res_blocks=num_res_blocks)
    state_dict = ckpt["net_g_state"] if "net_g_state" in ckpt else ckpt
    net_g.load_state_dict(state_dict)
    net_g.to(dev).eval()
    return net_g, cut_cfg


def _tensor_to_pil(tensor_chw: torch.Tensor) -> Image.Image:
    """Convert a normalized CHW tensor in [-1, 1] to an RGB PIL image."""
    img_01 = denormalize_tensor(tensor_chw.detach().float().cpu())
    arr = (img_01.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


@torch.no_grad()
def infer_directory(
    net_g: CUTGenerator,
    input_dir: Path | str,
    output_dir: Path | str,
    width: int = 640,
    height: int = 360,
    batch_size: int = 4,
    num_workers: int = 0,
    device_str: str | None = None,
    use_amp: bool | None = None,
    max_samples: int | None = None,
    jpeg_quality: int = 95,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Run batched full-frame CUT inference preserving exact source filenames."""
    if device_str is None:
        device = next(net_g.parameters()).device
    else:
        device = torch.device(device_str)
    amp_enabled = (device.type == "cuda") if use_amp is None else (bool(use_amp) and device.type == "cuda")

    net_g.to(device).eval()
    dataset = DayInferenceDataset(
        image_dir=input_dir,
        target_width=width,
        target_height=height,
        max_samples=max_samples,
    )
    loader = DataLoader(
        dataset,
        batch_size=min(batch_size, len(dataset)),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    saved_files: list[str] = []

    iterator = tqdm(loader, desc="CUT Inference", unit="batch") if show_progress else loader
    for batch in iterator:
        imgs = batch["image"].to(device, non_blocking=True)
        src_paths = batch["path"]
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            fake = net_g(imgs)

        for idx, src_path in enumerate(src_paths):
            filename = Path(src_path).name
            dst_path = out_root / filename
            pil_img = _tensor_to_pil(fake[idx])
            suffix = dst_path.suffix.lower()
            if suffix in {".jpg", ".jpeg"}:
                pil_img.save(dst_path, format="JPEG", quality=jpeg_quality)
            else:
                pil_img.save(dst_path)
            saved_files.append(filename)

    return {
        "input_dir": str(input_dir),
        "output_dir": str(out_root),
        "width": int(width),
        "height": int(height),
        "num_images": len(saved_files),
        "device": str(device),
        "amp_enabled": amp_enabled,
        "filenames": saved_files,
    }


def export_generator_onnx(
    net_g: CUTGenerator,
    onnx_path: Path | str,
    opset_version: int = 17,
    dummy_size: tuple[int, int] = (360, 640),
) -> Path:
    """Export ``CUTGenerator`` to ONNX (FP32 CPU) with dynamic batch, height, width."""
    out_path = Path(onnx_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    original_device = next(net_g.parameters()).device
    was_training = net_g.training
    cpu_model = net_g.cpu().eval()

    try:
        dummy_h, dummy_w = dummy_size
        dummy_input = torch.randn(1, 3, dummy_h, dummy_w, dtype=torch.float32)

        export_kwargs: dict[str, Any] = {
            "export_params": True,
            "opset_version": int(opset_version),
            "do_constant_folding": True,
            "input_names": ["input"],
            "output_names": ["output"],
            "dynamic_axes": {
                "input": {0: "batch", 2: "height", 3: "width"},
                "output": {0: "batch", 2: "height", 3: "width"},
            },
        }
        sig_params = inspect.signature(torch.onnx.export).parameters
        if "dynamo" in sig_params:
            export_kwargs["dynamo"] = False

        with torch.no_grad():
            torch.onnx.export(cpu_model, dummy_input, str(out_path), **export_kwargs)
    finally:
        net_g.to(original_device)
        if was_training:
            net_g.train()

    onnx_model = onnx.load(str(out_path))
    onnx.checker.check_model(onnx_model)
    return out_path


def _select_ort_providers(prefer_cuda: bool = False) -> list[str]:
    available = ort.get_available_providers()
    if prefer_cuda and "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def verify_onnx_parity(
    net_g: CUTGenerator,
    onnx_path: Path | str,
    test_shapes: Sequence[tuple[int, int, int, int]] = ((1, 3, 256, 256), (1, 3, 360, 640)),
    atol: float = 1e-3,
    providers: Sequence[str] | None = None,
    seed: int = 42,
    raise_on_mismatch: bool = True,
) -> dict[str, Any]:
    """Check PyTorch vs ONNX Runtime numerical parity across multiple dynamic shapes."""
    original_device = next(net_g.parameters()).device
    was_training = net_g.training
    cpu_model = net_g.cpu().eval()

    active_providers = list(providers) if providers is not None else ["CPUExecutionProvider"]
    session = ort.InferenceSession(str(onnx_path), providers=active_providers)
    input_name = session.get_inputs()[0].name

    rng = torch.Generator(device="cpu").manual_seed(seed)
    results: list[dict[str, Any]] = []
    all_passed = True

    try:
        for shape in test_shapes:
            x = torch.randn(*shape, generator=rng, dtype=torch.float32).clamp(-1.0, 1.0)
            with torch.no_grad():
                pt_out = cpu_model(x).numpy()
            ort_out = session.run(None, {input_name: x.numpy()})[0]

            if pt_out.shape != ort_out.shape:
                raise AssertionError(f"Shape mismatch for {shape}: PyTorch={pt_out.shape}, ONNX={ort_out.shape}")

            abs_diff = np.abs(pt_out - ort_out)
            max_abs_diff = float(abs_diff.max())
            mean_abs_diff = float(abs_diff.mean())
            passed = max_abs_diff <= atol
            all_passed = all_passed and passed

            entry = {
                "shape": list(shape),
                "max_abs_diff": max_abs_diff,
                "mean_abs_diff": mean_abs_diff,
                "atol": float(atol),
                "passed": passed,
            }
            results.append(entry)

            if raise_on_mismatch and not passed:
                raise AssertionError(
                    f"ONNX parity failed for shape {shape}: "
                    f"max_abs_diff={max_abs_diff:.6e} > atol={atol:.6e}"
                )
    finally:
        net_g.to(original_device)
        if was_training:
            net_g.train()

    return {
        "onnx_path": str(onnx_path),
        "providers": session.get_providers(),
        "atol": float(atol),
        "all_passed": all_passed,
        "checks": results,
    }


def _summarize_timings(times_ms: Sequence[float]) -> dict[str, float]:
    arr = np.asarray(times_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    return {
        "mean_ms": mean_ms,
        "std_ms": float(arr.std()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "fps": (1000.0 / mean_ms) if mean_ms > 0.0 else 0.0,
    }


def benchmark_latency(
    net_g: CUTGenerator,
    onnx_path: Path | str | None = None,
    height: int = 360,
    width: int = 640,
    batch_size: int = 1,
    warmup: int = 10,
    runs: int = 50,
    device_str: str | None = None,
    use_amp: bool = False,
    output_json: Path | str | None = None,
    parity_report: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Benchmark PyTorch and ONNX Runtime latency (ms/frame and FPS) at 640x360."""
    if device_str is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    amp_enabled = bool(use_amp) and device.type == "cuda"

    original_device = next(net_g.parameters()).device
    was_training = net_g.training
    net_g.to(device).eval()

    shape = (batch_size, 3, height, width)
    x_torch = torch.randn(*shape, device=device, dtype=torch.float32)

    try:
        with torch.no_grad():
            for _ in range(max(0, warmup)):
                with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                    _ = net_g(x_torch)
            if device.type == "cuda":
                torch.cuda.synchronize(device)

            pt_times_ms: list[float] = []
            for _ in range(max(1, runs)):
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                    _ = net_g(x_torch)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                pt_times_ms.append((time.perf_counter() - t0) * 1000.0)
    finally:
        net_g.to(original_device)
        if was_training:
            net_g.train()

    report: dict[str, Any] = {
        "input_shape": list(shape),
        "warmup": int(warmup),
        "runs": int(runs),
        "pytorch": {
            "device": str(device),
            "amp_enabled": amp_enabled,
            **_summarize_timings(pt_times_ms),
        },
    }

    if onnx_path is not None:
        ort_providers = _select_ort_providers(prefer_cuda=(device.type == "cuda"))
        session = ort.InferenceSession(str(onnx_path), providers=ort_providers)
        input_name = session.get_inputs()[0].name
        x_np = x_torch.detach().cpu().numpy().astype(np.float32)

        for _ in range(max(0, warmup)):
            _ = session.run(None, {input_name: x_np})

        ort_times_ms: list[float] = []
        for _ in range(max(1, runs)):
            t0 = time.perf_counter()
            _ = session.run(None, {input_name: x_np})
            ort_times_ms.append((time.perf_counter() - t0) * 1000.0)

        report["onnxruntime"] = {
            "onnx_path": str(onnx_path),
            "providers": session.get_providers(),
            **_summarize_timings(ort_times_ms),
        }

    if parity_report is not None:
        report["onnx_parity"] = dict(parity_report)

    if output_json is not None:
        out_path = Path(output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CUT full-frame 640x360 inference, ONNX export, parity check, and latency benchmark."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to CUT checkpoint (.pt).")
    parser.add_argument("--input-dir", type=Path, default=None, help="Directory of daytime images to translate.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory to write fake_night images.")
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--no-amp", action="store_true", help="Disable AMP FP16 even on CUDA.")
    parser.add_argument("--device", type=str, default=None, help="Force device ('cuda' or 'cpu').")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--export-onnx", type=Path, default=None, help="Path to export ONNX generator.")
    parser.add_argument("--opset", type=int, default=None, help="ONNX opset version (default from config: 17).")
    parser.add_argument("--benchmark", action="store_true", help="Run latency benchmark at infer resolution.")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--benchmark-json", type=Path, default=Path("results/cut_latency_benchmark.json"))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    config = load_config(args.config)
    cut_cfg = config["cut"]

    width = int(args.width if args.width is not None else cut_cfg.get("infer_width", 640))
    height = int(args.height if args.height is not None else cut_cfg.get("infer_height", 360))
    opset = int(args.opset if args.opset is not None else cut_cfg.get("onnx_opset", 17))
    device_str = args.device if args.device is not None else ("cuda" if torch.cuda.is_available() else "cpu")

    net_g, _ = load_generator_from_checkpoint(args.checkpoint, device=device_str, config=config)

    if args.input_dir is not None:
        out_dir = args.output_dir if args.output_dir is not None else Path(config["paths"]["fake_night_dir"])
        summary = infer_directory(
            net_g=net_g,
            input_dir=args.input_dir,
            output_dir=out_dir,
            width=width,
            height=height,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device_str=device_str,
            use_amp=(False if args.no_amp else None),
            max_samples=args.max_samples,
        )
        print(
            f"Translated {summary['num_images']} images to {summary['output_dir']} "
            f"({summary['width']}x{summary['height']}, device={summary['device']}, amp={summary['amp_enabled']})."
        )

    parity_report: dict[str, Any] | None = None
    if args.export_onnx is not None:
        onnx_path = export_generator_onnx(
            net_g=net_g,
            onnx_path=args.export_onnx,
            opset_version=opset,
            dummy_size=(height, width),
        )
        parity_report = verify_onnx_parity(
            net_g=net_g,
            onnx_path=onnx_path,
            test_shapes=((1, 3, 256, 256), (1, 3, height, width)),
        )
        print(f"Exported ONNX (opset={opset}) to {onnx_path}. Parity checks:")
        for chk in parity_report["checks"]:
            print(
                f"  - shape={chk['shape']}: max_abs_diff={chk['max_abs_diff']:.6e}, "
                f"mean_abs_diff={chk['mean_abs_diff']:.6e}, passed={chk['passed']}"
            )

    if args.benchmark:
        report = benchmark_latency(
            net_g=net_g,
            onnx_path=args.export_onnx,
            height=height,
            width=width,
            batch_size=1,
            warmup=args.warmup,
            runs=args.runs,
            device_str=device_str,
            use_amp=(not args.no_amp and device_str.startswith("cuda")),
            output_json=args.benchmark_json,
            parity_report=parity_report,
        )
        pt = report["pytorch"]
        print(
            f"PyTorch ({pt['device']}, amp={pt['amp_enabled']}): "
            f"mean={pt['mean_ms']:.2f}ms p50={pt['p50_ms']:.2f}ms p95={pt['p95_ms']:.2f}ms fps={pt['fps']:.1f}"
        )
        if "onnxruntime" in report:
            ort_r = report["onnxruntime"]
            print(
                f"ONNX Runtime ({ort_r['providers']}): "
                f"mean={ort_r['mean_ms']:.2f}ms p50={ort_r['p50_ms']:.2f}ms "
                f"p95={ort_r['p95_ms']:.2f}ms fps={ort_r['fps']:.1f}"
            )
        print(f"Saved benchmark JSON to {args.benchmark_json}")


if __name__ == "__main__":
    main()
