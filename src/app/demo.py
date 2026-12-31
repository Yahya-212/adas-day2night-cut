"""Interactive Gradio demo for adas-day2night-cut.

Pipeline:
1. Upload a daytime driving image (resized cleanly to 640x360, exact 16:9).
2. Translate Day -> Night using CUT (ONNX Runtime preferred, PyTorch checkpoint fallback).
   If no trained CUT weights exist locally, falls back cleanly to the photometric
   augmentation pipeline with an explicit demo-fallback banner.
3. Run side-by-side YOLOv8n detection comparison:
   - Baseline (Exp 1: trained on day_train only)
   - CUT + 2D Filter (Exp 4: trained on day_train + filtered fake_night)
   Displays latency (ms/frame) and per-class ADAS detection counts.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageDraw
import torch

from src.cut.infer_cut import load_generator_from_checkpoint
from src.data.dataset import denormalize_tensor
from src.data.prepare_bdd100k import ADAS_CLASSES, load_config
from src.detection.classical_night_aug import apply_classical_night_aug
from src.detection.evaluate_night import CLASS_COLORS


DEFAULT_CUT_CKPT = Path("results/cut_train/checkpoints/latest.pt")
DEFAULT_CUT_ONNX = Path("results/cut_generator.onnx")
DEFAULT_YOLO_BASELINE = Path("runs/ablation/exp1_day_only_seed42/weights/best.pt")
DEFAULT_YOLO_FILTERED = Path("runs/ablation/exp4_cut_filtered_seed42/weights/best.pt")


def _draw_detection_panel(
    img: Image.Image,
    boxes: Sequence[dict[str, Any]],
    title: str,
    classes: Sequence[str],
    latency_ms: float | None = None,
    missing_message: str | None = None,
) -> Image.Image:
    """Render bounding boxes or a clean missing-checkpoint notice on top of a 640x360 frame."""
    panel = img.convert("RGB").copy()
    draw = ImageDraw.Draw(panel)

    header = title if latency_ms is None else f"{title} | {latency_ms:.1f} ms | {len(boxes)} obj"
    draw.rectangle([0, 0, panel.width, 28], fill=(15, 23, 42))
    draw.text((8, 7), header, fill=(248, 250, 252))

    if missing_message is not None:
        overlay = Image.new("RGBA", panel.size, (15, 23, 42, 165))
        base = panel.convert("RGBA")
        merged = Image.alpha_composite(base, overlay).convert("RGB")
        mdraw = ImageDraw.Draw(merged)
        mdraw.rectangle([0, 0, merged.width, 28], fill=(15, 23, 42))
        mdraw.text((8, 7), header, fill=(248, 250, 252))
        y = merged.height // 2 - 22
        for line in missing_message.splitlines():
            mdraw.text((24, y), line, fill=(254, 240, 138))
            y += 18
        return merged

    for det in boxes:
        x1, y1, x2, y2 = (int(round(v)) for v in det["xyxy"])
        cls_id = int(det["cls_id"])
        conf = float(det.get("conf", 1.0))
        color = CLASS_COLORS[cls_id % len(CLASS_COLORS)]
        cls_name = classes[cls_id] if 0 <= cls_id < len(classes) else str(cls_id)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        draw.text((x1 + 2, max(30, y1 - 12)), f"{cls_name} {conf:.2f}", fill=color)
    return panel


class DemoPipeline:
    """Self-contained inference wrapper gracefully handling missing local checkpoints."""

    def __init__(
        self,
        cut_checkpoint: Path | str | None = DEFAULT_CUT_CKPT,
        cut_onnx: Path | str | None = DEFAULT_CUT_ONNX,
        yolo_baseline: Path | str | None = DEFAULT_YOLO_BASELINE,
        yolo_filtered: Path | str | None = DEFAULT_YOLO_FILTERED,
        classes: Sequence[str] = ADAS_CLASSES,
        target_width: int = 640,
        target_height: int = 360,
        device: str | None = None,
    ) -> None:
        self.classes = list(classes)
        self.target_width = int(target_width)
        self.target_height = int(target_height)
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.expected_paths = {
            "cut_onnx": str(cut_onnx) if cut_onnx is not None else str(DEFAULT_CUT_ONNX),
            "cut_checkpoint": str(cut_checkpoint) if cut_checkpoint is not None else str(DEFAULT_CUT_CKPT),
            "yolo_baseline": str(yolo_baseline) if yolo_baseline is not None else str(DEFAULT_YOLO_BASELINE),
            "yolo_filtered": str(yolo_filtered) if yolo_filtered is not None else str(DEFAULT_YOLO_FILTERED),
        }

        self.cut_backend = "fallback_photometric"
        self.cut_source = "classical_night_aug (no trained CUT weights found)"
        self._cut_torch: torch.nn.Module | None = None
        self._cut_ort: Any = None
        self._cut_ort_input_name: str | None = None

        if cut_onnx is not None and Path(cut_onnx).is_file():
            import onnxruntime as ort

            available = ort.get_available_providers()
            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if self.device.type == "cuda" and "CUDAExecutionProvider" in available
                else ["CPUExecutionProvider"]
            )
            self._cut_ort = ort.InferenceSession(str(cut_onnx), providers=providers)
            self._cut_ort_input_name = self._cut_ort.get_inputs()[0].name
            self.cut_backend = "onnxruntime"
            self.cut_source = f"{cut_onnx} ({self._cut_ort.get_providers()[0]})"
        elif cut_checkpoint is not None and Path(cut_checkpoint).is_file():
            self._cut_torch, _ = load_generator_from_checkpoint(cut_checkpoint, device=self.device)
            self.cut_backend = "pytorch"
            self.cut_source = f"{cut_checkpoint} ({self.device})"

        self._yolo_baseline = self._try_load_yolo(yolo_baseline)
        self._yolo_filtered = self._try_load_yolo(yolo_filtered)

    @staticmethod
    def _try_load_yolo(weights_path: Path | str | None) -> Any:
        if weights_path is None or not Path(weights_path).is_file():
            return None
        from ultralytics import YOLO

        return YOLO(str(weights_path))

    def status_markdown(self) -> str:
        """Return a concise status table describing loaded vs missing checkpoints."""
        cut_status = (
            f"Loaded (`{self.cut_backend}` — `{self.cut_source}`)"
            if self.cut_backend != "fallback_photometric"
            else (
                f"**DEMO FALLBACK** (`classical_night_aug.py`). "
                f"Expected CUT weights at `{self.expected_paths['cut_onnx']}` "
                f"or `{self.expected_paths['cut_checkpoint']}`."
            )
        )
        base_status = (
            f"Loaded (`{self.expected_paths['yolo_baseline']}`)"
            if self._yolo_baseline is not None
            else f"Missing — expected `{self.expected_paths['yolo_baseline']}`"
        )
        filt_status = (
            f"Loaded (`{self.expected_paths['yolo_filtered']}`)"
            if self._yolo_filtered is not None
            else f"Missing — expected `{self.expected_paths['yolo_filtered']}`"
        )
        return (
            "| Component | Status |\n"
            "| :--- | :--- |\n"
            f"| CUT Translator (Day → Night) | {cut_status} |\n"
            f"| YOLOv8n Baseline (Exp 1) | {base_status} |\n"
            f"| YOLOv8n CUT + 2D Filter (Exp 4) | {filt_status} |"
        )

    def _prepare_640x360(self, pil_img: Image.Image) -> Image.Image:
        rgb = pil_img.convert("RGB")
        if rgb.size != (self.target_width, self.target_height):
            rgb = rgb.resize((self.target_width, self.target_height), Image.Resampling.BICUBIC)
        return rgb

    @torch.no_grad()
    def translate_day_to_night(self, pil_img: Image.Image) -> tuple[Image.Image, float, str]:
        """Translate a daytime image into 640x360 night view and measure latency (ms)."""
        img_640 = self._prepare_640x360(pil_img)

        if self.cut_backend == "onnxruntime" and self._cut_ort is not None and self._cut_ort_input_name is not None:
            arr = (np.asarray(img_640, dtype=np.float32) / 255.0) * 2.0 - 1.0
            inp = np.transpose(arr, (2, 0, 1))[None, ...]
            t0 = time.perf_counter()
            out = self._cut_ort.run(None, {self._cut_ort_input_name: inp})[0][0]
            latency_ms = (time.perf_counter() - t0) * 1000.0
            out_01 = np.clip((out + 1.0) * 0.5, 0.0, 1.0)
            out_u8 = (np.transpose(out_01, (1, 2, 0)) * 255.0).round().astype(np.uint8)
            return Image.fromarray(out_u8, mode="RGB"), latency_ms, "ONNX Runtime"

        if self.cut_backend == "pytorch" and self._cut_torch is not None:
            arr = (np.asarray(img_640, dtype=np.float32) / 255.0) * 2.0 - 1.0
            tensor = torch.from_numpy(arr.copy()).permute(2, 0, 1).unsqueeze(0).to(self.device)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            t0 = time.perf_counter()
            fake = self._cut_torch(tensor)[0]
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            out_01 = denormalize_tensor(fake.detach().float().cpu())
            out_u8 = (out_01.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
            return Image.fromarray(out_u8, mode="RGB"), latency_ms, f"PyTorch ({self.device.type})"

        # Clean offline fallback when no trained CUT weights exist locally.
        arr_u8 = np.asarray(img_640, dtype=np.uint8)
        t0 = time.perf_counter()
        aug_u8 = apply_classical_night_aug(arr_u8, seed=42)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return Image.fromarray(aug_u8, mode="RGB"), latency_ms, "DEMO FALLBACK (photometric aug)"

    def _run_yolo(self, model: Any, pil_img: Image.Image, conf: float) -> tuple[list[dict[str, Any]], float]:
        t0 = time.perf_counter()
        result = model.predict(
            source=np.asarray(pil_img, dtype=np.uint8),
            imgsz=640,
            conf=float(conf),
            verbose=False,
        )[0]
        latency_ms = (time.perf_counter() - t0) * 1000.0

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
        return boxes, latency_ms

    def _format_counts(self, boxes: Sequence[dict[str, Any]]) -> str:
        if not boxes:
            return "none"
        counts = Counter(
            self.classes[int(b["cls_id"])] if 0 <= int(b["cls_id"]) < len(self.classes) else str(b["cls_id"])
            for b in boxes
        )
        return ", ".join(f"{name}: {cnt}" for name, cnt in sorted(counts.items()))

    def run_comparison(
        self,
        pil_img: Image.Image,
        conf: float = 0.25,
        skip_translation: bool = False,
    ) -> tuple[Image.Image, Image.Image, Image.Image, str]:
        """Run Day->Night translation plus side-by-side YOLOv8n comparison."""
        if pil_img is None:
            raise ValueError("Please upload a road driving image first.")

        if skip_translation:
            night_img = self._prepare_640x360(pil_img)
            cut_ms = 0.0
            cut_label = "skipped (input marked as night)"
        else:
            night_img, cut_ms, cut_label = self.translate_day_to_night(pil_img)

        summary_lines = [
            f"- **CUT Translation (`640×360`)**: `{cut_ms:.1f} ms` ({cut_label})",
        ]

        if self._yolo_baseline is not None:
            base_boxes, base_ms = self._run_yolo(self._yolo_baseline, night_img, conf=conf)
            base_panel = _draw_detection_panel(
                night_img, base_boxes, "YOLOv8n Baseline (Exp 1)", self.classes, latency_ms=base_ms
            )
            summary_lines.append(
                f"- **Exp 1 Baseline**: `{base_ms:.1f} ms`, **{len(base_boxes)}** detections ({self._format_counts(base_boxes)})"
            )
        else:
            base_panel = _draw_detection_panel(
                night_img,
                [],
                "YOLOv8n Baseline (Exp 1)",
                self.classes,
                missing_message=(
                    "Checkpoint not loaded (Exp 1 Baseline).\n"
                    f"Expected:\n{self.expected_paths['yolo_baseline']}"
                ),
            )
            summary_lines.append(
                f"- **Exp 1 Baseline**: checkpoint missing (`{self.expected_paths['yolo_baseline']}`)"
            )

        if self._yolo_filtered is not None:
            filt_boxes, filt_ms = self._run_yolo(self._yolo_filtered, night_img, conf=conf)
            filt_panel = _draw_detection_panel(
                night_img, filt_boxes, "YOLOv8n CUT+2D Filter (Exp 4)", self.classes, latency_ms=filt_ms
            )
            summary_lines.append(
                f"- **Exp 4 CUT + 2D Filter**: `{filt_ms:.1f} ms`, **{len(filt_boxes)}** detections ({self._format_counts(filt_boxes)})"
            )
        else:
            filt_panel = _draw_detection_panel(
                night_img,
                [],
                "YOLOv8n CUT+2D Filter (Exp 4)",
                self.classes,
                missing_message=(
                    "Checkpoint not loaded (Exp 4 CUT+2D Filter).\n"
                    f"Expected:\n{self.expected_paths['yolo_filtered']}"
                ),
            )
            summary_lines.append(
                f"- **Exp 4 CUT + 2D Filter**: checkpoint missing (`{self.expected_paths['yolo_filtered']}`)"
            )

        return night_img, base_panel, filt_panel, "\n".join(summary_lines)


def build_gradio_app(pipeline: DemoPipeline) -> Any:
    """Build the Gradio Blocks web UI without launching a server."""
    import gradio as gr

    with gr.Blocks(title="adas-day2night-cut — ADAS Day→Night Demo") as demo:
        gr.Markdown(
            "# `adas-day2night-cut` — Day → Night Translation & ADAS Detection\n"
            "Upload a daytime driving image to translate it at **640×360 (16:9)** using **CUT** "
            "and compare **YOLOv8n Baseline (Exp 1)** vs **YOLOv8n CUT + 2D Filter (Exp 4)**."
        )
        gr.Markdown(pipeline.status_markdown())

        with gr.Row():
            with gr.Column(scale=1):
                in_image = gr.Image(type="pil", label="Input Road Image (Day or Night)")
                conf_slider = gr.Slider(
                    minimum=0.05,
                    maximum=0.90,
                    value=0.25,
                    step=0.05,
                    label="YOLO Confidence Threshold",
                )
                skip_cut = gr.Checkbox(
                    value=False,
                    label="Input is already a night scene (skip CUT translation)",
                )
                run_btn = gr.Button("Run Translation & Detection", variant="primary")
            with gr.Column(scale=1):
                out_night = gr.Image(type="pil", label="Translated Night Image (640×360)")

        with gr.Row():
            out_base = gr.Image(type="pil", label="Exp 1 — YOLOv8n Baseline")
            out_filt = gr.Image(type="pil", label="Exp 4 — YOLOv8n CUT + 2D Filter")

        out_summary = gr.Markdown(label="Latency & Detection Summary")

        run_btn.click(
            fn=pipeline.run_comparison,
            inputs=[in_image, conf_slider, skip_cut],
            outputs=[out_night, out_base, out_filt, out_summary],
        )

    return demo


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch Gradio demo for adas-day2night-cut.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--cut-checkpoint", type=Path, default=DEFAULT_CUT_CKPT)
    parser.add_argument("--cut-onnx", type=Path, default=DEFAULT_CUT_ONNX)
    parser.add_argument("--yolo-baseline", type=Path, default=DEFAULT_YOLO_BASELINE)
    parser.add_argument("--yolo-filtered", type=Path, default=DEFAULT_YOLO_FILTERED)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    config = load_config(args.config)
    classes = list(config.get("data", {}).get("classes", ADAS_CLASSES))
    width = int(config.get("cut", {}).get("infer_width", 640))
    height = int(config.get("cut", {}).get("infer_height", 360))

    pipeline = DemoPipeline(
        cut_checkpoint=args.cut_checkpoint,
        cut_onnx=args.cut_onnx,
        yolo_baseline=args.yolo_baseline,
        yolo_filtered=args.yolo_filtered,
        classes=classes,
        target_width=width,
        target_height=height,
        device=args.device,
    )
    app = build_gradio_app(pipeline)
    app.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
