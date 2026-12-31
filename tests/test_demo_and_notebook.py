"""Tests for J6: Gradio demo pipeline/UI and Colab Pro + Kaggle notebook JSON validity."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import re

from PIL import Image
import pytest
import torch

from src.app.demo import DemoPipeline, build_gradio_app
from src.cut.networks import CUTGenerator


PROJECT_ROOT = Path(__file__).resolve().parents[1]
COLAB_NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "colab_train_pipeline.ipynb"
KAGGLE_NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "kaggle_train_pipeline.ipynb"


def _load_notebook_source(nb_path: Path) -> tuple[dict, str]:
    assert nb_path.is_file(), f"Notebook not found: {nb_path}"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb.get("nbformat") == 4
    assert isinstance(nb.get("cells"), list) and len(nb["cells"]) >= 10
    joined_source = "\n".join("".join(cell.get("source", [])) for cell in nb["cells"])
    return nb, joined_source


def test_colab_notebook_is_valid_nbformat4() -> None:
    _, joined_source = _load_notebook_source(COLAB_NOTEBOOK_PATH)
    for marker in (
        "drive.mount",
        "/content/drive/MyDrive/adas-day2night-cut",
        "/content/data",
        "Yahya-212/adas-day2night-cut.git",
        "KAGGLE_API_TOKEN",
        "access_token",
        "getpass",
        "userdata",
        "kagglehub",
        "kaggle.json",
        "--resume",
        "src.data.prepare_bdd100k",
        "tests/test_no_leakage.py",
        "src.cut.train_cut",
        "src.cut.infer_cut",
        "src.cut.metrics",
        "src.mining.quality_filter",
        "src.mining.plot_2d_filter",
        "src.detection.classical_night_aug",
        "src.detection.train_ablation",
        "src.detection.evaluate_night",
    ):
        assert marker in joined_source, f"Missing expected marker '{marker}' in Colab notebook."
    assert "<your-username>" not in joined_source
    assert re.search(r"KGAT_[A-Za-z0-9_-]{10,}", joined_source) is None, "Secret Kaggle token found in notebook!"


def test_kaggle_notebook_is_valid_nbformat4() -> None:
    _, joined_source = _load_notebook_source(KAGGLE_NOTEBOOK_PATH)
    for marker in (
        "src.data.prepare_bdd100k",
        "tests/test_no_leakage.py",
        "src.cut.train_cut",
        "src.cut.infer_cut",
        "src.cut.metrics",
        "src.mining.quality_filter",
        "src.mining.plot_2d_filter",
        "src.detection.classical_night_aug",
        "src.detection.train_ablation",
        "src.detection.evaluate_night",
        "adas_day2night_cut_artifacts.zip",
    ):
        assert marker in joined_source, f"Missing expected pipeline step '{marker}' in Kaggle notebook."


def test_demo_pipeline_fallback_without_checkpoints(tmp_path: Path) -> None:
    pipeline = DemoPipeline(
        cut_checkpoint=tmp_path / "missing_cut.pt",
        cut_onnx=tmp_path / "missing_cut.onnx",
        yolo_baseline=tmp_path / "missing_base.pt",
        yolo_filtered=tmp_path / "missing_filt.pt",
        device="cpu",
    )
    assert pipeline.cut_backend == "fallback_photometric"
    status = pipeline.status_markdown()
    assert "DEMO FALLBACK" in status
    assert "missing_base.pt" in status
    assert "missing_filt.pt" in status

    sample = Image.new("RGB", (800, 450), color=(140, 175, 220))
    night_img, base_panel, filt_panel, summary = pipeline.run_comparison(sample, conf=0.25)

    for im in (night_img, base_panel, filt_panel):
        assert im.size == (640, 360)
    assert "CUT Translation" in summary
    assert "DEMO FALLBACK" in summary


def test_demo_pipeline_with_temp_cut_checkpoint(tmp_path: Path) -> None:
    net_g = CUTGenerator(ngf=16, num_res_blocks=6).eval()
    ckpt_path = tmp_path / "temp_cut.pt"
    torch.save({"net_g_state": net_g.state_dict(), "cut_cfg": {"ngf": 16, "num_res_blocks": 6}}, ckpt_path)

    pipeline = DemoPipeline(
        cut_checkpoint=ckpt_path,
        cut_onnx=tmp_path / "no_onnx.onnx",
        yolo_baseline=tmp_path / "no_base.pt",
        yolo_filtered=tmp_path / "no_filt.pt",
        device="cpu",
    )
    assert pipeline.cut_backend == "pytorch"

    sample = Image.new("RGB", (640, 360), color=(120, 160, 210))
    night_img, _, _, summary = pipeline.run_comparison(sample)
    assert night_img.size == (640, 360)
    assert "PyTorch" in summary


def test_build_gradio_app_if_installed(tmp_path: Path) -> None:
    if importlib.util.find_spec("gradio") is None:
        pytest.skip("gradio not installed")

    pipeline = DemoPipeline(
        cut_checkpoint=tmp_path / "missing_cut.pt",
        cut_onnx=tmp_path / "missing_cut.onnx",
        yolo_baseline=tmp_path / "missing_base.pt",
        yolo_filtered=tmp_path / "missing_filt.pt",
        device="cpu",
    )
    app = build_gradio_app(pipeline)
    assert app is not None
