"""Tests for J3: 640x360 inference, ONNX export/parity, latency benchmark, and FID/LPIPS/SSIM."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch
import torch.nn as nn

from src.cut.infer_cut import (
    benchmark_latency,
    export_generator_onnx,
    infer_directory,
    load_generator_from_checkpoint,
    verify_onnx_parity,
)
from src.cut.metrics import (
    compute_fid,
    compute_lpips,
    compute_ssim,
    evaluate_cut_metrics,
    pil_to_float01_hwc,
    pil_to_lpips_tensor,
    pil_to_uint8_chw,
)
from src.cut.networks import CUTGenerator


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SANITY_CKPT = PROJECT_ROOT / "results" / "cut_sanity" / "checkpoints" / "latest.pt"


def _write_test_images(directory: Path, specs: list[tuple[str, tuple[int, int, int]]], size: tuple[int, int] = (640, 360)) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for idx, (filename, base_color) in enumerate(specs):
        arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
        arr[:, :, 0] = base_color[0]
        arr[:, :, 1] = base_color[1]
        arr[:, :, 2] = base_color[2]
        # Add deterministic spatial texture so SSIM/LPIPS/FID see meaningful content.
        x_start = 40 + idx * 30
        arr[80:220, x_start : x_start + 120] = (255 - base_color[0], 200, 50)
        Image.fromarray(arr, mode="RGB").save(directory / filename)


class _TinyFeatureExtractor(nn.Module):
    """Offline 64-D feature extractor for fast unit-test FID checks."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(3 * 4 * 4, 64),
        )
        with torch.no_grad():
            torch.manual_seed(0)
            nn.init.orthogonal_(self.net[2].weight)
            nn.init.zeros_(self.net[2].bias)
        self.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Match TorchMetrics FID contract: expects uint8 [0, 255] when normalize=False.
        assert x.dtype == torch.uint8
        return self.net(x.float() / 255.0)


def _get_test_generator_or_ckpt(tmp_path: Path) -> tuple[CUTGenerator, Path]:
    if SANITY_CKPT.is_file():
        net_g, _ = load_generator_from_checkpoint(SANITY_CKPT, device="cpu")
        return net_g, SANITY_CKPT
    net_g = CUTGenerator(ngf=16, num_res_blocks=6).eval()
    ckpt_path = tmp_path / "temp_cut.pt"
    torch.save({"net_g_state": net_g.state_dict(), "cut_cfg": {"ngf": 16, "num_res_blocks": 6}}, ckpt_path)
    return net_g, ckpt_path


def test_infer_directory_640x360_preserves_filenames(tmp_path: Path) -> None:
    _, ckpt_path = _get_test_generator_or_ckpt(tmp_path)
    net_g, _ = load_generator_from_checkpoint(ckpt_path, device="cpu")

    in_dir = tmp_path / "day_in"
    out_dir = tmp_path / "fake_out"
    expected_names = ["scene_001.jpg", "scene_002.png", "scene_003.jpeg"]
    _write_test_images(
        in_dir,
        [
            ("scene_001.jpg", (120, 170, 220)),
            ("scene_002.png", (100, 150, 200)),
            ("scene_003.jpeg", (140, 180, 210)),
        ],
    )

    summary = infer_directory(
        net_g=net_g,
        input_dir=in_dir,
        output_dir=out_dir,
        width=640,
        height=360,
        batch_size=2,
        device_str="cpu",
        use_amp=False,
        show_progress=False,
    )

    assert summary["num_images"] == len(expected_names)
    assert sorted(summary["filenames"]) == sorted(expected_names)
    for name in expected_names:
        out_file = out_dir / name
        assert out_file.is_file()
        with Image.open(out_file) as im:
            assert im.size == (640, 360)


def test_onnx_export_and_numerical_parity_256_and_640x360(tmp_path: Path) -> None:
    net_g = CUTGenerator(ngf=16, num_res_blocks=6).eval()
    onnx_path = tmp_path / "cut_gen.onnx"
    export_generator_onnx(net_g, onnx_path=onnx_path, opset_version=17, dummy_size=(360, 640))
    assert onnx_path.is_file() and onnx_path.stat().st_size > 0

    parity = verify_onnx_parity(
        net_g=net_g,
        onnx_path=onnx_path,
        test_shapes=((1, 3, 256, 256), (1, 3, 360, 640)),
        atol=1e-3,
    )
    assert parity["all_passed"] is True
    assert len(parity["checks"]) == 2
    for chk in parity["checks"]:
        assert chk["max_abs_diff"] < 1e-3


def test_latency_benchmark_json_export(tmp_path: Path) -> None:
    net_g = CUTGenerator(ngf=16, num_res_blocks=6).eval()
    onnx_path = tmp_path / "cut_bench.onnx"
    export_generator_onnx(net_g, onnx_path=onnx_path, opset_version=17, dummy_size=(360, 640))

    json_path = tmp_path / "latency.json"
    report = benchmark_latency(
        net_g=net_g,
        onnx_path=onnx_path,
        height=360,
        width=640,
        batch_size=1,
        warmup=1,
        runs=3,
        device_str="cpu",
        use_amp=False,
        output_json=json_path,
    )

    assert json_path.is_file()
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    for backend in ("pytorch", "onnxruntime"):
        assert backend in loaded
        for key in ("mean_ms", "p50_ms", "p95_ms", "fps"):
            assert loaded[backend][key] > 0.0
    assert report["input_shape"] == [1, 3, 360, 640]


def test_format_helpers_and_ssim_lpips_fid_smoke(tmp_path: Path) -> None:
    sample_img = Image.new("RGB", (64, 64), color=(0, 128, 255))

    u8 = pil_to_uint8_chw(sample_img)
    assert u8.dtype == torch.uint8 and u8.shape == (3, 64, 64)
    assert u8[:, 0, 0].tolist() == [0, 128, 255]

    lp = pil_to_lpips_tensor(sample_img)
    assert lp.dtype == torch.float32 and lp.shape == (3, 64, 64)
    assert lp.min().item() == pytest.approx(-1.0, abs=1e-5)
    assert lp.max().item() == pytest.approx(1.0, abs=1e-5)

    fl = pil_to_float01_hwc(sample_img)
    assert fl.dtype == np.float32 and fl.shape == (64, 64, 3)
    assert fl.min() == pytest.approx(0.0, abs=1e-5)
    assert fl.max() == pytest.approx(1.0, abs=1e-5)

    dir_a = tmp_path / "a"
    dir_same = tmp_path / "same"
    dir_diff = tmp_path / "diff"
    specs_a = [(f"img_{i}.png", (180 + i * 5, 190, 210)) for i in range(3)]
    specs_diff = [(f"img_{i}.png", (15 + i * 10, 20, 40)) for i in range(3)]
    _write_test_images(dir_a, specs_a, size=(128, 128))
    _write_test_images(dir_same, specs_a, size=(128, 128))
    _write_test_images(dir_diff, specs_diff, size=(128, 128))

    ssim_same = compute_ssim(dir_a, dir_same)
    ssim_diff = compute_ssim(dir_a, dir_diff)
    assert ssim_same["mean"] == pytest.approx(1.0, abs=1e-5)
    assert ssim_diff["mean"] < 0.9

    lpips_same = compute_lpips(dir_a, dir_same, net="alex", device_str="cpu", pretrained=False, pnet_rand=True)
    lpips_diff = compute_lpips(dir_a, dir_diff, net="alex", device_str="cpu", pretrained=False, pnet_rand=True)
    assert lpips_same["mean"] == pytest.approx(0.0, abs=1e-5)
    # With pretrained=False (uncalibrated random linear heads), LPIPS can be signed; verify non-zero finite output.
    assert np.isfinite(lpips_diff["mean"])
    assert abs(lpips_diff["mean"]) > 1e-4

    extractor = _TinyFeatureExtractor()
    fid_same = compute_fid(dir_same, dir_a, feature=extractor, batch_size=2, device_str="cpu")
    fid_diff = compute_fid(dir_diff, dir_a, feature=extractor, batch_size=2, device_str="cpu")
    assert fid_same["value"] == pytest.approx(0.0, abs=1e-3)
    assert fid_diff["value"] > 0.0

    # Fewer than 2 images must raise ValueError.
    tiny_dir = tmp_path / "tiny"
    _write_test_images(tiny_dir, [("only_one.png", (100, 100, 100))], size=(64, 64))
    with pytest.raises(ValueError, match="at least 2 images"):
        compute_fid(tiny_dir, dir_a, feature=extractor, device_str="cpu")

    # End-to-end evaluate_cut_metrics JSON export.
    metrics_json = tmp_path / "cut_metrics.json"
    report = evaluate_cut_metrics(
        fake_dir=dir_diff,
        day_dir=dir_a,
        real_night_dir=dir_a,
        output_json=metrics_json,
        device_str="cpu",
        lpips_pretrained=False,
        lpips_pnet_rand=True,
        fid_feature=extractor,
    )
    assert metrics_json.is_file()
    assert set(report["metrics"].keys()) == {"ssim", "lpips", "fid"}
