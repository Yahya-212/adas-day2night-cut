# `adas-day2night-cut` — Data-Centric Day-to-Night Translation for ADAS Object Detection

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-ee4c2c.svg)](https://pytorch.org/)
[![ONNX Opset 17](https://img.shields.io/badge/ONNX-opset%2017-005CED.svg)](https://onnx.ai/)
[![Tests](https://img.shields.io/badge/pytest-automated%20guards-brightgreen.svg)](#verification--unit-tests)

A reproducible **Data-Centric Generative Vision** pipeline that bridges the **Day → Night domain gap** for ADAS object detection on **BDD100K**. It combines:
1. **Unpaired Day → Night Translation** via **CUT** (*Contrastive Unpaired Translation*) with a fully-convolutional ResNet generator and named PatchNCE blocks.
2. **2D Embedding Quality Mining** filtering synthetic images jointly on **geometric preservation** (**DINOv2** `dinov2_vits14`) and **nocturnal realism** (**OpenCLIP** `ViT-B-32` zero-shot).
3. **Fair Multi-Seed Detection Ablation** on **YOLOv8n** across 4 training regimes under a **strictly equal gradient-step budget** and **locked Ultralytics photometric hyperparameters**.

---

## Architecture Overview

```mermaid
flowchart LR
    A["BDD100K Train<br/>day_train (3000) & night_train (3000)<br/>640×360 (16:9)"] --> B["Stage 1: CUT GAN<br/>Train on 256×256 crops<br/>Full-frame 640×360 inference + ONNX"]
    B --> C["Generated fake_night<br/>(640×360, labels preserved)"]
    C --> D["Stage 2: 2D Quality Filter<br/>X: DINOv2 (448×252, ÷14, 16:9)<br/>Y: OpenCLIP zero-shot (night − day)"]
    D --> E["2D Scatter Plot +<br/>fake_night_filtered"]
    E --> F["Stage 3: YOLOv8n Ablation<br/>4 regimes × 3 seeds<br/>Equal gradient steps + locked HSV"]
    G["BDD100K Val (FROZEN)<br/>night_test (1000)<br/>ZERO data leakage"] --> F
    F --> H["Evaluation: mAP@50, mAP@50-95<br/>per class + FID/LPIPS/SSIM + ONNX"]
```

---

## Data Protocol & Zero Data Leakage

All images are resized cleanly from `1280×720` to **`640×360`** (exact 16:9 ratio, divisible by 8) using Lanczos resampling. Six key ADAS classes are retained: `car`, `pedestrian` (automatically aliasing BDD100K 2018's `person`), `truck`, `bus`, `traffic light`, and `traffic sign`.

| Split | Source | Volume | Allowed Usage |
| :--- | :--- | :---: | :--- |
| `day_train` | `train` (`daytime`) | 3,000 | CUT Domain A + YOLOv8n training |
| `night_train` | `train` (`night`) | 3,000 | CUT Domain B + 2D filter threshold calibration |
| `day_val` | `val` (`daytime`) | 500 | YOLOv8n checkpoint validation |
| **`night_test`** *(frozen)* | `val` (`night`) | **1,000** | **Final evaluation only** (`mAP`, `FID`). Never seen by CUT, the 2D filter, or YOLO training. |

`tests/test_no_leakage.py` enforces strictly empty pairwise intersections across all four splits, 1-to-1 image/label alignment, and manifest consistency.

---

## Key Technical Safeguards

1. **Named Semantic PatchNCE Blocks (`src/cut/networks.py` — `tests/test_nce_layers.py`)**
   Instead of fragile flat sequential indices, `CUTGenerator`'s encoder uses an `nn.ModuleDict` of complete semantic blocks (`stem`, `down1`, `down2`, `res_block_0…`). `encode_features()` validates that every requested layer is a `ConvBlock`, `DownBlock`, or `ResnetBlock` (never an isolated `InstanceNorm2d` or `ReLU`), guarantees zero `nn.Linear` layers, and checks channel alignment with `PatchSampleF`.
2. **Exact 16:9 DINOv2 Input (`src/mining/quality_filter.py` — `tests/test_dinov2_input.py`)**
   DINOv2 (`dinov2_vits14`, patch size 14) uses a dedicated transform resizing `640×360 → 448×252`: `448 = 32×14`, `252 = 18×14`, yielding `32 × 18 = 576` tokens with **exact 16:9 aspect ratio** and zero patch cropping while leaving on-disk images untouched at `640×360`.
3. **Equal Gradient-Step Budget & Locked HSV Control (`src/detection/train_ablation.py` — `tests/test_equal_budget.py`)**
   Because the four ablation regimes differ in dataset size (`3,000` vs `6,000` vs `~4,800`), a fixed epoch count would give CUT regimes 2× more updates. `compute_equal_budget_epochs(num_images, batch_size, target_steps)` equalizes total gradient steps across all regimes. All four regimes also share identical locked Ultralytics photometric defaults (`hsv_h=0.015`, `hsv_s=0.7`, `hsv_v=0.4`) so the only difference between **Exp 1** and **Exp 2** is `classical_night_aug.py`.

---

## Repository Structure

```text
adas-day2night-cut/
├── configs/
│   └── default.yaml                  # Splits, CUT, DINOv2 (448x252), thresholds, locked HSV & budget
├── src/
│   ├── data/
│   │   ├── prepare_bdd100k.py        # Multi-layout Kaggle BDD100K extractor (640x360, 0 leakage)
│   │   └── dataset.py                # Unpaired 256x256 crop dataset & 640x360 inference dataset
│   ├── cut/
│   │   ├── networks.py               # CUTGenerator (named blocks) + PatchGAN + PatchSampleF
│   │   ├── losses.py                 # LSGAN + AMP-safe float32 PatchNCE + Identity NCE
│   │   ├── train_cut.py              # AMP FP16 trainer, checkpoints, epoch grids, --overfit-sanity
│   │   ├── infer_cut.py              # Full-frame 640x360 inference, ONNX export, parity & latency
│   │   └── metrics.py                # FID (uint8), LPIPS ([-1,1]), SSIM ([0,1])
│   ├── mining/
│   │   ├── quality_filter.py         # DINOv2 (448x252) + OpenCLIP zero-shot 2D filter
│   │   └── plot_2d_filter.py         # 2D scatter plot & kept vs rejected thumbnail grid
│   ├── detection/
│   │   ├── classical_night_aug.py    # Photometric-only Exp 2 control (Albumentations)
│   │   ├── train_ablation.py         # 4 regimes × multi-seed equal-budget YOLOv8n runner
│   │   └── evaluate_night.py         # night_test evaluation, mean±std tables & side-by-side overlays
│   └── app/
│       └── demo.py                   # Interactive Gradio demo (CUT + Exp 1 vs Exp 4 comparison)
├── notebooks/
│   ├── colab_train_pipeline.ipynb    # Primary reproducible Google Colab Pro (L4/A100) notebook
│   └── kaggle_train_pipeline.ipynb   # Alternative Kaggle GPU (T4/P100) notebook
├── tests/
│   ├── test_no_leakage.py
│   ├── test_nce_layers.py
│   ├── test_infer_and_metrics.py
│   ├── test_dinov2_input.py
│   ├── test_equal_budget.py
│   └── test_demo_and_notebook.py
├── results/
├── pytest.ini
└── requirements.txt
```

---

## Reproducing the Pipeline

### Local Installation & Verification

```bash
pip install -r requirements.txt
pytest -v
```

### Quick Local Sanity Checks (No BDD100K Needed)

```bash
# 1. Train CUT on 10 synthetic 640x360 images (AMP FP16 on CUDA)
python -m src.cut.train_cut --overfit-sanity --epochs 5 --batch-size 2 --output-dir results/cut_sanity

# 2. Export ONNX (opset=17), verify PyTorch vs ORT parity, benchmark 640x360 latency
python -m src.cut.infer_cut \
  --checkpoint results/cut_sanity/checkpoints/latest.pt \
  --export-onnx results/cut_sanity/cut_generator.onnx \
  --benchmark --warmup 10 --runs 30 \
  --benchmark-json results/cut_sanity/cut_latency_benchmark.json

# 3. Preview equal-budget ablation manifest without GPU training
python -m src.detection.train_ablation --dry-run --manifest-path results/ablation_manifest.json

# 4. Launch the interactive Gradio demo (uses graceful fallback if weights are absent)
python -m src.app.demo
```

### Full Run on Google Colab Pro (L4 / A100) *(Recommended)*

Open [notebooks/colab_train_pipeline.ipynb](notebooks/colab_train_pipeline.ipynb) on **Google Colab Pro** with an **L4** or **A100** GPU runtime:
- Mounts **Google Drive** (`/content/drive/MyDrive/adas-day2night-cut/`) to persist CUT/YOLO checkpoints, ONNX weights, and all `results/` artifacts across disconnects.
- Downloads **BDD100K** from Kaggle (`kagglehub` or `kaggle.json`) directly onto Colab's fast local SSD (`/content/data/bdd100k`) to avoid Drive I/O bottlenecks.
- Enables AMP FP16, auto-tunes batch size / workers from VRAM, and automatically resumes CUT training via `--resume` if a checkpoint already exists on Drive.

### Alternative: Kaggle GPU (T4 / P100)

Open [notebooks/kaggle_train_pipeline.ipynb](notebooks/kaggle_train_pipeline.ipynb) on Kaggle with a GPU accelerator attached and the BDD100K dataset mounted under `/kaggle/input/`. The notebook runs every stage end-to-end and archives all metrics, plots, ONNX weights, and best YOLOv8n checkpoints into `/kaggle/working/adas_day2night_cut_artifacts.zip`.

---

## Results & Benchmarks

### Verified Locally (Engineering Sanity Checks)

- **ONNX Export & Numerical Parity (`opset=17`, dynamic `batch, H, W`)**
  - `[1, 3, 256, 256]`: `max_abs_diff = 1.10e-5`, `mean_abs_diff = 1.21e-6` (**PASS**)
  - `[1, 3, 360, 640]`: `max_abs_diff = 1.39e-5`, `mean_abs_diff = 1.31e-6` (**PASS**)
- **Generator Latency at `640×360` (`batch_size=1`, RTX A2000 8GB Laptop GPU)**
  - PyTorch (`cuda`, AMP FP16): **`47.87 ms`** (`p50 = 47.67 ms`, `p95 = 48.90 ms`, **`20.9 FPS`**)
  - ONNX Runtime (`CPUExecutionProvider`): `1099.18 ms` (`0.9 FPS`; install `onnxruntime-gpu` for CUDA ORT benchmarking)
- **Equal Gradient-Step Budget Manifest (`batch_size=16`, `target_steps=9375`, `hsv={0.015, 0.7, 0.4}`)**

| Regime | Images (`N`) | Epochs | Actual Steps | Locked Ultralytics HSV |
| :--- | :---: | :---: | :---: | :---: |
| `exp1_day_only` | 3,000 | 50 | 9,400 | `0.015 / 0.7 / 0.4` |
| `exp2_classical_aug` | 3,000 | 50 | 9,400 | `0.015 / 0.7 / 0.4` |
| `exp3_cut_raw` | 6,000 | 25 | 9,375 | `0.015 / 0.7 / 0.4` |
| `exp4_cut_filtered` | 4,800 | 31 | 9,300 | `0.015 / 0.7 / 0.4` |

### Full BDD100K Kaggle Run *(to be populated after Kaggle execution)*

#### 1. Generative Quality (`results/cut_metrics.json`)

| Metric | Reference | Value |
| :--- | :--- | :---: |
| **FID** ↓ | `fake_night` vs frozen `night_test` | `TBD` |
| **LPIPS** (`alex`) ↓ | `day_train` vs `fake_night` | `TBD` |
| **SSIM** ↑ | `day_train` vs `fake_night` | `TBD` |

#### 2. 2D Quality Filter (`results/quality_filter_summary.json`)
- Retained images (`kept` quadrant): `TBD` (`TBD%`)
- Thresholds: `tau_geom = TBD`, `tau_night = TBD`
- Expected figures: `results/quality_filter_2d_scatter.png`, `results/quality_filter_examples.png`

#### 3. Night Detection Ablation on Frozen `night_test` (`results/night_eval_table.csv`)

| Regime | mAP@50 (mean ± std) | mAP@50-95 (mean ± std) | `car` | `pedestrian` | `truck` | `bus` | `traffic light` | `traffic sign` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Exp 1** — Day only | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| **Exp 2** — Classical Aug | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| **Exp 3** — CUT Raw | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| **Exp 4** — CUT + 2D Filter | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |

---

## Verification & Unit Tests

The automated test suite covers every structural invariant and runs fully offline without requiring BDD100K or pretrained hub downloads:
- `tests/test_no_leakage.py` — multi-layout BDD100K parsing, 640×360 resize, YOLO label normalization, zero overlap across splits.
- `tests/test_nce_layers.py` — semantic PatchNCE blocks, zero linear layers, channel alignment, 256×256 & 640×360 forward/backward passes.
- `tests/test_infer_and_metrics.py` — filename preservation, ONNX opset-17 parity (`<1e-3`), latency JSON export, FID/LPIPS/SSIM contracts.
- `tests/test_dinov2_input.py` — `448×252` exact 16:9 / ÷14 constraint, `(B, 576, 384)` patch tokens, 4-quadrant filtering & plots.
- `tests/test_equal_budget.py` — equal gradient-step computation, dry-run manifest, locked HSV params, photometric-only augmentation, mean ± std aggregation.
- `tests/test_demo_and_notebook.py` — Colab Pro & Kaggle notebook JSON validity, `DemoPipeline` fallback & Gradio UI construction.

---

## Honest Limitations & Future Work

- **Photometric & Weather Scope**: CUT translates clear/general daytime scenes into nighttime illumination but does not explicitly model wet-road reflections, rain glare, fog, or heavy motion blur.
- **Frame-by-Frame Translation**: Processing videos frame by frame lacks temporal consistency constraints; adding temporal warping/optical-flow consistency is a natural next step for real automotive streams.
- **Detector Capacity & Sample Budget**: Results target the lightweight `YOLOv8n` edge detector trained on 3,000 daytime frames to stay within free Kaggle GPU quotas; scaling to full BDD100K (`~70k` frames) and larger backbones could widen or narrow the synthetic gain.
- **Zero-Shot Prompt Sensitivity**: OpenCLIP's `S_night` axis depends on prompt phrasing and can slightly favor darker underexposed frames; pairing it with real `night_train` quantile calibration mitigates this bias.
- **No Claim Before Full Run**: All `TBD` entries above are intentionally left blank until the full Kaggle training run completes and produces verified artifacts.
