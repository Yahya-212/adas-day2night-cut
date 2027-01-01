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
- Downloads **BDD100K** from Kaggle via **`kagglehub`** (supporting modern `KAGGLE_API_TOKEN` via Colab Secrets, `~/.kaggle/access_token`, or interactive `getpass`, as well as legacy `kaggle.json`) directly onto Colab's fast local SSD (`/content/data/bdd100k`) to avoid Drive I/O bottlenecks.
- Enables AMP FP16, auto-tunes batch size / workers from VRAM, and automatically resumes CUT training via `--resume` if a checkpoint already exists on Drive.

### Alternative: Kaggle GPU (T4 / P100)

Open [notebooks/kaggle_train_pipeline.ipynb](notebooks/kaggle_train_pipeline.ipynb) on Kaggle with a GPU accelerator attached and the BDD100K dataset mounted under `/kaggle/input/`. The notebook runs every stage end-to-end and archives all metrics, plots, ONNX weights, and best YOLOv8n checkpoints into `/kaggle/working/adas_day2night_cut_artifacts.zip`.

---

## Results & Benchmarks (Full BDD100K Run on Google Colab Pro — NVIDIA L4 24 GB)

### 1. Generative Quality & Inference Speed (`cut_metrics.json`, `cut_latency_benchmark.json`)

| Metric | Reference / Setup | Value |
| :--- | :--- | :---: |
| **FID** ↓ | `fake_night` (3,000) vs frozen `night_test` (1,000) | **`36.77`** |
| **LPIPS** (`alex`) ↓ | `day_train` vs `fake_night` (3,000 pairs) | `0.4492 ± 0.0935` |
| **SSIM** ↑ | `day_train` vs `fake_night` (3,000 pairs) | `0.5329 ± 0.1530` |
| **OpenCLIP `S_night`** | `fake_night` vs real `night_train` (3,000) | `0.0917 ± 0.0213` *(real: `0.0948 ± 0.0208`)* |
| **CUT Latency (`640×360`, `B=1`)** | PyTorch CUDA AMP FP16 (NVIDIA L4, 50 runs) | **`16.13 ms`** (`p50=16.03`, `p95=16.85`, **`62.0 FPS`**) |
| **CUT Latency (`640×360`, `B=1`)** | ONNX Runtime (`CPUExecutionProvider`) | `721.78 ms` (`1.39 FPS`) |
| **ONNX Parity (`opset=17`)** | PyTorch vs ORT (`256×256` / `640×360`) | `max_abs_diff = 4.38e-5` / **`2.48e-4`** (**PASS**) |

![CUT Day-to-Night Translation Grid (Epoch 50, 640x360)](docs/assets/cut_day2night_grid.png)
*Top row: real BDD100K daytime frames (`640×360`). Bottom row: unpaired CUT translations at Epoch 50 preserving object geometry while synthesizing nighttime lighting, headlights, and taillights.*

### 2. 2D Quality Filter (`quality_filter_summary.json` — DINOv2 `448×252` + OpenCLIP)

- **Thresholds calibrated on `fake_night` (verified against `night_train`)**: `tau_geom = 0.7500`, `tau_night = 0.0812`
- **Quadrant breakdown (3,000 generated images)**:
  - **Kept (top-right)**: **`1,599`** (**`53.3%`**) — exported with matching YOLO labels to `fake_night_filtered`
  - **Rejected — geometric failure (`S_geom < tau_geom`)**: `651` (`21.7%`)
  - **Rejected — nocturnal failure (`S_night < tau_night`)**: `651` (`21.7%`)
  - **Rejected — both**: `99` (`3.3%`)

![2D Quality Filter Scatter Plot (DINOv2 S_geom vs OpenCLIP S_night)](docs/assets/quality_filter_2d_scatter.png)

![2D Quality Filter Kept vs Rejected Examples](docs/assets/quality_filter_examples.png)

### 3. Night Detection Ablation on Frozen `night_test` (1,000 Real Night Images, 3 Seeds)

All four regimes trained with **YOLOv8n** (`imgsz=640`, `batch=16`), locked Ultralytics photometric defaults (`hsv_h=0.015`, `hsv_s=0.7`, `hsv_v=0.4`), and **equalized gradient-step budgets** (`target_steps=9375`: `50 / 50 / 25 / 33` epochs for `3,000 / 3,000 / 6,000 / 4,599` images).

| Regime | Train Images (`N`) | Epochs | mAP@50 (mean ± std) | mAP@50-95 (mean ± std) | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Exp 1** — Day only (Baseline) | 3,000 | 50 | `0.3538 ± 0.0043` | `0.1876 ± 0.0027` | `0.4735 ± 0.0160` | `0.3512 ± 0.0144` |
| **Exp 2** — Classical Night Aug | 3,000 | 50 | `0.3408 ± 0.0070` | `0.1801 ± 0.0043` | `0.4634 ± 0.0106` | `0.3372 ± 0.0068` |
| **Exp 3** — CUT Raw | 6,000 | 25 | `0.3642 ± 0.0024` | **`0.2048 ± 0.0010`** | **`0.5135 ± 0.0265`** | `0.3436 ± 0.0031` |
| **Exp 4** — CUT + 2D Filter | 4,599 | 33 | **`0.3657 ± 0.0038`** | `0.2022 ± 0.0006` | `0.5096 ± 0.0178` | `0.3440 ± 0.0066` |

#### Per-Class `mAP@50` Breakdown on Frozen `night_test`

| Regime | `car` | `pedestrian` | `truck` | `bus` | `traffic light` | `traffic sign` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Exp 1** — Day only | `0.5493 ± 0.0011` | `0.3328 ± 0.0081` | `0.3141 ± 0.0167` | `0.2855 ± 0.0252` | **`0.2207 ± 0.0027`** | `0.4205 ± 0.0061` |
| **Exp 2** — Classical Aug | `0.5545 ± 0.0010` | `0.3091 ± 0.0084` | `0.2891 ± 0.0101` | `0.2956 ± 0.0370` | `0.2030 ± 0.0047` | `0.3935 ± 0.0040` |
| **Exp 3** — CUT Raw | `0.5674 ± 0.0037` | `0.3591 ± 0.0077` | `0.3490 ± 0.0131` | **`0.3691 ± 0.0153`** | `0.1352 ± 0.0057` | `0.4055 ± 0.0046` |
| **Exp 4** — CUT + 2D Filter | **`0.5677 ± 0.0016`** | **`0.3598 ± 0.0100`** | **`0.3492 ± 0.0111`** | `0.3377 ± 0.0069` | `0.1557 ± 0.0055` | **`0.4243 ± 0.0011`** |

#### Qualitative Comparisons on Frozen `night_test` (`Exp 1` vs `Exp 2` vs `Exp 4`)

![Night Detection Comparison — Dark Pedestrian Recovery](docs/assets/night_overlay_pedestrian.png)
*Hard urban night scene: **Exp 4 (CUT + 2D Filter)** detects the dark crossing pedestrian (`0.43`) and traffic sign (`0.47`) missed by both **Exp 1 (Baseline)** and **Exp 2 (Classical Aug)**.*

![Night Detection Comparison — Dark Vehicle & Fewer False Positives](docs/assets/night_overlay_compare.png)
*Low-light intersection: **Exp 4** detects the dark vehicle on the right (`car 0.53`) and avoids the brake-light false positive (`traffic light 0.26`) produced by **Exp 2**.*

### Key Findings & Error Analysis

1. **Generative CUT clearly beats naive photometric augmentation**: Under an equal gradient-step budget, **Exp 2** (OpenCV/Albumentations darkening + gamma + noise) degrades real night detection (**`-1.30 pts` mAP@50** vs Baseline), whereas **CUT** delivers **`+1.19 pts` mAP@50** and **`+1.46–1.72 pts` mAP@50-95** over Baseline (**`+2.49 pts` mAP@50** over Classical Aug), with large gains on safety-critical classes: **`car` (+1.84 pts)**, **`pedestrian` (+2.70 pts)**, **`truck` (+3.51 pts)**, and **`bus` (+5.22 to +8.36 pts)**.
2. **Data-Centric 2D filtering matches or improves detection with 47% fewer synthetic images**: Keeping only `1,599 / 3,000` filtered images (**Exp 4**) achieves the **highest overall `mAP@50` (`0.3657`)**, lowest `mAP@50-95` seed variance (`±0.0006`), and best per-class scores on `car`, `pedestrian`, `truck`, and `traffic sign`.
3. **Revealed Failure Mode on Tiny Emissive Objects (`traffic light`)**: Raw CUT (**Exp 3**) causes a sharp drop on `traffic light` (`0.2207 → 0.1352`, `-8.55 pts`) and `traffic sign` (`0.4205 → 0.4055`), likely due to hallucinated streetlight/bloom artifacts confusing small glowing targets. Applying the DINOv2+OpenCLIP 2D filter (**Exp 4**) **fully recovers `traffic sign` (`0.4243`, best overall)** and **recovers `+2.05 pts` on `traffic light` (`0.1352 → 0.1557`)**, though tiny emissive traffic lights remain an open challenge for unpaired image-to-image translation.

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

- **Tiny Emissive Objects (`traffic light`)**: As shown in our per-class ablation, unpaired CUT translation can hallucinate glare/light sources around small traffic lights (`-6.5 pts` even after 2D filtering). Box-aware PatchNCE weighting or traffic-light ROI preservation loss is a direct next step.
- **Photometric & Weather Scope**: CUT translates general daytime scenes into nighttime illumination but does not explicitly model wet-road reflections, rain glare, fog, or heavy motion blur.
- **Frame-by-Frame Translation**: Processing videos frame by frame lacks temporal consistency constraints; adding temporal warping/optical-flow consistency is needed for real automotive video streams.
- **Detector Capacity & Sample Budget**: Results target the lightweight `YOLOv8n` edge detector trained on 3,000 daytime frames; scaling to full BDD100K (`~70k` frames) and larger backbones could shift the relative gain.
- **Zero-Shot Prompt Sensitivity**: OpenCLIP's `S_night` axis depends on prompt phrasing; pairing it with real `night_train` quantile calibration mitigates exposure bias.
