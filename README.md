# AIAA 3201 Project 3: Monocular Metric Depth Estimation & Video Consistency

**Authors:** Wenhan Xu, Yongru Chen — The Hong Kong University of Science and Technology (Guangzhou)

This repository contains the complete, reproducible implementation, trained refinement checkpoints, evaluation suites, and final CVPR report for **AIAA 3201 Project 3**:
- **Part 1 (Classical Stereo & Frame-Wise Baseline):** Rectified stereo disparity-to-depth geometry via OpenCV `StereoSGBM` on Middlebury Stereo v3 (`trainQ`, 15 pairs) and frame-wise relative depth via Depth Anything V2 Small.
- **Part 2 (SOTA Reproduction):** Zero-shot RGB-only metric depth via **UniDepthV2 ViT-S** on all 654 official NYU Depth V2 test images (strictly without test-set scale alignment) and offline temporal video depth via **Video Depth Anything Small** on the official rollercoaster clip.
- **Part 3 (Official — Distilled Four-Step + GPU):** UniDepthV2 with frozen scale/recurrent correction, a small SAM-feature student, GPU geometry and one-evaluation boundary FM. Official model: **`four_13_gpu`**, alpha 0.5; no online SAM at inference. The original online-SAM pipeline remains a historical quality reference.

---

## Quick Links

| Deliverable | Path |
|---|---|
| **Original SAM CVPR Report (historical, 8 pages + refs)** | [Project3_Final_Report.pdf](report/Project3_Final_Report.pdf) · [LaTeX Source](report/main.tex) |
| **Original SAM School RTX A6000 Results (historical)** | [results/school_a6000/](results/school_a6000/) |
| **Original School Reproduction Guide** | [docs/school-reproduction.md](docs/school-reproduction.md) |
| **Part 3 Training, Weights & Commands** | [part3/README.md](part3/README.md) · [official weights manifest](part3/weights/efficient/manifest.json) |
| **Detailed Part Notes (Archive)** | [Part 1](docs/part1.md) · [Part 2](docs/part2.md) · [Part 3](docs/part3.md) · [Team Handoff](docs/team-handoff.md) |
| **Third-Party Notices & AI Disclosure** | [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) · [AI_PROMPTS.md](report/AI_PROMPTS.md) |

---

## Official Part 3 Model: Four-Step Distillation + GPU

**`four_13_gpu` is the default** for `part3/run.py infer/evaluate/check/benchmark`.
It keeps the frozen four-step depth corrector, uses a 118,739-parameter student for
task-specific SAM boundary/support/offset cues, and keeps refinement geometry on GPU.
SAM is used only to generate training targets. The selected boundary head uses
one evaluation and development-selected strength 0.5; four steps refer to the base corrector.

| Same local RTX5060Ti run | AbsRel down | RMSE(m) down | delta1(%) up | Canny F1 up | RGB-to-depth median(ms) down | Peak(MiB) down |
|---|---:|---:|---:|---:|---:|---:|
| Raw UniDepthV2 | 0.114530 | 0.398812 | 89.244 | 0.520131 | 19.24 | 489.6 |
| Original online-SAM pipeline | 0.098634 | 0.379834 | 90.476 | 0.524418 | 684.25 | 2236.2 |
| **Official distilled four-step + GPU** | **0.098662** | **0.379906** | **90.479** | **0.523655** | **49.45** | **498.2** |
| Experimental distilled single-step + GPU | 0.098109 | 0.380184 | 90.456 | 0.521014 | 29.83 | 498.2 |

Accuracy uses all 654 official NYU test images. Latency uses 12 fixed images after 2 warmups,
resident weights, synchronized in-memory RGB to CPU depth, including UniDepth and all
actual postprocessing. This is a **13.8x** speedup over the same-GPU online-SAM reference;
parameters fall from 128.43M to 34.81M. **It is not lossless compression:** three head
seeds lose some Canny F1. This choice balances deployment cost and boundary quality.
Do not compare these latency values directly with the A6000 table below.

- [Current method and limitations](docs/part3.md)
- [Official commands](part3/README.md) · [model registry](part3/assets/main_model.json)
- [All new metrics, statistics and figures](results/part3_efficient/README.md)
- [Report version status](report/README.md): the existing CVPR PDF describes the old SAM run;
  the new 21-page comparison appendix is supporting evidence, not the course main report.

![Efficient official pipeline](results/part3_efficient/figures/efficient_pipeline.svg)

```bash
python part3/run.py init
python part3/run.py check
python part3/run.py infer --rgb image.png --output outputs/part3_efficient/depth.npy
python part3/predict_unidepth.py --split test
python part3/run.py evaluate
python part3/run.py benchmark
```

For the original model use `legacy-infer`, `legacy-evaluate`, `legacy-check`, etc.
Historical school scripts retain the old method family explicitly. Defaults and
output directories are separated to prevent mixing old and new result rows.

---

## Historical Online-SAM Results (School RTX A6000 Node)

All seven static-depth rows share the exact same 654 official NYU Depth V2 test images, raw RGB-only UniDepthV2 ViT-S predictions, crop `[45:471, 41:601]`, valid ground-truth interval `(0.001, 10)` m, prediction clipping `[0.001, 10]` m, equal per-image averaging, and zero test-set scale fitting. Every per-image metric was independently rescored against float32 predictions with maximum discrepancy `0.0` ([verification.json](results/school_a6000/nyu/verification.json)).

### 1. NYU Depth V2 Metric Accuracy & Boundary Diagnostics (654 Test Images)

| Method | AbsRel ↓ | RMSE (m) ↓ | δ₁ (%) ↑ | Band AbsRel ↓ | Canny F1 ↑ | Jump F1 ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Pretrained UniDepthV2 ViT-S (raw, zero-shot) | 0.114544 | 0.39887 | 89.217 | 0.15354 | 0.52022 | 0.47847 |
| + Global scale (training-only, `s = 0.938853`) | 0.101643 | 0.39639 | 89.630 | 0.13995 | 0.52022 | 0.47847 |
| + Frozen recurrent correction (`base`) | 0.098892 | 0.38067 | 90.465 | 0.13827 | 0.52075 | 0.48057 |
| Base + continued displacement regression | 0.098676 | 0.37994 | 90.473 | 0.13667 | 0.52408 | 0.48748 |
| Base + unrolled loss only | **0.098604** | **0.37987** | 90.470 | **0.13616** | 0.52293 | 0.48675 |
| Base + FM without masks (`nosam_fm_13`) | 0.098763 | 0.38016 | 90.472 | 0.13732 | 0.52176 | 0.48494 |
| **Base + mask-guided FM (`fm_13`, original reference)** | 0.098653 | 0.37989 | **90.474** | 0.13650 | **0.52411** | **0.48788** |

- **Key Finding:** Training-derived scale calibration accounts for **81.2%** of the raw-to-final AbsRel reduction. Adding the 4-pixel mask-guided warp improves Canny F1 by **+0.00336** over the frozen base (95% scene-bootstrap CI `[+0.00138, +0.00529]`), whereas its margin over matched continued displacement regression is **+0.00003** (`[-0.00108, +0.00087]`), indicating that the spatial warp parameterization and mask support—rather than the FM path-matching objective—drive the boundary gain.
- **Note on Supervision Scope:** Part 2 evaluates untouched zero-shot UniDepthV2 ViT-S; Part 3 trains lightweight post-processing modules on the NYU training split only (639 fitting / 156 scene-disjoint development images) without fine-tuning any foundation backbone.

### 2. Middlebury Stereo v3 (`trainQ`, 15 Scenes)

- **Method:** OpenCV `StereoSGBM` (`5×5` block, `SGBM_3WAY`, `P1=200`, `P2=800`, `uniquenessRatio=10`, `speckleWindowSize=100`, `speckleRange=2`, fixed-point disparity `/ 16`, metric depth `z = f * B / (1000 * (d + doffs))`).
- **Invalid-prediction rule:** non-finite or `disparity <= 0 px`.
- **Result:** Mean disparity MAE on valid overlap = **1.986 px**, mean valid ground-truth coverage = **75.285%** ([per_scene.csv](results/school_a6000/stereo/per_scene.csv)).

### 3. Efficiency Summary (RTX A6000 / AMD EPYC 7763)

| Method | Device & Precision | Network Input Size | Time / Image or Frame | Peak GPU Allocated |
|---|---|---|---:|---:|
| StereoSGBM (15 pairs) | AMD EPYC 7763 (4 CPU threads) | Native `trainQ` grayscale | 33.4 ms | — |
| UniDepthV2 ViT-S (raw) | RTX A6000 (FP16 autocast) | `490 × 644` | 45.9 ms | 486 MiB |
| Full without masks (`nosam_fm_13`) | RTX A6000 (FP16 backbone + FP32 refiner) | `490 × 644` | 185.4 ms | 491 MiB |
| Full pipeline (`fm_13` + SAM ViT-B + SLIC) | RTX A6000 (FP16 backbones + FP32 refiner) | `490 × 644` + `1024 × 1024` | 1676.0 ms | 2,233 MiB |
| Depth Anything V2 Small (video) | RTX A6000 (FP16 autocast) | `294 × 518` | 40.6 ms | 226 MiB |
| Video Depth Anything Small (offline) | RTX A6000 (FP16, 32-frame window) | `294 × 518` | 59.1 ms | 1,259 MiB |

Full timing scope, percentiles, and hardware metadata are recorded in [efficiency/timing_summary.json](results/school_a6000/efficiency/timing_summary.json), [stereo/timing.json](results/school_a6000/stereo/timing.json), and [video/timing_repeat/](results/school_a6000/video/timing_repeat/).

---

## Representative Historical School Visual Results

### Difficult NYU Depth V2 Cases & Boundary Overlays (IDs 468, 516, 87)
![Difficult NYU cases and Canny edge overlays](results/school_a6000/figures/nyu_cases.png)

### Controlled Depth-Aware Background Blur (NYU ID 87: Raw vs. Final Metric Depth)
![Fixed-focus background blur comparison](results/school_a6000/figures/nyu_application.png)

### Synchronized Frame-Wise vs. Video Relative Depth (`davis_rollercoaster.mp4`, Frame 0)
![RGB, Depth Anything V2 Small, and Video Depth Anything Small](results/school_a6000/video/comparison_000.jpg)

- **Synchronized comparison video (70 frames, 24 fps):** [rgb_depth_comparison.mp4](results/school_a6000/video/rgb_depth_comparison.mp4)
- **Video depth-aware background blur demo (70 frames, 24 fps):** [depth_aware_blur_demo.mp4](results/school_a6000/video/depth_aware_blur_demo.mp4)
- **Middlebury stereo failure visuals:** [Jadeplant](results/school_a6000/stereo/visualizations/Jadeplant.jpg) · [Piano](results/school_a6000/stereo/visualizations/Piano.jpg) · [PianoL](results/school_a6000/stereo/visualizations/PianoL.jpg)

> **Video Length Disclosure:** The assignment text refers to the first 100 frames of `davis_rollercoaster.mp4`, whereas the official Video Depth Anything asset contains exactly **70 authentic frames at 24 fps** (SHA-256 `7268cbecd9806a1e90a416de50dc02e50b4ae01428d5971837cf679dd0c87cb8`). We process all 70 real frames without padding or interpolation. Both models use the same resized RGB frames, the same colormap, and independent **fixed clip-wide normalization**; outputs represent relative depth rather than a shared metric scale.

---

## Dependencies, Data Preparation & Model Weights

### 1. Environment Setup

- **Parts 1 & 2 (Python 3.11+ required for `scripts/download.py`):**
  ```bash
  git clone https://github.com/Farewellxxxx/AIAA-3201-Final-Project.git
  cd AIAA-3201-Final-Project
  python -m venv .venv
  # Linux/macOS: source .venv/bin/activate
  # Windows PowerShell: .venv\Scripts\Activate.ps1
  python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
  python -m pip install -r requirements.txt
  ```
- **Part 3 Environment (CUDA required; tested on Linux, Python 3.10.12, PyTorch 2.7.1+cu128):**
  ```bash
  python3.10 -m venv .venv-part3
  source .venv-part3/bin/activate
  python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
  python -m pip install -r part3/requirements.txt
  ```

### 2. Datasets & External Pretrained Weights

Large datasets, third-party repositories, and upstream foundation checkpoints are excluded from Git and pinned with exact revisions and SHA-256 digests in [`resources.lock.json`](resources.lock.json):

```bash
# Download Middlebury trainQ, NYU labeled MAT + splits, pinned official repos,
# and Small checkpoints for Depth Anything V2, Video Depth Anything, and UniDepthV2
python scripts/download.py --group all

# Additional Part 3 dependency: Segment Anything (SAM ViT-B)
git clone https://github.com/facebookresearch/segment-anything.git third_party/segment-anything
git -C third_party/segment-anything checkout dca509fe793f601edb92606367a655c15ac00fdf
curl -L https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth -o checkpoints/sam_vit_b_01ec64.pth
```

### 3. Released Project Checkpoints

The official student and adapted heads are in [`part3/weights/efficient`](part3/weights/efficient/)
with their own manifest. `student.pt` and `four_13.pt` combine with the existing
`base_recurrent_13.pt`; `single_*` are experimental controls. Legacy weights remain unchanged.

Lightweight refinement checkpoints trained on NYU (`base_recurrent_13.pt`, `reg_{13,37,73}.pt`, `continued_{13,37,73}.pt`, `fm_{13,37,73}.pt`, `rollout_{13,37,73}.pt`, `nosam_reg_13.pt`, `nosam_fm_13.pt`) are committed under [`part3/weights/`](part3/weights/) with SHA-256 verification in [`part3/weights/manifest.json`](part3/weights/manifest.json) and frozen splits/hyperparameters in [`part3/assets/`](part3/assets/).

---

## Training & Evaluation Commands

Run all commands from the repository root.

### Verification Tests
```bash
python -m unittest discover -s tests -v
python part3/run.py init
python part3/run.py check
```

### Part 1 & Part 2: Stereo, Zero-Shot Metric Depth, and Video Comparison
```bash
# Part 1: Middlebury StereoSGBM (15 trainQ pairs + CPU timing)
python scripts/stereo_part1.py --data-root data/middlebury --output-root results/stereo --threads 4 --timing-repeats 5

# Part 2: Zero-shot UniDepthV2 ViT-S on NYU 654 test images (no scale alignment)
python scripts/nyu.py --split test
python scripts/evaluate_baseline.py

# Part 1 & 2: Frame-wise DA V2 Small vs. offline VDA Small + video blur demo
python scripts/video.py --input-size 294 --allow-short-clip
```

### Original Part 3: Historical School A6000 Seven-Method Reproduction
```bash
export NYU_DATA_DIR="${NYU_DATA_DIR:-$PWD/data/nyu}"
python part3/predict_unidepth.py --split test
python scripts/school_nyu.py --output outputs/school_final/nyu
python scripts/analyze_nyu_pairs.py --data "$NYU_DATA_DIR" --scores outputs/school_final/nyu --output outputs/school_final/analysis
python scripts/check_school_nyu.py --data "$NYU_DATA_DIR" --scores outputs/school_final/nyu --predictions outputs/school_final/nyu --output outputs/school_final/nyu/verification.json
python scripts/figure_nyu_cases.py --data "$NYU_DATA_DIR" --scores outputs/school_final/nyu --predictions outputs/school_final/nyu/predictions --output outputs/school_final/figures
python scripts/benchmark_nyu_pipeline.py --output outputs/school_final/efficiency
```

### Official Part 3: Retraining Distilled Refinement (NYU Training Split Only)
```bash
export PART3_WORK_DIR="$PWD/outputs/part3_teacher_retrain"
export PART3_EFFICIENT_WORK_DIR="$PWD/outputs/part3_efficient_retrain"
python part3/run.py init
python part3/predict_unidepth.py --split all
python part3/run.py legacy-prepare --split train-dev  # training SAM targets only
python part3/run.py teacher train
python part3/run.py prepare --kinds four
python part3/run.py train --kinds four --student-updates 3000 --head-updates 1500
python part3/run.py select --kinds four
python part3/run.py evaluate --models raw base four_13 four_37 four_73
```

See [`docs/school-reproduction.md`](docs/school-reproduction.md) for rebuilding the LaTeX PDF and packaging `depth_results.zip`, and [`part3/README.md`](part3/README.md) for single-image inference (`python part3/run.py infer ...`) and optional dynamic-feedback controls.

---

## Repository Layout

```text
depth_project/          Shared protocol, evaluation masks, NYU/stereo I/O, video rendering
part3/                  Boundary transport model, base refiner, training/eval CLI, released weights
scripts/                Download, stereo, video, NYU sharded evaluation, paired stats, packaging
report/                 CVPR LaTeX source (main.tex), generated tables/figures, Project3_Final_Report.pdf
results/school_a6000/   Authoritative unified RTX A6000 results (NYU, stereo, video, timing, figures)
results/                Earlier local development records (part3 RTX 5060 Ti, part1/2 RTX 4050)
docs/                   Reproduction guide, per-part technical notes, bibliography
tests/                  Protocol, reproducibility, and sharded-resume unit tests
```

---

## References & Licenses

- Upstream models and datasets: [UniDepth / UniDepthV2](https://github.com/lpiccinelli-eth/UniDepth), [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2), [Video Depth Anything](https://github.com/DepthAnything/Video-Depth-Anything), [Segment Anything (SAM)](https://github.com/facebookresearch/segment-anything), [NYU Depth V2](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html), and [Middlebury Stereo v3](https://vision.middlebury.edu/stereo/submit3/).
- Complete BibTeX entries are in [`docs/references.bib`](docs/references.bib); third-party source attributions and licenses are listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
