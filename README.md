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
| **Official CVPR Report (8 pages + refs, unified RTX A6000)** | [Project3_Final_Report.pdf](report/Project3_Final_Report.pdf) · [LaTeX Source](report/main.tex) |
| **Unified School RTX A6000 Results (official `four_13_gpu` + controls)** | [results/school_a6000/](results/school_a6000/) |
| **Development Comparison Suite & 21-Page Appendix (RTX 5060 Ti)** | [results/part3_efficient/README.md](results/part3_efficient/README.md) |
| **School Reproduction Guide** | [docs/school-reproduction.md](docs/school-reproduction.md) |
| **Part 3 Training, Weights & Commands** | [part3/README.md](part3/README.md) · [official weights manifest](part3/weights/efficient/manifest.json) |
| **Detailed Part Notes (Archive)** | [Part 1](docs/part1.md) · [Part 2](docs/part2.md) · [Part 3](docs/part3.md) · [Team Handoff](docs/team-handoff.md) |
| **Third-Party Notices & AI Disclosure** | [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) · [AI_PROMPTS.md](report/AI_PROMPTS.md) |

---

## Official Part 3 Model: Four-Step Distillation + GPU (`four_13_gpu`)

**`four_13_gpu` is the official default** for `part3/run.py infer/evaluate/check/benchmark` and the primary model evaluated in [Project3_Final_Report.pdf](report/Project3_Final_Report.pdf). It keeps the frozen four-step recurrent depth corrector, replaces online SAM + SLIC with a 118,739-parameter task-feature student (`34.81M` total parameters vs. `128.43M` with online SAM), moves bounded-band geometry onto the GPU, and applies a one-evaluation (1-NFE) boundary FM warp at development-selected strength $\alpha = 0.5$. SAM is used solely offline to generate training targets on the NYU training split and is never imported at inference time.

- [Current method and limitations](docs/part3.md) · [Report version status](report/README.md)
- [Official commands](part3/README.md) · [Model registry](part3/assets/main_model.json)
- [Unified school RTX A6000 tables, statistics & figures](results/school_a6000/README.md)
- [RTX 5060 Ti development comparison suite & 21-page appendix](results/part3_efficient/README.md) (supporting evidence; do not mix latency numbers across GPUs)

![Efficient official pipeline](results/part3_efficient/figures/efficient_pipeline.svg)

```bash
python part3/run.py init
python part3/run.py check
python part3/run.py infer --rgb image.png --output outputs/part3_efficient/depth.npy
python part3/predict_unidepth.py --split test
python part3/run.py evaluate
python part3/run.py benchmark
```

For the legacy online-SAM reference use `legacy-infer`, `legacy-evaluate`, `legacy-check`, etc. Default and legacy output directories are separated to prevent mixing result families.

---

## Unified Authoritative Results (School RTX A6000 Node)

All static-depth rows below share the exact same 654 official NYU Depth V2 test images, cached raw RGB-only UniDepthV2 ViT-S predictions on the school RTX A6000, Eigen crop `[45:471, 41:601]`, valid ground-truth interval `(0.001, 10)` m, prediction clipping `[0.001, 10]` m, equal per-image averaging, and zero test-set scale fitting. Every per-image metric was independently rescored against float32 predictions with maximum discrepancy `0.0` ([nyu_efficient/verification.json](results/school_a6000/nyu_efficient/verification.json), [nyu/verification.json](results/school_a6000/nyu/verification.json)).

### 1. NYU Depth V2 Metric Accuracy & Boundary Diagnostics (654 Test Images)

| Method | Params (M) | AbsRel ↓ | RMSE (m) ↓ | δ₁ (%) ↑ | Band AbsRel ↓ | Canny F1 ↑ | Jump F1 ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pretrained UniDepthV2 ViT-S (raw, zero-shot) | 34.18 | 0.114544 | 0.39887 | 89.217 | 0.15354 | 0.52022 | 0.47847 |
| + Global scale (training-only, `s = 0.938853`) | 34.18 | 0.101643 | 0.39639 | 89.630 | 0.13995 | 0.52022 | 0.47847 |
| + Frozen 4-step recurrent base (`base`) | 34.57 | 0.098891 | 0.38067 | 90.465 | 0.13827 | 0.52075 | 0.48057 |
| **+ Distilled student + GPU warp (Ours, `four_13_gpu`)** | **34.81** | **0.098683** | **0.37996** | **90.477** | **0.13670** | **0.52363** | **0.48826** |
| Online-SAM reference (`fm_13`, CPU geom.) | 128.43 | 0.098653 | 0.37989 | 90.474 | 0.13650 | 0.52411 | 0.48788 |
| Base + FM without masks (`nosam_fm_13`) | 34.69 | 0.098763 | 0.38016 | 90.472 | 0.13732 | 0.52176 | 0.48494 |
| Distilled student + unadapted head (`four_13_unadapted`) | 34.81 | 0.098768 | 0.38019 | 90.472 | 0.13736 | 0.52237 | 0.48531 |
| Distilled student + CPU geometry (`four_13_cpu`) | 34.81 | 0.098683 | 0.37996 | 90.477 | 0.13670 | 0.52363 | 0.48826 |
| 1-step base + distilled GPU warp (`single_13`) | 34.81 | 0.098128 | 0.38024 | 90.458 | 0.13534 | 0.52090 | 0.48640 |

*(Legacy online-SAM objective controls `continued_13` and `rollout_13` remain archived under [results/school_a6000/nyu/](results/school_a6000/nyu/).)*

- **Key Findings (215-scene, 10,000-resample cluster bootstrap in [analysis_efficient/](results/school_a6000/analysis_efficient/)):**
  - Training-derived scale calibration accounts for **81.3%** of the raw-to-final AbsRel reduction (`0.11454 → 0.09868`, −13.8%).
  - Over the frozen 4-step base, `four_13_gpu` raises Canny F1 by **+0.00287** (95% CI `[+0.00135, +0.00438]`) while keeping `88.1%` of pixels untouched (`0.0 m` protected change).
  - Removing semantic cues (`nosam_fm_13`, `+0.00187 [+0.00078, +0.00289]`), omitting head adaptation (`four_13_unadapted`, `+0.00125 [+0.00018, +0.00228]`), or collapsing to a 1-step base (`single_13`, `+0.00272 [+0.00099, +0.00457]`) each degrades Canny F1 significantly; GPU and CPU geometry agree identically (`0.00000`, 654/654 exact ties).
  - **Honest Distillation Trade-Off (Three-Seed Audit, Seeds 13/37/73):** Distillation is **not lossless**. Across three head seeds on the school RTX A6000, the distilled student averages **0.52216** Canny F1 vs. **0.52354** for online SAM (`-0.00138`, 95% CI `[-0.00236, -0.00040]`; single-step averages `0.52022`). At seed 13, `four_13_gpu` trails online SAM by `-0.00049` (`[-0.00190, +0.00103]`) on Canny F1 and edges it by `+0.00038` on Jump F1 while cutting end-to-end latency by **25.5×**.
  - **Note on Supervision Scope:** Part 2 evaluates untouched zero-shot UniDepthV2 ViT-S; Part 3 trains lightweight post-processing modules on the NYU training split only (639 fitting / 156 scene-disjoint development images) without fine-tuning any foundation backbone.

### 2. Middlebury Stereo v3 (`trainQ`, 15 Scenes)

- **Method:** OpenCV `StereoSGBM` (`5×5` block, `SGBM_3WAY`, `P1=200`, `P2=800`, `uniquenessRatio=10`, `speckleWindowSize=100`, `speckleRange=2`, fixed-point disparity `/ 16`, metric depth `z = f * B / (1000 * (d + doffs))`).
- **Invalid-prediction rule:** non-finite or `disparity <= 0 px`.
- **Result:** Mean disparity MAE on valid overlap = **1.986 px**, mean valid ground-truth coverage = **75.285%** ([per_scene.csv](results/school_a6000/stereo/per_scene.csv)).

### 3. Efficiency Summary (Unified School RTX A6000 / AMD EPYC 7763)

Static-depth timings use 12 fixed NYU images after 2 warmups, resident weights, and synchronized in-memory RGB to CPU depth on the same school RTX A6000 ([efficiency_efficient/benchmark.json](results/school_a6000/efficiency_efficient/benchmark.json)).

| Method | Params (M) | Device & Precision | Network Input Size | Median Time (ms) | Peak GPU (MiB) |
|---|---:|---|---|---:|---:|
| StereoSGBM (15 pairs) | — | AMD EPYC 7763 (4 CPU threads) | Native `trainQ` grayscale | 33.4 | — |
| UniDepthV2 ViT-S (raw) | 34.18 | RTX A6000 (FP16 autocast) | `490 × 644` | 55.5 | 491 |
| Distilled 1-step + GPU (`single_13`) | 34.81 | RTX A6000 (FP16 backbone + FP32 refiner) | `490 × 644` | 72.9 | 498 |
| **Distilled 4-step + GPU (Ours, `four_13_gpu`)** | **34.81** | **RTX A6000 (FP16 backbone + FP32 refiner)** | **`490 × 644`** | **94.1** | **498** |
| Distilled 4-step + CPU (`four_13_cpu`) | 34.81 | RTX A6000 + CPU geometry | `490 × 644` | 189.8 | 498 |
| No-SAM + 4-step + CPU (`nosam_fm_13`) | 34.69 | RTX A6000 + CPU geometry | `490 × 644` | 296.9 | 494 |
| Online-SAM reference (`fm_13`, CPU geom.) | 128.43 | RTX A6000 + SAM ViT-B + SLIC | `490 × 644` + `1024 × 1024` | 2,395.8 | 2,236 |
| Depth Anything V2 Small (video) | — | RTX A6000 (FP16 autocast) | `294 × 518` | 40.6 | 226 |
| Video Depth Anything Small (offline) | — | RTX A6000 (FP16, 32-frame window) | `294 × 518` | 59.1 | 1,259 |

Compared with the online-SAM reference on the exact same school RTX A6000, our full model (`four_13_gpu`) delivers a **25.5×** end-to-end speedup (**60×** post-processing speedup: `38.9 ms` vs. `2,337.4 ms`; GPU geometry alone cuts post-processing **3.0×** over CPU geometry `117.3 ms`), **73%** fewer parameters, and **78%** lower peak GPU memory. Full timing metadata are recorded in [efficiency_efficient/](results/school_a6000/efficiency_efficient/), [stereo/timing.json](results/school_a6000/stereo/timing.json), and [video/timing_repeat/](results/school_a6000/video/timing_repeat/).

*(On our development RTX 5060 Ti node, the same `four_13_gpu` model achieved `0.098662` AbsRel / `0.523655` Canny F1 at `49.45 ms` vs. `684.25 ms` for online SAM — a `13.8×` same-GPU speedup; see [results/part3_efficient/README.md](results/part3_efficient/README.md).)*

---

## Representative School RTX A6000 Visual Results

### Difficult NYU Depth V2 Cases & Boundary Overlays (IDs 468, 516, 87; 8-Column Raw/Base/Final Comparison)
![Difficult NYU cases and Canny edge overlays](results/school_a6000/figures/nyu_cases.png)

### Controlled Depth-Aware Background Blur (NYU ID 87: Raw UniDepthV2 vs. Official `four_13_gpu`)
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

### Official Part 3: Unified School A6000 Evaluation, Audit & Figure Reproduction
```bash
export NYU_DATA_DIR="${NYU_DATA_DIR:-$PWD/data/nyu}"
python part3/predict_unidepth.py --split test
python part3/run.py check --gpu
python part3/run.py evaluate --models raw calibrated base single_base four_13_unadapted four_13_cpu four_13 four_37 four_73 single_13 single_37 single_73 --save-full-models base four_13 single_13 --save-case-ids 0 1 8 13 87 468 516 944
python part3/run.py benchmark --models raw four_gpu four_cpu single_gpu nosam_original original_sam --include-original
python scripts/check_school_efficient.py --data "$NYU_DATA_DIR" --scores results/school_a6000/nyu_efficient --predictions outputs/part3_efficient/predictions --output results/school_a6000/nyu_efficient/verification.json
python scripts/analyze_nyu_efficient.py --data "$NYU_DATA_DIR" --efficient-scores results/school_a6000/nyu_efficient --legacy-scores results/school_a6000/nyu --output results/school_a6000/analysis_efficient
python scripts/figure_nyu_cases.py --data "$NYU_DATA_DIR" --scores results/school_a6000/nyu_efficient --predictions outputs/part3_efficient/case_predictions --final-method four_13 --output results/school_a6000/figures
python report/make_profile.py --data "$NYU_DATA_DIR" --predictions outputs/part3_efficient/case_predictions --final-method four_13 --output report/figures/profile.pdf
python report/make_results.py
python report/make_costs.py
```

### Legacy Part 3: Online-SAM Quality Reference & Control Reproduction
```bash
export NYU_DATA_DIR="${NYU_DATA_DIR:-$PWD/data/nyu}"
python part3/predict_unidepth.py --split test
python scripts/school_nyu.py --output outputs/school_final/nyu
python scripts/analyze_nyu_pairs.py --data "$NYU_DATA_DIR" --scores outputs/school_final/nyu --output outputs/school_final/analysis
python scripts/check_school_nyu.py --data "$NYU_DATA_DIR" --scores outputs/school_final/nyu --predictions outputs/school_final/nyu --output outputs/school_final/nyu/verification.json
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
