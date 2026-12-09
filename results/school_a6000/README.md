# School-node experiments (Unified RTX A6000)

All measurements in this directory come from the course Linux node with an **NVIDIA RTX A6000** (PyTorch 2.7.1, CUDA 12.8, NumPy 1.26.4, OpenCV 4.11.0). Every NYU row shares the exact same 654 official test images, identical cached RGB-only UniDepthV2 ViT-S float32 predictions (verified max discrepancy `0.0` across shared `raw` and `calibrated` rows), and frozen checkpoints.

## Official Distilled GPU Pipeline & Controlled Ablations (654 Test Images)

| Method | Params (M) | AbsRel ↓ | RMSE (m) ↓ | δ₁ (%) ↑ | Band AbsRel ↓ | Canny F1 ↑ | Jump F1 ↑ | Median (ms) ↓ | Peak (MiB) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pretrained UniDepthV2 ViT-S (raw) | 34.18 | 0.114544 | 0.39887 | 89.217 | 0.15354 | 0.52022 | 0.47847 | 55.5 | 491 |
| + Global scale (`s = 0.938853`) | 34.18 | 0.101643 | 0.39639 | 89.630 | 0.13995 | 0.52022 | 0.47847 | — | — |
| + Frozen 4-step recurrent base | 34.57 | 0.098891 | 0.38067 | 90.465 | 0.13827 | 0.52075 | 0.48057 | — | — |
| **+ Distilled student + GPU warp (`four_13_gpu`, official)** | **34.81** | **0.098683** | **0.37996** | **90.477** | **0.13670** | **0.52363** | **0.48826** | **94.1** | **498** |
| Online SAM + CPU geom. (`fm_13`, quality ref.) | 128.43 | 0.098653 | 0.37989 | 90.474 | 0.13650 | 0.52411 | 0.48788 | 2395.8 | 2,236 |
| Base + FM without masks (`nosam_fm_13`) | 34.69 | 0.098763 | 0.38016 | 90.472 | 0.13732 | 0.52176 | 0.48494 | 296.9 | 494 |
| Distilled student + unadapted head (`four_13_unadapted`) | 34.81 | 0.098768 | 0.38019 | 90.472 | 0.13736 | 0.52237 | 0.48531 | — | — |
| Distilled student + CPU geometry (`four_13_cpu`) | 34.81 | 0.098683 | 0.37996 | 90.477 | 0.13670 | 0.52363 | 0.48826 | 189.8 | 498 |
| 1-step base + distilled GPU warp (`single_13`) | 34.81 | 0.098128 | 0.38024 | 90.458 | 0.13534 | 0.52090 | 0.48640 | 72.9 | 498 |

*(Archived legacy online-SAM objective controls `continued_13` and `rollout_13` remain preserved in [nyu/](nyu/).)*

- **Key A6000 findings:** Official `four_13_gpu` achieves a **25.5×** end-to-end speedup (60× faster post-processing: 2,337.4 ms → 38.9 ms), **73%** parameter reduction, and **78%** peak VRAM reduction over online SAM, while significantly outperforming frozen base (+0.00287 Canny F1), mask-free (+0.00187), unadapted head (+0.00125), and 1-step base (+0.00272). Across three head seeds (13/37/73) on the same A6000 inputs, mean Canny F1 is `0.52216` vs. `0.52354` for online SAM (`-0.00138`, 95% CI `[-0.00236, -0.00040]`), honestly confirming a non-lossless deployment trade-off.

## Artifacts Index

| Category | Directory / Files |
|---|---|
| Official distilled NYU scores & checks | [nyu_efficient/](nyu_efficient/) (`summary.json`, 12 CSVs, `verification.json`, `provenance.json`, `portable_checks.json`) |
| Unified paired bootstrap & 3-seed audit | [analysis_efficient/](analysis_efficient/) (`means.csv`, `paired.csv`, `seed_summary.json`, `paired_protocol.json`) |
| Isolated 6-method A6000 timing/VRAM | [efficiency_efficient/](efficiency_efficient/) (`benchmark.json`, `benchmark_*.json`) |
| Historical online-SAM NYU & 3-seed records | [nyu/](nyu/) (`raw..fm_13`, `fm_37`, `fm_73`, `verification.json`) · [analysis/](analysis/) · [efficiency/](efficiency/) |
| Part 1 stereo geometry | [stereo/per_scene.csv](stereo/per_scene.csv) · [stereo/metrics.json](stereo/metrics.json) · [stereo/timing.json](stereo/timing.json) |
| Part 1–2 relative video depth (70 frames, 24 fps) | [video/rgb_depth_comparison.mp4](video/rgb_depth_comparison.mp4) · [video/depth_aware_blur_demo.mp4](video/depth_aware_blur_demo.mp4) · [video/audit.json](video/audit.json) |
| Qualitative & blur figures | [figures/nyu_cases.png](figures/nyu_cases.png) (8-column with UniDepthV2 & Raw edges) · [figures/nyu_application.png](figures/nyu_application.png) · [figures/nyu_figures.json](figures/nyu_figures.json) |
