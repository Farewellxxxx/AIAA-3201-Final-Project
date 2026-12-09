> 当前正式模型已统一切换为[四步蒸馏＋GPU (`four_13_gpu`)](part3.md)，并已完成学校 RTX A6000 全量重跑与报告更新（见根目录 [README.md](../README.md) 与 [results/school_a6000/README.md](../results/school_a6000/README.md)）。本页保留立体/视频复现、历史在线 SAM 对照及新版 `depth_results.zip` 打包命令。

# Reproduce the school-node evaluation

Run commands from the repository root. The school run used Linux, Python 3.10.12, PyTorch 2.7.1 with CUDA 12.8, torchvision 0.22.1 and an RTX A6000. The package versions are in [the Part 3 requirements](../part3/requirements.txt). The [Part 3 instructions](../part3/README.md) give upstream revisions, model hashes, the supervised training procedure and commands for working with the released weights.

## Inputs and environment

1. Prepare the official NYU labeled MAT and split, the Middlebury quarter-resolution training pairs and ground truth, and the official rollercoaster clip. Use the original source assets and the Small checkpoints specified in [the resource lock](../resources.lock.json). The existing `scripts/download.py --group all` downloader runs under Python 3.11 or later. School users can also copy verified course assets into a private working directory.
2. Set up the separate Part 3 environment, clone the pinned official UniDepth and SAM sources, and verify the UniDepth and SAM ViT-B weights as described in [the installation instructions](../part3/README.md). For the video task, provide the pinned DA V2 and VDA sources under `third_party/` and both Small checkpoints under `checkpoints/`. The archive for VDA includes the required clip.
3. Run `python part3/run.py init` and `python part3/run.py legacy-check`. Use the published split, scale, learned weights and development-selected step/strength. Set `NYU_DATA_DIR`, `UNIDEPTH_CHECKPOINT` or `SAM_WEIGHT` when the actual asset locations differ from the defaults. Each distinct run configuration needs its own output and cache directories. Make room for at least 5.7 GB of NYU evaluation predictions alone when keeping all seven methods.

## Stereo and video

```bash
python scripts/stereo_part1.py --data-root data/middlebury --output-root results/stereo --threads 4 --timing-repeats 5
python scripts/video.py --input-size 294 --allow-short-clip
python scripts/school_media_verify.py stereo --results results/stereo --source data/middlebury
python scripts/school_media_verify.py video --results results/video --source third_party/Video-Depth-Anything/assets/example_videos/davis_rollercoaster.mp4
```

Stereo uses the school node's CPU. Average the overlap MAE and coverage equally across the 15 scenes. For the video comparison, both networks see the same 70 frames at 24 FPS. The 294 input setting gives a 294 × 518 network tensor and a 360 × 640 output. The stored video arrays represent relative depth, and each method has its own fixed range across the clip. The verified school outputs are in [stereo](../results/school_a6000/stereo) and [video](../results/school_a6000/video).

## Single-image metric depth and boundary refinement

```bash
export NYU_DATA_DIR="${NYU_DATA_DIR:-$PWD/data/nyu}"
python part3/predict_unidepth.py --split test
python scripts/school_nyu.py --output outputs/school_final/nyu
```

The first command generates RGB-only raw depth. The second uses those predictions for seven paired methods. Its raw, calibrated, recurrent base and static FM rows isolate each stage of the final method. Continued displacement regression, iteration without the FM matching objective, and FM without SAM provide the three matched controls. The same released seed-13 weights are used throughout the seven-row comparison.

The evaluator splits the official 654 IDs into shards of 32 (the last is shorter). The first shard contains the visual case IDs for early backup. Selection and weights stay frozen throughout, and the joined CSVs use official split order. On retry, the published runner checks runtime weights, source files and dataset identity against its initial manifest. It checks cached inputs, score files and saved-depth hashes before reusing a shard. Each shard saves all seven sets of floating-point predictions under `shards/<offset>/predictions/<method>/`. Representative case arrays are also collected under `predictions/<method>/` for making figures and packaging the submission. The top-level `summary.json` is written after all IDs pass the coverage and course-metric checks.

```bash
python scripts/analyze_nyu_pairs.py --data "$NYU_DATA_DIR" --scores outputs/school_final/nyu --output outputs/school_final/analysis
python scripts/check_school_nyu.py --data "$NYU_DATA_DIR" --scores outputs/school_final/nyu --predictions outputs/school_final/nyu --output outputs/school_final/nyu/verification.json
python scripts/figure_nyu_cases.py --data "$NYU_DATA_DIR" --scores outputs/school_final/nyu --predictions outputs/school_final/nyu/predictions --output outputs/school_final/figures
python scripts/benchmark_nyu_pipeline.py --output outputs/school_final/efficiency
```

The benchmark uses fresh processes, resident weights and preloaded RGB. Time includes the raw network, any required SAM inference and CPU geometry, and the return of the float32 depth array. It excludes disk I/O and scoring. The published team development run on RTX 5060 Ti is available in [its original results directory](../results/part3). Device-specific observations and the same-input four-image audit accompany the [school results](../results/school_a6000).

## Rebuild the paper and submission archive

The committed LaTeX tables and figure assets are sufficient for an offline PDF build. Install a LaTeX distribution with the CVPR template dependencies (including `times`, `natbib` and `hyperref`). From the repository root:

```bash
cd report
pdflatex -interaction=nonstopmode -halt-on-error -jobname=Project3_Final_Report main.tex
bibtex Project3_Final_Report
pdflatex -interaction=nonstopmode -halt-on-error -jobname=Project3_Final_Report main.tex
pdflatex -interaction=nonstopmode -halt-on-error -jobname=Project3_Final_Report main.tex
```

To regenerate the report's inputs from the unified school results, run `python report/make_media.py`, `python report/make_results.py`, and `python report/make_costs.py` from the repository root (Figure 1 uses the committed vector diagram `report/figures/pipeline.pdf`). To rebuild the depth profile, run `python report/make_profile.py --data "$NYU_DATA_DIR" --predictions outputs/part3_efficient/case_predictions --final-method four_13 --output report/figures/profile.pdf`. Boundary rescoring uses the measured environment's NumPy 1.26.4 and OpenCV 4.11.0, recorded with the [runtime hashes](../results/school_a6000/nyu_efficient/provenance.json).

The course submission contains the PDF and `depth_results.zip`. To rebuild the published package from the unified school files, supply the representative NYU case arrays (`raw`, `base`, `four_13`, and legacy `fm_13`) and both video NPZ/JSON pairs:

```bash
python scripts/package_school_outputs.py \
  --predictions outputs/school_final/nyu/predictions \
  --efficient-predictions outputs/part3_efficient/case_predictions \
  --video-arrays results/video \
  --output submission/depth_results.zip
```

The packager compares those 16 files (12 case depths and 4 video files) to the [school submission manifest](../results/school_a6000/submission_inputs.json) before writing the archive. Different hardware or dependencies can give different floating-point results. Fresh run outputs remain in their own evaluation directories for comparison. The ZIP contains the synchronized comparison, blur demo, 70-frame floating-point sequences, three NYU cases with `raw`/`base`/`four_13`/`fm_13` float32 metric predictions, the 8-column `nyu_cases.png` and `nyu_application.png`, all unified A6000 quantitative tables, and a SHA-256 inventory. The complete 654-image predictions are kept separately in the evaluation archives. The public repository contains the learned refinement checkpoints and links to the larger upstream model weights.
