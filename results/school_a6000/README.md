> Historical online-SAM model results. The official model is now [four_13_gpu](../../docs/part3.md); its same-device comparison is in [part3_efficient](../part3_efficient/README.md). These A6000 numbers are retained unchanged.

# School-node experiments

The measurements in this directory come from the course Linux node with an NVIDIA RTX A6000. All NYU tables use the same 654 official test images and the same frozen checkpoints. The [reproduction guide](../../docs/school-reproduction.md) gives commands and input sources.

| NYU method | AbsRel ↓ | RMSE (m) ↓ | δ1 (%) ↑ | Canny F1 ↑ |
|---|---:|---:|---:|---:|
| Raw UniDepthV2 | 0.11454 | 0.39887 | 89.217 | 0.52022 |
| + global scale | 0.10164 | 0.39639 | 89.630 | 0.52022 |
| + recurrent correction (base) | 0.09889 | 0.38067 | 90.465 | 0.52075 |
| Base + continued regression | 0.09868 | 0.37994 | 90.473 | 0.52408 |
| Base + unrolled loss only | 0.09860 | 0.37987 | 90.470 | 0.52293 |
| Base + FM without SAM | 0.09876 | 0.38016 | 90.472 | 0.52176 |
| Base + SAM-guided FM | 0.09865 | 0.37989 | 90.474 | 0.52411 |

SAM-guided FM increased boundary F1 by 0.00336 over the frozen base (95% scene-bootstrap interval 0.00138 to 0.00529). On the same images its advantage over continued displacement regression was 0.00003 (interval −0.00108 to 0.00087). Median wall time from RGB to metric depth was 45.9 ms for the raw model, 1.676 s for the full pipeline and 185.4 ms for mask-free FM.

| Part | Measurements and artifacts |
|---|---|
| 1. Stereo geometry | [15 scene scores](stereo/per_scene.csv), [coverage and error](stereo/metrics.json), [CPU timing](stereo/timing.json) |
| 1–2. Relative video depth | [70-frame synchronized comparison](video/rgb_depth_comparison.mp4), [segment observations](video/segment_observations.md), [decoder and input audit](video/audit.json) |
| 2. RGB-only metric depth | [Raw UniDepthV2](nyu/raw.csv), [range, crop and aggregation protocol](../../depth_project/protocol.py) |
| 3. Boundary refinement | [Seven means](analysis/means.csv), [paired differences and scene bootstrap intervals](analysis/paired.csv), [summary](nyu/summary.json) |
| 3. Efficiency | [Time and peak memory for raw, full and mask-free pipelines](efficiency/timing_summary.json) |
| 3. Cases and application | [Three difficult NYU cases](figures/nyu_cases.png), [fixed-settings blur comparison](figures/nyu_application.png), [video demo](video/depth_aware_blur_demo.mp4) |
| Reproduction checks | [School input and weight checksums](nyu/provenance.json), [independent course-metric rescore](nyu/verification.json), [school vs. team results by metric](analysis/school_vs_published.csv), [four-image audit](analysis/four_image_audit.json) |

The seven rows follow the same inference and scoring protocol. `raw` is the pretrained RGB-only backbone. `calibrated` applies the fixed training-set scale. `base` adds the frozen recurrent corrector. `fm_13` adds mask-guided displacement to the base. `continued_13` uses displacement regression, `rollout_13` omits the FM matching loss, and `nosam_fm_13` removes SAM from the refinement pipeline. Each ID in a CSV is a zero-based row index into the NYU labeled file. RMSE is in metres, and per-image metrics are averaged with equal image weight.

The official video source supplies 70 frames at 24 fps. Both video predictions have independent, fixed clip-wide scales. Video depth is relative, and the source provides no reference depth for a temporal accuracy measurement.
