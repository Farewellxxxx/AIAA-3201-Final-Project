"""Package the report's data products from the public results and private predictions."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
LEGACY_MODELS = ("raw", "calibrated", "base", "fm_13", "continued_13", "rollout_13", "nosam_fm_13")
EFFICIENT_MODELS = (
    "raw", "calibrated", "base", "single_base", "four_13_unadapted",
    "four_13_cpu", "four_13", "four_37", "four_73", "single_13", "single_37", "single_73",
)
CASES = (87, 468, 516)
CONTENTS = """AIAA 3201 Project 3 — Unified School RTX A6000 Depth Results

video/rgb_depth_comparison.mp4 compares RGB, frame-wise Depth Anything V2 Small
and Video Depth Anything Small on the same 70 source frames at 24 FPS. Each model
uses its own fixed clip-wide relative-depth scale. The source provides 70 frames.
video/depth_aware_blur_demo.mp4 shows the video application. The paired static
application image in figures/nyu_application.png compares raw UniDepthV2 against
the official distilled four_13_gpu depth using the same fixed-focus blur settings.

nyu_efficient/ contains the official distilled four_13_gpu results, three-seed
runs, and ablation controls on all 654 official NYU Depth V2 test images.
nyu/ preserves the online-SAM teacher (including seeds 13/37/73) and legacy
control methods evaluated on the exact same cached A6000 UniDepthV2 predictions.
nyu/predictions/ contains float32 metric depth in metres for the three report
cases (IDs 87, 468, 516) across raw, base, official four_13, and online-SAM fm_13.
video/ also contains both floating-point relative-depth sequences and source metadata.
stereo/ contains the 15-scene Middlebury StereoSGBM geometry results.
analysis_efficient/, efficiency_efficient/, analysis/, efficiency/, and figures/
(including the 8-column nyu_cases.png) contain the statistical comparisons, unified
A6000 timing benchmarks, and visual evidence.
SHA256SUMS.txt records content hashes.
"""


def package(public, predictions, video_arrays, output, efficient_predictions=None):
    eff_preds = efficient_predictions or predictions
    summary = json.loads((public / "nyu/summary.json").read_text())
    if summary["count"] != 654 or not summary["complete_official_test"] or set(summary["methods"]) != set(LEGACY_MODELS):
        raise ValueError("Packaging requires all seven legacy control methods on the complete official test set")
    eff_summary = json.loads((public / "nyu_efficient/summary.json").read_text())
    if eff_summary["count"] != 654 or not eff_summary["complete_official_test"] or not set(EFFICIENT_MODELS).issubset(eff_summary["methods"]):
        raise ValueError("Packaging requires all official efficient methods on the complete official test set")
    required = [
        "submission_inputs.json",
        "nyu/summary.json", "nyu/provenance.json", "nyu/verification.json",
        "nyu/fm_37.csv", "nyu/fm_73.csv",
        "nyu_efficient/summary.json", "nyu_efficient/provenance.json",
        "nyu_efficient/verification.json", "nyu_efficient/portable_checks.json",
        "stereo/per_scene.csv", "stereo/timing.json",
        "video/rgb_depth_comparison.mp4", "video/depth_aware_blur_demo.mp4",
        "figures/nyu_cases.png", "figures/nyu_application.png", "figures/nyu_figures.json",
        "video/timing_repeat/conditions.json", "video/timing_repeat/dav2_timing.json",
        "video/timing_repeat/vda_timing.json",
        "analysis/means.csv", "analysis/paired.csv", "analysis/school_vs_published.csv",
        "analysis_efficient/means.csv", "analysis_efficient/paired.csv",
        "analysis_efficient/paired_protocol.json", "analysis_efficient/seed_summary.json",
        "efficiency/timing_summary.json",
        "efficiency_efficient/benchmark.json",
    ]
    required += [f"nyu/{method}.csv" for method in LEGACY_MODELS]
    required += [f"nyu_efficient/{method}.csv" for method in EFFICIENT_MODELS]
    for relative in required:
        if not (public / relative).is_file():
            raise FileNotFoundError(public / relative)
    files = {p.relative_to(public).as_posix(): p for p in public.rglob("*")
             if p.is_file() and p.suffix.lower() in {".csv", ".json", ".png", ".jpg", ".mp4", ".md"}}
    inputs = {}
    for method in ("raw", "base", "four_13"):
        for image_id in CASES:
            name = f"{method}/{image_id:04d}.npy"
            inputs["nyu/predictions/" + name] = eff_preds / name
    for image_id in CASES:
        name = f"fm_13/{image_id:04d}.npy"
        inputs["nyu/predictions/" + name] = predictions / name
    for model in ("dav2", "vda"):
        for suffix in ("npz", "json"):
            name = f"{model}_depths.{suffix}"
            inputs["video/" + name] = video_arrays / name
    expected = json.loads((public / "submission_inputs.json").read_text())["sha256"]
    if set(inputs) != set(expected):
        raise ValueError("The release manifest must identify the twelve case depths and four video files.")
    files.update(inputs)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False, suffix=".zip") as f:
        temp = Path(f.name)
    try:
        with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED, compresslevel=4) as archive:
            hashes = []
            archive.writestr("README.txt", CONTENTS)
            hashes.append(f"{hashlib.sha256(CONTENTS.encode()).hexdigest()}  README.txt")
            for name, path in sorted(files.items()):
                content = path.read_bytes()
                digest = hashlib.sha256(content).hexdigest()
                if name in inputs and digest != expected[name]:
                    raise ValueError(f"{name} differs from the run documented by the public tables and videos.")
                compression = zipfile.ZIP_STORED if path.suffix in {".npz", ".mp4", ".png", ".jpg"} else zipfile.ZIP_DEFLATED
                archive.writestr(name, content, compress_type=compression)
                hashes.append(f"{digest}  {name}")
            archive.writestr("SHA256SUMS.txt", "\n".join(hashes) + "\n")
        with zipfile.ZipFile(temp) as archive:
            failed = archive.testzip()
            if failed:
                raise ValueError(f"ZIP CRC failed: {failed}")
        os.replace(temp, output)
    finally:
        temp.unlink(missing_ok=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--public", type=Path, default=ROOT / "results/school_a6000")
    p.add_argument("--predictions", type=Path, required=True, help="Directory holding legacy fm_13 (and optional raw/base) subdirectories")
    p.add_argument("--efficient-predictions", type=Path, default=None, help="Directory holding official raw, base, and four_13 subdirectories")
    p.add_argument("--video-arrays", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    package(args.public, args.predictions, args.video_arrays, args.output, args.efficient_predictions)
