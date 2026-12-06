"""Audit the original disparity arrays and video exports against their source inputs."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

import _bootstrap
from depth_project.protocol import fixed_range
from depth_project.video_render import load_depths, source_sha256
from stereo_part1 import SCENES, read_calibration, read_pfm, resolve_middlebury_roots


def verify_stereo(results, data):
    pairs, gt_root = resolve_middlebury_roots(data)
    with (results / "per_scene.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if sorted(row["scene"] for row in rows) != sorted(SCENES):
        raise ValueError("The CSV must contain each of the 15 trainQ scenes once")
    scene_shapes = {}
    errors, coverages = [], []
    for row in rows:
        scene = row["scene"]
        prefix = results / "predictions"
        disparity = np.load(prefix / f"{scene}_disparity_px.npy", allow_pickle=False)
        depth = np.load(prefix / f"{scene}_depth_m.npy", allow_pickle=False)
        mask = cv2.imread(str(prefix / f"{scene}_invalid.png"), cv2.IMREAD_GRAYSCALE)
        gt = read_pfm(gt_root / scene / "disp0GT.pfm")
        cal = read_calibration(pairs / scene / "calib.txt")
        size = (int(cal["height"]), int(cal["width"]))
        if any(image is None or image.shape != size for image in (disparity, depth, mask, gt)):
            raise ValueError(f"{scene}: output dimensions differ from calibration")
        pred_valid = np.isfinite(disparity) & (disparity > 0)
        gt_valid = np.isfinite(gt) & (gt > 0)
        overlap = pred_valid & gt_valid
        if not np.array_equal(mask, (~pred_valid).astype(np.uint8) * 255):
            raise ValueError(f"{scene}: invalid disparity mask differs")
        valid_z = pred_valid & ((disparity + cal["doffs"]) > 0)
        np.testing.assert_array_equal(np.isfinite(depth), valid_z)
        expected = (cal["focal_length_px"] * cal["baseline"]
                    / (disparity[valid_z] + cal["doffs"]) / 1000)
        np.testing.assert_allclose(depth[valid_z], expected, rtol=1e-6, atol=1e-7)
        error = float(np.mean(np.abs(gt[overlap] - disparity[overlap])))
        coverage = float(overlap.sum() / gt_valid.sum())
        np.testing.assert_allclose(error, float(row["disparity_mae_px_on_valid_overlap"]), atol=1e-6)
        np.testing.assert_allclose(coverage, float(row["valid_prediction_coverage"]), atol=1e-10)
        if gt_valid.sum() != int(row["valid_gt_pixels"]):
            raise ValueError(f"{scene}: GT mask size differs")
        errors.append(error)
        coverages.append(coverage)
        scene_shapes[scene] = list(size)
    summary = json.loads((results / "metrics.json").read_text())
    avg_error, avg_coverage = float(np.mean(errors)), float(np.mean(coverages))
    np.testing.assert_allclose(avg_error, summary["mean_disparity_mae_px_on_valid_overlap"], atol=1e-6)
    np.testing.assert_allclose(avg_coverage, summary["mean_valid_prediction_coverage"], atol=1e-10)
    return {"scenes_verified": len(errors), "scene_shapes_height_width": scene_shapes,
            "mean_scene_mae_px": avg_error, "mean_scene_coverage": avg_coverage,
            "checked": ["CSV scene identities", "positive-finite mask", "depth in meters", "disparity MAE",
                        "prediction coverage", "scene averages", "calibrated image dimensions"]}


def decode(path):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open {path.name}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = 0
        shape = None
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if shape is None:
                shape = frame.shape[:2]
            if shape != frame.shape[:2]:
                raise ValueError(f"{path.name}: varying frame size")
            count += 1
    finally:
        cap.release()
    if count == 0:
        raise ValueError(f"Empty video {path.name}")
    return count, fps, shape


def rail_samples(source, normalized_depths):
    """Describe the orange left-hand rail in the four illustrated frames."""
    cap = cv2.VideoCapture(str(source))
    samples = []
    try:
        for i in range(27):
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Source ended at {i}")
            if i < 23:
                continue
            resized = cv2.resize(frame, (640, 360))
            hsv = cv2.cvtColor(resized[40:220, 8:60], cv2.COLOR_BGR2HSV)
            rail = (hsv[:, :, 0] < 25) & (hsv[:, :, 1] > 120) & (hsv[:, :, 2] > 140)
            row = {"frame": i, "orange_pixels": int(rail.sum())}
            for model, depths in normalized_depths.items():
                row[model] = float(np.median(depths[i, 40:220, 8:60][rail]))
            samples.append(row)
    finally:
        cap.release()
    return samples


def verify_video(results, source):
    digest = source_sha256(source)
    count, fps, source_shape = decode(source)
    config = json.loads((results / "config.json").read_text())
    if (count, fps) != (70, 24) or config["frames"] != count or config["fps"] != fps:
        raise ValueError("Unexpected source frames, frame rate, or inference configuration")
    frame_shape = tuple(config["frame_shape"][:2])
    result = {"source_sha256": digest, "source_frames": count, "source_fps": fps,
              "source_height_width": list(source_shape), "depth_height_width": list(frame_shape),
              "fixed_clip_ranges": {}, "rendered_videos": {}}
    normalized = {}
    for model in ("dav2", "vda"):
        depths, _ = load_depths(results / f"{model}_depths.npz", digest, fps)
        if depths.shape != (count, *frame_shape):
            raise ValueError(f"{model}: frame shape differs")
        limits = fixed_range(depths)
        timing = json.loads((results / f"{model}_timing.json").read_text())
        np.testing.assert_allclose(limits, timing["normalization"], rtol=1e-7, atol=1e-7)
        result["fixed_clip_ranges"][model] = list(limits)
        normalized[model] = (depths - limits[0]) / max(limits[1] - limits[0], 1e-8)
    result["rail_region_median_clip_normalized_depth"] = rail_samples(source, normalized)
    for name in ("rgb_depth_comparison.mp4", "depth_aware_blur_demo.mp4"):
        n, rate, shape = decode(results / name)
        if n != count or abs(rate-fps) > 0.01 or shape != (frame_shape[0]+38, frame_shape[1]*3):
            raise ValueError(f"{name}: decoded properties differ")
        result["rendered_videos"][name] = {"decoded_frames": n, "fps": rate,
                                          "height_width": list(shape), "sha256": source_sha256(results / name)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("stereo", "video"))
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True,
                        help="Middlebury data root for stereo, source MP4 for video")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    audit = verify_stereo if args.mode == "stereo" else verify_video
    result = json.dumps(audit(args.results, args.source), indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result)
    print(result)


if __name__ == "__main__":
    main()
