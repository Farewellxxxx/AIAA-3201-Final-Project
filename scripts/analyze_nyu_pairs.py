"""Check the official NYU rows, compute image-weighted means and paired scene intervals."""
import argparse
import csv
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("raw", "calibrated", "base", "continued_13", "rollout_13", "nosam_fm_13", "fm_13")
PAIR_METRICS = ("absrel", "rmse", "delta1", "boundary_absrel", "canny_edge_f1", "hard_edge_f1",
                "edge_accuracy_px", "edge_completeness_px", "RGB_only_false_edge_fraction")
SMALLER = {"absrel", "rmse", "boundary_absrel", "edge_accuracy_px", "edge_completeness_px",
           "RGB_only_false_edge_fraction"}
PR_FILES = {"raw": "transfer_base_raw", "calibrated": "transfer_base_calibrated",
            "base": "test_base", "continued_13": "selected_continued_13",
            "rollout_13": "selected_rollout_13", "nosam_fm_13": "selected_nosam_fm_13",
            "fm_13": "selected_fm_13"}


def read_method(path, expected):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        keys = [key for key in reader.fieldnames if key != "id"]
        rows = {}
        for row in reader:
            image_id = int(row["id"])
            if image_id in rows:
                raise ValueError(f"Duplicate image {image_id} in {path}")
            rows[image_id] = [float(row[key]) for key in keys]
    if set(rows) != set(expected):
        raise ValueError(f"{path} does not match the {len(expected)} official image IDs")
    columns = np.asarray([rows[i] for i in expected], dtype=np.float64).T
    if not np.isfinite(columns).all():
        raise ValueError(f"Non-finite score in {path}")
    return dict(zip(keys, columns))


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--scores", type=Path, default=ROOT / "results/school_a6000/nyu")
    parser.add_argument("--output", type=Path, default=ROOT / "results/school_a6000/analysis")
    parser.add_argument("--published", type=Path, default=ROOT / "results/part3")
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261207)
    args = parser.parse_args()
    ids = np.asarray(loadmat(args.data / "splits.mat")["testNdxs"]).ravel().astype(int) - 1
    if len(ids) != 654 or len(np.unique(ids)) != 654:
        raise ValueError("Expected 654 distinct official test images")
    with h5py.File(args.data / "nyu_depth_v2_labeled.mat", "r") as data:
        scenes = ["".join(chr(int(c)) for c in data[data["scenes"][0, i]][:].ravel()) for i in ids]
    unique_scenes, groups = np.unique(scenes, return_inverse=True)
    n_scenes = len(unique_scenes)
    counts = np.bincount(groups)
    if args.resamples < 100:
        raise ValueError("Use at least 100 bootstrap samples")
    rng = np.random.default_rng(args.seed)
    multiplicities = rng.multinomial(n_scenes, np.full(n_scenes, 1 / n_scenes), size=args.resamples)
    # Sampling entire scenes preserves within-scene pairing. Dividing by all sampled
    # images (variable denominator) targets the course's image-weighted mean.
    resample_sizes = multiplicities @ counts
    methods = {name: read_method(args.scores / f"{name}.csv", ids) for name in METHODS}
    means = [{"method": name, "images": len(ids), **{k: float(v.mean()) for k, v in scores.items()}}
             for name, scores in methods.items()]
    differences = []
    for control in METHODS[:-1]:
        for metric in PAIR_METRICS:
            delta = methods["fm_13"][metric] - methods[control][metric]
            sums = np.bincount(groups, weights=delta)
            draws = (multiplicities @ sums) / resample_sizes
            lo, hi = np.percentile(draws, [2.5, 97.5])
            benefits = -delta if metric in SMALLER else delta
            differences.append({
                "method": "fm_13", "control": control, "metric": metric,
                "mean_delta": float(delta.mean()), "ci95_lo": float(lo), "ci95_hi": float(hi),
                "improved_images": int((benefits > 0).sum()), "tied_images": int((benefits == 0).sum()),
                "worsened_images": int((benefits < 0).sum()), "images": len(ids), "scenes": n_scenes,
            })
    args.output.mkdir(parents=True, exist_ok=True)
    write_table(args.output / "means.csv", means)
    write_table(args.output / "paired.csv", differences)
    published = {name: read_method(args.published / f"{filename}.csv", ids)
                 for name, filename in PR_FILES.items()}
    alignment = []
    for metric in ("absrel", "rmse", "delta1", "canny_edge_f1"):
        for name in (*METHODS, "fm_13_minus_base"):
            if name == "fm_13_minus_base":
                school_values = methods["fm_13"][metric] - methods["base"][metric]
                original = published["fm_13"][metric] - published["base"][metric]
            else:
                school_values = methods[name][metric]
                original = published[name][metric]
            delta = school_values - original
            discrepancy = np.abs(delta)
            worst_ids = ids[discrepancy == discrepancy.max()]
            alignment.append({
                "method_or_contrast": name, "metric": metric, "images": len(ids),
                "school_mean": float(school_values.mean()), "published_mean": float(original.mean()),
                "mean_school_minus_published": float(delta.mean()), "mean_abs_diff": float(discrepancy.mean()),
                "max_abs_diff": float(discrepancy.max()), "worst_zero_based_ids": " ".join(map(str, worst_ids)),
            })
    write_table(args.output / "school_vs_published.csv", alignment)
    info = {
        "official_images": len(ids), "scene_count": n_scenes,
        "min_images_per_scene": int(counts.min()), "max_images_per_scene": int(counts.max()),
        "bootstrap": {"resamples": args.resamples, "seed": args.seed,
                      "interval": "2.5th and 97.5th percentiles of paired image-weighted mean differences",
                      "unit": "NYU scenes (scene instance string from MAT), sampled uniformly with replacement",
                      "scope": "Sampling uncertainty over test scenes conditional on these fixed trained weights."},
        "sign": "fm_13 minus control; positive favors full for delta1 and both F1 scores.",
        "image_counts": "Exact strict comparison on full-precision per-image CSV values; ties counted separately.",
        "publication_alignment": {"source_directory": "results/part3", "files": PR_FILES,
                                  "sign": "school minus published. fm_13_minus_base is the contrast formed within each device run first."},
    }
    (args.output / "paired_protocol.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"{len(ids)} images, {n_scenes} scenes, {len(differences)} paired intervals")


if __name__ == "__main__":
    main()
