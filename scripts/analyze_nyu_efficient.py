"""Analyze unified school-node efficient + legacy NYU runs with 215-scene bootstrap CIs."""
import argparse
import csv
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
EFFICIENT_METHODS = (
    "raw", "calibrated", "base", "single_base",
    "four_13_unadapted", "four_13_cpu",
    "four_13", "four_37", "four_73",
    "single_13", "single_37", "single_73",
)
LEGACY_METHODS = ("raw", "calibrated", "base", "continued_13", "rollout_13", "nosam_fm_13", "fm_13")
PAIR_METRICS = (
    "absrel", "rmse", "delta1", "boundary_absrel",
    "canny_edge_f1", "hard_edge_f1",
    "edge_accuracy_px", "edge_completeness_px", "RGB_only_false_edge_fraction",
)
SMALLER = {
    "absrel", "rmse", "boundary_absrel",
    "edge_accuracy_px", "edge_completeness_px", "RGB_only_false_edge_fraction",
}


def read_method(path, expected):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        keys = [k for k in reader.fieldnames if k != "id"]
        rows = {}
        for row in reader:
            image_id = int(row["id"])
            if image_id in rows:
                raise ValueError(f"Duplicate image {image_id} in {path}")
            rows[image_id] = [float(row[k]) for k in keys]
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


def bootstrap_contrast(a_vals, b_vals, metric, groups, multiplicities, resample_sizes):
    delta = a_vals - b_vals
    sums = np.bincount(groups, weights=delta)
    draws = (multiplicities @ sums) / resample_sizes
    lo, hi = np.percentile(draws, [2.5, 97.5])
    benefits = -delta if metric in SMALLER else delta
    return {
        "mean_delta": float(delta.mean()),
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "improved_images": int((benefits > 0).sum()),
        "tied_images": int((benefits == 0).sum()),
        "worsened_images": int((benefits < 0).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--efficient-scores", type=Path, default=ROOT / "results/school_a6000/nyu_efficient")
    parser.add_argument("--legacy-scores", type=Path, default=ROOT / "results/school_a6000/nyu")
    parser.add_argument("--legacy-seeds", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=ROOT / "results/school_a6000/analysis_efficient")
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
    rng = np.random.default_rng(args.seed)
    multiplicities = rng.multinomial(n_scenes, np.full(n_scenes, 1 / n_scenes), size=args.resamples)
    resample_sizes = multiplicities @ counts

    eff = {m: read_method(args.efficient_scores / f"{m}.csv", ids) for m in EFFICIENT_METHODS}
    leg = {m: read_method(args.legacy_scores / f"{m}.csv", ids) for m in LEGACY_METHODS}

    # Verify identical raw and calibrated predictions across legacy and efficient school A6000 runs.
    raw_cal_audit = {}
    for shared in ("raw", "calibrated"):
        diffs = {k: float(np.max(np.abs(eff[shared][k] - leg[shared][k]))) for k in PAIR_METRICS}
        raw_cal_audit[shared] = diffs
        if max(diffs.values()) > 1e-10:
            raise ValueError(f"Mismatch between legacy and efficient {shared}: {diffs}")
    base_diff = {k: float(np.mean(eff["base"][k] - leg["base"][k])) for k in PAIR_METRICS}

    all_methods = {
        "raw": eff["raw"],
        "calibrated": eff["calibrated"],
        "legacy_base": leg["base"],
        "base": eff["base"],
        "single_base": eff["single_base"],
        "continued_13": leg["continued_13"],
        "rollout_13": leg["rollout_13"],
        "nosam_fm_13": leg["nosam_fm_13"],
        "fm_13": leg["fm_13"],
        "four_13_unadapted": eff["four_13_unadapted"],
        "four_13_cpu": eff["four_13_cpu"],
        "four_13": eff["four_13"],
        "four_37": eff["four_37"],
        "four_73": eff["four_73"],
        "single_13": eff["single_13"],
        "single_37": eff["single_37"],
        "single_73": eff["single_73"],
    }
    has_legacy_3seed = False
    if args.legacy_seeds and (args.legacy_seeds / "fm_37.csv").exists() and (args.legacy_seeds / "fm_73.csv").exists():
        all_methods["fm_37"] = read_method(args.legacy_seeds / "fm_37.csv", ids)
        all_methods["fm_73"] = read_method(args.legacy_seeds / "fm_73.csv", ids)
        has_legacy_3seed = True

    means = [
        {"method": name, "images": len(ids), **{k: float(v.mean()) for k, v in scores.items()}}
        for name, scores in all_methods.items()
    ]

    contrasts = [
        ("four_13", "raw"),
        ("four_13", "calibrated"),
        ("four_13", "base"),
        ("four_13", "legacy_base"),
        ("four_13", "nosam_fm_13"),
        ("four_13", "fm_13"),
        ("four_13", "four_13_unadapted"),
        ("four_13", "four_13_cpu"),
        ("four_13", "single_13"),
        ("single_13", "single_base"),
        ("single_13", "fm_13"),
        ("fm_13", "legacy_base"),
        ("fm_13", "continued_13"),
        ("fm_13", "rollout_13"),
        ("fm_13", "nosam_fm_13"),
    ]
    paired_rows = []
    for method, control in contrasts:
        for metric in PAIR_METRICS:
            stats = bootstrap_contrast(
                all_methods[method][metric],
                all_methods[control][metric],
                metric,
                groups,
                multiplicities,
                resample_sizes,
            )
            paired_rows.append({
                "method": method,
                "control": control,
                "metric": metric,
                **stats,
                "images": len(ids),
                "scenes": n_scenes,
            })

    # Three-seed summaries and seed-averaged scene bootstrap contrasts.
    seed_groups = {
        "four": ("four_13", "four_37", "four_73"),
        "single": ("single_13", "single_37", "single_73"),
    }
    if has_legacy_3seed:
        seed_groups["online_sam"] = ("fm_13", "fm_37", "fm_73")
    seed_summary = {}
    seed_avg_arrays = {}
    for family, members in seed_groups.items():
        seed_summary[family] = {}
        seed_avg_arrays[family] = {}
        for metric in PAIR_METRICS:
            per_seed_means = [float(all_methods[m][metric].mean()) for m in members]
            seed_summary[family][metric] = {
                "mean": float(np.mean(per_seed_means)),
                "sample_std": float(np.std(per_seed_means, ddof=1)),
                "per_seed": dict(zip(members, per_seed_means)),
            }
            seed_avg_arrays[family][metric] = np.mean([all_methods[m][metric] for m in members], axis=0)

    seed_contrast_specs = [
        ("four_3seed vs base", seed_avg_arrays["four"], all_methods["base"]),
        ("four_3seed vs nosam_fm_13", seed_avg_arrays["four"], all_methods["nosam_fm_13"]),
        ("four_3seed vs fm_13", seed_avg_arrays["four"], all_methods["fm_13"]),
        ("single_3seed vs four_3seed", seed_avg_arrays["single"], seed_avg_arrays["four"]),
        ("single_3seed vs single_base", seed_avg_arrays["single"], all_methods["single_base"]),
    ]
    if has_legacy_3seed:
        seed_contrast_specs.extend([
            ("four_3seed vs online_sam_3seed", seed_avg_arrays["four"], seed_avg_arrays["online_sam"]),
            ("single_3seed vs online_sam_3seed", seed_avg_arrays["single"], seed_avg_arrays["online_sam"]),
        ])
    seed_contrasts = {}
    for label, a_arr, b_arr in seed_contrast_specs:
        seed_contrasts[label] = {
            metric: bootstrap_contrast(
                a_arr[metric], b_arr[metric], metric, groups, multiplicities, resample_sizes
            )
            for metric in PAIR_METRICS
        }

    args.output.mkdir(parents=True, exist_ok=True)
    write_table(args.output / "means.csv", means)
    write_table(args.output / "paired.csv", paired_rows)
    (args.output / "seed_summary.json").write_text(
        json.dumps({"seed_summary": seed_summary, "seed_averaged_contrasts": seed_contrasts}, indent=2) + "\n",
        encoding="utf-8",
    )
    info = {
        "official_images": len(ids),
        "scene_count": n_scenes,
        "min_images_per_scene": int(counts.min()),
        "max_images_per_scene": int(counts.max()),
        "bootstrap": {
            "resamples": args.resamples,
            "seed": args.seed,
            "interval": "2.5th and 97.5th percentiles of paired image-weighted mean differences",
            "unit": "NYU scenes sampled uniformly with replacement",
            "scope": "Sampling uncertainty over test scenes conditional on fixed trained checkpoints.",
        },
        "shared_input_audit_max_abs_diff": raw_cal_audit,
        "gpu_vs_cpu_base_mean_diff": base_diff,
        "primary_official_model": "four_13",
    }
    (args.output / "paired_protocol.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(f"Analyzed {len(all_methods)} methods across {len(ids)} images / {n_scenes} scenes.")


if __name__ == "__main__":
    main()
