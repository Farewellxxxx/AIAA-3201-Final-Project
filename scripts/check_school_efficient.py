"""Independently re-score saved float32 predictions from the efficient school-node run."""
import argparse
import csv
import json
from pathlib import Path
import sys

import cv2
import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "part3/boundary_transport"))
from depth_project.protocol import load_splits, nyu_metrics
from scoring import FrameMetrics


def verify(data, scores, predictions, methods, result):
    cv2.setNumThreads(1)
    _, test = load_splits(data / "splits.mat")
    ids = list(map(int, test))
    summary = json.loads((scores / "summary.json").read_text())
    if summary["count"] != len(ids) or not summary["complete_official_test"]:
        raise ValueError("Incomplete 654-image official test evaluation")
    course_metrics = ("absrel", "rmse", "delta1")
    boundary_metrics = ("canny_edge_f1", "hard_edge_f1", "boundary_absrel")
    metrics = course_metrics + boundary_metrics
    tables = {}
    difference = {}
    for method in methods:
        with (scores / f"{method}.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        if [int(row["id"]) for row in rows] != ids:
            raise ValueError(f"{method}: official test IDs or order differ")
        tables[method] = rows
        difference[method] = dict.fromkeys(metrics, 0.0)
        for field in metrics:
            actual = np.mean([float(r[field]) for r in rows])
            np.testing.assert_allclose(actual, summary["methods"][method][field], rtol=0, atol=1e-12)
    with h5py.File(data / "nyu_depth_v2_labeled.mat", "r") as source:
        for index, i in enumerate(ids):
            gt = source["depths"][i].T.copy()
            boundary_scorer = FrameMetrics(gt)
            for method in methods:
                path = predictions / method / f"{i:04d}.npy"
                depth = np.load(path)
                if depth.dtype != np.float32 or depth.shape != (480, 640) or not np.isfinite(depth).all() or depth.min() <= 0:
                    raise ValueError(f"Invalid metric depth: {path}")
                recomputed = nyu_metrics(depth, gt)
                boundary_scores = boundary_scorer.score(depth)
                recomputed.update((key, boundary_scores[key]) for key in boundary_metrics)
                for key, value in recomputed.items():
                    error = abs(value - float(tables[method][index][key]))
                    difference[method][key] = max(difference[method][key], error)
    maximum = max(v for row in difference.values() for v in row.values())
    if maximum > 1e-8:
        raise ValueError(f"Per-image score discrepancy: {maximum}")
    record = {
        "evaluation": "Independent rescore on school RTX A6000 float32 predictions and NYU ground truth",
        "official_test_images": len(ids),
        "methods": list(methods),
        "predictions_verified": len(ids) * len(methods),
        "per_image_values_checked": len(ids) * len(methods) * len(metrics),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "per_method_max_abs_difference": difference,
        "max_abs_difference": maximum,
        "rows_follow_official_split_order": True,
    }
    result.parent.mkdir(parents=True, exist_ok=True)
    result.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", default=["base", "four_13", "single_13"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify(args.data, args.scores, args.predictions, args.methods, args.output)
