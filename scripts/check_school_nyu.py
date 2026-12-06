"""Re-score saved float predictions against the original Part 2 course metrics."""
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
from school_nyu import MODELS
from scoring import FrameMetrics


def verify(data, scores, predictions, result):
    cv2.setNumThreads(1)
    _, test = load_splits(data / "splits.mat")
    ids = list(map(int, test))
    summary = json.loads((scores / "summary.json").read_text())
    if set(summary["methods"]) != set(MODELS) or summary["count"] != len(ids) or not summary["complete_official_test"]:
        raise ValueError("Incomplete seven-method evaluation")
    tables = {}
    difference = {}
    shard_for_id = {}
    for manifest in sorted((predictions / "shards").glob("*/ids.json")):
        for image_id in json.loads(manifest.read_text()):
            if image_id in shard_for_id:
                raise ValueError(f"Duplicated ID across shards: {image_id}")
            shard_for_id[image_id] = manifest.parent / "predictions"
    if shard_for_id and set(shard_for_id) != set(ids):
        raise ValueError("Shards do not cover the official split")
    course_metrics = ("absrel", "rmse", "delta1")
    boundary_metrics = ("canny_edge_f1", "hard_edge_f1", "boundary_absrel")
    metrics = course_metrics + boundary_metrics
    for method in MODELS:
        with (scores / (method + ".csv")).open(newline="") as stream:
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
            for method in MODELS:
                path = shard_for_id.get(i, predictions) / method / f"{i:04d}.npy"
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
        raise ValueError(f"Per-image score discrepancy: {maximum}. Use the school NumPy/OpenCV versions for quantized boundary scoring.")
    record = {"evaluation": "Independent local pass on school float32 depths and NYU ground truth, using original Part 2 metrics and the released boundary scorer",
              "official_test_images": len(ids), "methods": list(MODELS),
              "predictions_verified": len(ids) * len(MODELS),
              "per_image_values_checked": len(ids) * len(MODELS) * len(metrics),
              "numpy": np.__version__, "opencv": cv2.__version__,
              "per_method_max_abs_difference": difference,
              "max_abs_difference": maximum, "rows_follow_official_split_order": True}
    result.parent.mkdir(parents=True, exist_ok=True)
    result.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--scores", type=Path, default=ROOT / "results/school_a6000/nyu")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "results/school_a6000/nyu/verification.json")
    args = parser.parse_args()
    verify(args.data, args.scores, args.predictions, args.output)
