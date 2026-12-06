"""Rescore the four archived A6000 predictions and trace the ID 0 Canny path."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import cv2
import h5py
import numpy as np
from scipy.ndimage import binary_erosion

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "part3" / "boundary_transport"))
from metrics import canny, f1, mask
from scoring import FrameMetrics

REFERENCE_FILES = {"raw": "transfer_base_raw.csv", "base": "test_base.csv",
                   "fm_13": "selected_fm_13.csv"}


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return {int(row["id"]): row for row in csv.DictReader(stream)}


def canny_input(depth, valid):
    low, high = np.percentile(depth[valid], [2, 98])
    quantized = (np.clip((depth - low) / max(high - low, 1e-8), 0, 1) * 255).astype(np.uint8)
    blurred = cv2.GaussianBlur(quantized, (5, 5), 1)
    return low, high, quantized, blurred


def stages(depth, valid):
    low, high, quantized, blurred = canny_input(depth, valid)
    edges = cv2.Canny(blurred, 40, 80, L2gradient=True) > 0
    scored = edges & binary_erosion(valid, iterations=4)
    if not np.array_equal(scored, canny(depth, valid)):
        raise AssertionError("Trace and production Canny implementation differ")
    arrays = {"depth_f32": depth, "quantized_u8": quantized, "blurred_u8": blurred,
              "edges": edges, "scored_edges": scored}
    return {"p02_m": float(low), "p98_m": float(high), "edges_before_mask": int(edges.sum()),
            "edges_after_mask": int(scored.sum()), "sha256": {k: digest(v) for k, v in arrays.items()}}


def threshold_probe(data, predictions, reference):
    probes = []
    for image_id, method in ((0, "base"), (944, "fm_13")):
        depth = np.load(predictions / method / f"{image_id:04d}.npy", allow_pickle=False)
        gt = data["depths"][image_id].T.copy()
        valid = mask(gt)
        gt_edges = canny(gt, valid)
        eroded = binary_erosion(valid, iterations=4)
        _, _, _, blurred = canny_input(depth, valid)
        measurements = {}
        for upper in (79, 80, 81):
            edges = (cv2.Canny(blurred, 40, upper, L2gradient=True) > 0) & eroded
            measurements[str(upper)] = {"edge_pixels": int(edges.sum()), "f1": f1(edges, gt_edges, 2)}
        school = FrameMetrics(gt).score(depth)
        if school["canny_edge_f1"] != measurements["80"]["f1"]:
            raise AssertionError("Official threshold probe disagrees with production scoring.")
        published = read_rows(reference / REFERENCE_FILES[method])[image_id]
        probes.append({"id": image_id, "method": method, "prediction_sha256": digest(depth),
                       "gt_edges": int(gt_edges.sum()), "by_upper_threshold": measurements,
                       "school_absrel": school["absrel"], "published_absrel": float(published["absrel"]),
                       "published_official_f1": float(published["canny_edge_f1"])})
    return {
        "method": "Keep the GT's official 40/80 edges, depth, normalization, blur, low threshold 40, eroded mask and 2 px F1 tolerance fixed. Vary only the predicted-map upper threshold.",
        "selection": "ID 0 frozen base was flagged by the pilot. ID 944 full FM was inspected after a large inter-device score difference was observed.",
        "scope": "Post hoc sensitivity demonstration; official scores always use 80. The earlier device did not release matching float depths and these perturbations do not identify the source of the cross-device difference.",
        "rows": probes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Directory containing the labeled NYU MAT")
    parser.add_argument("--archive", type=Path, required=True, help="Four-image A6000 CSV/predictions directory")
    parser.add_argument("--reference", type=Path, default=ROOT / "results/part3")
    parser.add_argument("--formal-predictions", type=Path, help="Compare same-ID formal A6000 arrays to the pilot")
    parser.add_argument("--threshold-output", type=Path,
                        help="Optional separate probe JSON; formal predictions must include ID 944")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    rows, trace = [], {}
    with h5py.File(args.data / "nyu_depth_v2_labeled.mat", "r") as data:
        gt0 = data["depths"][0].T.copy()
        valid0 = mask(gt0)
        trace["gt"] = stages(gt0, valid0)
        for method, reference_file in REFERENCE_FILES.items():
            school = read_rows(args.archive / f"{method}.csv")
            reference = read_rows(args.reference / reference_file)
            if set(school) != {0, 1, 8, 13}:
                raise ValueError(f"Unexpected pilot IDs for {method}")
            for i in sorted(school):
                path = args.archive / "predictions" / method / f"{i:04d}.npy"
                prediction = np.load(path, allow_pickle=False)
                if prediction.shape != (480, 640) or prediction.dtype != np.float32:
                    raise ValueError(f"Expected native float32 depth in {path}")
                gt = data["depths"][i].T.copy()
                actual = FrameMetrics(gt).score(prediction)
                rows.append({
                    "id": i, "method": method, "recalculated": actual,
                    "recalculated_minus_school": {key: value - float(school[i][key]) for key, value in actual.items()},
                    "school_minus_published": {key: float(school[i][key]) - float(reference[i][key]) for key in actual},
                })
                if args.formal_predictions:
                    formal = np.load(args.formal_predictions / method / path.name, allow_pickle=False)
                    rows[-1]["formal_vs_pilot"] = {"same_shape_dtype": formal.shape == prediction.shape and formal.dtype == prediction.dtype,
                                                   "same_depth_bytes": digest(formal) == digest(prediction),
                                                   "max_abs_diff_m": float(np.max(np.abs(formal - prediction)))}
                if i == 0:
                    trace[method] = stages(prediction, valid0)
                    trace[method]["matching_radius_f1"] = {
                        str(radius): f1(canny(prediction, valid0), canny(gt0, valid0), radius)
                        for radius in (1, 2, 3)
                    }
        if args.threshold_output:
            if not args.formal_predictions:
                parser.error("--threshold-output requires --formal-predictions")
            probe = threshold_probe(data, args.formal_predictions, args.reference)
            args.threshold_output.parent.mkdir(parents=True, exist_ok=True)
            args.threshold_output.write_text(json.dumps(probe, indent=2) + "\n", encoding="utf-8")
    record = {
        "ids_zero_based": [0, 1, 8, 13], "scoring_numpy": np.__version__, "scoring_opencv": cv2.__version__,
        "reference_files": REFERENCE_FILES, "rows": rows, "id0_trace": trace,
        "mask": {"crop_yx": [45, 471, 41, 601], "strict_gt_metres": [0.001, 10],
                 "valid_pixels_id0": int(valid0.sum()), "canny_erosion_iterations": 4},
        "canny": "Per-map p02/p98 on valid pixels, linear clip to [0,1], multiply 255 and truncate to uint8, Gaussian 5x5 sigma=1, OpenCV L2 Canny 40/80, mask, disk-tolerant F1 radius=2 px.",
        "reference_scope": "Original RTX 5060 Ti files provide per-image scores only. Its float depth / intermediate masks are unavailable for a cross-device pixel or stage comparison. F1 at other radii describes score sensitivity only.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(max(abs(v) for row in rows for v in row["recalculated_minus_school"].values()))


if __name__ == "__main__":
    main()
