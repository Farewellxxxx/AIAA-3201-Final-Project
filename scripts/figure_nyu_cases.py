"""Render the fixed NYU difficult cases and a controlled RGB background-blur application."""
import argparse
import csv
import json
from pathlib import Path
import sys

import cv2
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "part3" / "boundary_transport"))
from metrics import canny, mask

# Coordinate rectangles are (x, y, width, height). These cases were selected
# for the earlier raw-baseline analysis. Crops follow identifiable RGB structures.
CASES = {468: (207, 126, 144, 108), 516: (294, 138, 144, 108), 87: (330, 159, 144, 108)}
APPLICATION_ID = 87
APPLICATION_CROP = (120, 207, 232, 174)
GT_COLOR = "#41c7f1"
PRED_COLOR = "#ffae3b"
MATCH_COLOR = "#fcfcfc"
BOX_COLOR = "#ffcc4d"


def pixels(hex_color):
    return np.array(matplotlib.colors.to_rgb(hex_color)) * 255


def crop(array, box):
    x, y, w, h = box
    return array[y:y + h, x:x + w]


def mark_crop(ax, box):
    x, y, w, h = box
    ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor="black", lw=1.7))
    ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=BOX_COLOR, lw=.85))


def overlay(rgb, gt_edges, pred_edges):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    base = np.repeat((gray * .44 + 14)[:, :, None], 3, axis=2).astype(np.uint8)
    base[gt_edges] = pixels(GT_COLOR)
    base[pred_edges] = pixels(PRED_COLOR)
    base[gt_edges & pred_edges] = pixels(MATCH_COLOR)
    return base


def load_depth(directory, method, image_id):
    depth = np.load(directory / method / f"{image_id:04d}.npy", allow_pickle=False)
    if depth.dtype != np.float32 or depth.shape != (480, 640) or not np.isfinite(depth).all():
        raise ValueError(f"Invalid depth: {method} {image_id}")
    return depth


def case_figure(data, predictions, scores, output, base_method="base", final_method="four_13"):
    fig = plt.figure(figsize=(14.4, 4.55))
    grid = fig.add_gridspec(3, 8, left=.026, right=.998, top=.930, bottom=.105,
                            hspace=.028, wspace=.024)
    headers = ["RGB", "Filled GT", "UniDepthV2", "Frozen base", "Final",
               "Raw edges", "Base edges", "Final edges"]
    rows = []
    depth_cols = (1, 2, 3, 4)
    for row, (i, box) in enumerate(CASES.items()):
        rgb = data["images"][i].transpose(2, 1, 0).copy()
        gt = data["depths"][i].T.copy()
        valid = mask(gt)
        maps = {
            "raw": load_depth(predictions, "raw", i),
            "base": load_depth(predictions, base_method, i),
            "final": load_depth(predictions, final_method, i),
        }
        gt_edges = canny(gt, valid)
        panels = [rgb, gt, maps["raw"], maps["base"], maps["final"]]
        for key in ("raw", "base", "final"):
            pred_edges = canny(maps[key], valid)
            panels.append(crop(overlay(rgb, gt_edges, pred_edges), box))
        for col, array in enumerate(panels):
            ax = fig.add_subplot(grid[row, col])
            if col in depth_cols:
                im = ax.imshow(array, cmap="viridis", vmin=0, vmax=10, interpolation="nearest")
            else:
                ax.imshow(array, interpolation="nearest" if col >= 5 else "antialiased")
            if col == 0:
                mark_crop(ax, box)
                ax.text(-.055, .5, f"ID {i}", rotation=90, va="center", ha="right",
                        transform=ax.transAxes, fontsize=10.5, fontweight="medium")
            if row == 0:
                ax.set_title(headers[col], fontsize=11.5, pad=4)
            ax.axis("off")
        scene = "".join(chr(int(c)) for c in data[data["scenes"][0, i]][:].ravel())
        rows.append({"id": i, "scene": scene, "crop_xywh": list(box),
                     "metrics": {m: {k: float(scores[m][i][k]) for k in
                                     ("absrel", "rmse", "canny_edge_f1", "hard_edge_f1")} for m in scores}})
    # Center colorbar under the four depth columns (cols 1..4) and legend under the three edge columns (cols 5..7).
    cb_ax = fig.add_axes([.210, .068, .355, .017])
    cb = fig.colorbar(im, cax=cb_ax, orientation="horizontal", ticks=[0, 2, 4, 6, 8, 10])
    cb.ax.tick_params(labelsize=8.5, length=2, pad=1)
    cb.outline.set_visible(False)
    cb.ax.set_xlabel("Metric depth (m)", fontsize=9.5, labelpad=1)
    handles = [Line2D([0], [0], color=c, lw=3, label=label)
               for label, c in [("GT", GT_COLOR), ("Prediction", PRED_COLOR), ("Overlap", "#888888")]]
    # Both maps occupying the exact same pixel are white on the dark zoom panels.
    handles[-1] = Line2D([0], [0], lw=0, marker="s", markersize=6,
                         markerfacecolor=MATCH_COLOR, markeredgecolor="#888888", label="Both")
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(.816, .056), frameon=False,
               ncol=3, handlelength=1.05, columnspacing=.95, handletextpad=.38, fontsize=9.5)
    fig.savefig(output / "nyu_cases.png", dpi=240, facecolor="white")
    plt.close(fig)
    return rows


def application_figure(data, predictions, output, final_method="four_13"):
    frame = data["images"][APPLICATION_ID].transpose(2, 1, 0).copy()
    focus_m, ramp_m, sigma_px = 1.5, 1.5, 6.
    soft = cv2.GaussianBlur(frame, (0, 0), sigma_px).astype(np.float32)
    rendered, mix = {}, {}
    for key, method in (("raw", "raw"), ("final", final_method)):
        depth = load_depth(predictions, method, APPLICATION_ID)
        mix[key] = np.clip((depth - focus_m) / ramp_m, 0, 1)
        alpha = mix[key][:, :, None]
        rendered[key] = np.rint((1 - alpha) * frame + alpha * soft).astype(np.uint8)
    fig, axes = plt.subplots(2, 3, figsize=(7.5, 3.85))
    fig.subplots_adjust(left=.003, right=.997, top=.914, bottom=.005, hspace=.027, wspace=.018)
    for col, (panel, name) in enumerate(zip((frame, rendered["raw"], rendered["final"]),
                                             ("Input RGB", "Raw-depth blur", "Final-depth blur"))):
        axes[0, col].imshow(panel)
        axes[0, col].set_title(name, fontsize=12, pad=3)
        if col == 0:
            mark_crop(axes[0, col], APPLICATION_CROP)
        axes[1, col].imshow(crop(panel, APPLICATION_CROP), interpolation="nearest")
        for ax in axes[:, col]:
            ax.axis("off")
    fig.savefig(output / "nyu_application.png", dpi=220, facecolor="white")
    plt.close(fig)
    difference = np.abs(mix["final"] - mix["raw"])
    return {"id": APPLICATION_ID, "crop_xywh": list(APPLICATION_CROP), "focus_m": focus_m,
            "ramp_m": ramp_m, "gaussian_sigma_px": sigma_px, "final_method": final_method,
            "formula": "alpha = clip((depth_m - focus_m) / ramp_m, 0, 1); output = (1-alpha)*RGB + alpha*Gaussian(RGB).",
            "comparison": "Raw backbone vs complete supervised pipeline on the same RGB. Fixed absolute distances; no normalization or GT.",
            "full_frame_mean_abs_alpha_difference": float(difference.mean()),
            "crop_mean_abs_alpha_difference": float(crop(difference, APPLICATION_CROP).mean()),
            "crop_mean_alpha": {"raw": float(crop(mix["raw"], APPLICATION_CROP).mean()),
                                final_method: float(crop(mix["final"], APPLICATION_CROP).mean())}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--scores", type=Path, default=ROOT / "results/school_a6000/nyu_efficient")
    parser.add_argument("--output", type=Path, default=ROOT / "results/school_a6000/figures")
    parser.add_argument("--base-method", default="base")
    parser.add_argument("--final-method", default="four_13")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    scores = {}
    for method in ("raw", args.base_method, args.final_method):
        with (args.scores / f"{method}.csv").open(encoding="utf-8", newline="") as stream:
            scores[method] = {int(r["id"]): r for r in csv.DictReader(stream)}
    with h5py.File(args.data / "nyu_depth_v2_labeled.mat", "r") as data:
        cases = case_figure(data, args.predictions, scores, args.output, args.base_method, args.final_method)
        application = application_figure(data, args.predictions, args.output, args.final_method)
    record = {"cases": cases, "application": application,
              "base_method": args.base_method, "final_method": args.final_method,
              "selection": "Three cases retained from the original Part 2 raw-baseline difficult-case analysis (three highest AbsRel from distinct scenes in that earlier run).",
              "edge_overlay": "Canny per production scoring, GT cyan, predicted amber, exact pixel overlap white. Zooms show undilated contours; formal F1 has a 2 px tolerance.",
              "depth_display_limits_m": [0, 10]}
    (args.output / "nyu_figures.json").write_text(json.dumps(record, indent=2) + "\n")
    print("Rendered", ", ".join(str(i) for i in CASES))


if __name__ == "__main__":
    main()
