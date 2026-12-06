"""Build the NYU table, numeric text and paired plot from per-image measurements."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SCHOOL = ROOT / "results" / "school_a6000"
ARCHIVE = ROOT / "results" / "part3"
METHODS = {
    "raw": ("Pretrained UniDepthV2", "transfer_base_raw.csv"),
    "calibrated": ("+ global scale", "transfer_base_calibrated.csv"),
    "base": ("+ recurrent correction (base)", "test_base.csv"),
    "continued_13": ("Base + displacement regression", "selected_continued_13.csv"),
    "rollout_13": ("Base + unrolled loss only", "selected_rollout_13.csv"),
    "nosam_fm_13": ("Base + FM without masks", "selected_nosam_fm_13.csv"),
    "fm_13": ("Base + mask-guided FM", "selected_fm_13.csv"),
}
METRICS = ["absrel", "rmse", "delta1", "boundary_absrel", "canny_edge_f1", "hard_edge_f1"]

def get_metrics(file, ids):
    with file.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    by_id = {int(row["id"]): row for row in rows}
    if len(rows) != len(ids) or set(by_id) != set(ids):
        raise ValueError(f"{file} must contain one record per official test image")
    metrics = {m: np.array([float(by_id[i][m]) for i in ids]) for m in METRICS}
    if not all(np.isfinite(metric).all() for metric in metrics.values()):
        raise ValueError(f"Nonfinite measurements in {file}")
    return metrics

def paired_plot(data):
    raw, base, full = (data[m] for m in ("raw", "base", "fm_13"))
    fig, axes = plt.subplots(1, 2, figsize=(7.65, 2.35), layout="constrained")
    plt.rcParams["pdf.fonttype"] = 42
    ax, bx = axes
    ax.scatter(raw["absrel"], full["absrel"], s=9, color="#237a76", alpha=.45,
               linewidths=0, rasterized=True)
    hi = np.ceil(max(raw["absrel"].max(), full["absrel"].max()) * 10) / 10
    ax.plot([0, hi], [0, hi], ls="--", color="#565b62", lw=.9)
    ax.set(xlim=(0,hi), ylim=(0,hi), xlabel="Pretrained AbsRel", ylabel="Final AbsRel",
           title="Metric error per image")
    ax.set_aspect("equal", adjustable="box")
    delta = full["canny_edge_f1"] - base["canny_edge_f1"]
    limit, step = .06, .006
    bins = np.linspace(-limit-step, limit+step, 23)
    plotted = np.clip(delta, -limit-step/2, limit+step/2)
    _, _, bars = bx.hist(plotted, bins=bins, color="#237a76", edgecolor="white", linewidth=.5)
    for bar in bars:
        if bar.get_x() + bar.get_width()/2 < 0:
            bar.set_facecolor("#a35d43")
    bx.axvline(0, color="#333333", ls="--", lw=.8)
    bx.set_xticks([-.063,-.03,0,.03,.063],
                  labels=["<−.06","−.03","0",".03",">.06"])
    bx.set(xlabel="Final minus frozen base, Canny F1", ylabel="Test images",
           title="Boundary response to the warp")
    for axis in axes:
        axis.spines[["top","right"]].set_visible(False)
        axis.title.set_fontsize(11)
        axis.tick_params(labelsize=8)
    fig.savefig(HERE/"figures"/"paired.pdf", dpi=220)
    plt.close(fig)

def intervals():
    with (SCHOOL/"analysis"/"paired.csv").open(encoding="utf-8-sig", newline="") as stream:
        pairs = {(r["control"],r["metric"]): r for r in csv.DictReader(stream)}
    rows = []
    for control, name in [("base","Frozen base"), ("continued_13","Continued regression"),
                          ("rollout_13","Unrolled loss only"), ("nosam_fm_13","Without masks")]:
        r = pairs[control,"canny_edge_f1"]
        estimates = [f"{float(r[key]):+.5f}" for key in ("mean_delta","ci95_lo","ci95_hi")]
        rows.append(f"{name} & {estimates[0]} & [{estimates[1]}, {estimates[2]}] " + r"\\")
    (HERE/"tables"/"intervals.tex").write_text("\n".join(rows)+"\n",encoding="utf-8")
    info = json.loads((SCHOOL/"analysis"/"paired_protocol.json").read_text())
    with (SCHOOL/"analysis"/"means.csv").open(encoding="utf-8-sig", newline="") as stream:
        full = next(r for r in csv.DictReader(stream) if r["method"]=="fm_13")
    return {"scenesCount": str(info["scene_count"]),
            "nResamples": f'{info["bootstrap"]["resamples"]:,}',
            "protectedPct": f'{100*float(full["protected_fraction"]):.1f}',
            "activeMove": f'{float(full["mean_displacement_px"]):.2f}',
            "localizationDelta": f'{float(pairs["base","edge_accuracy_px"]["mean_delta"]):+.3f}',
            "completenessDelta": f'{float(pairs["base","edge_completeness_px"]["mean_delta"]):+.3f}'}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archived-draft", action="store_true",
                        help="Use previously published 5060 Ti records for a labeled working draft.")
    args = parser.parse_args()
    ids = sorted(json.loads((ROOT/"part3"/"assets"/"split.json").read_text())["test_ids"])
    assert len(ids) == len(set(ids)) == 654
    data, rows = {}, []
    for method, (label, archived_file) in METHODS.items():
        path = ARCHIVE/archived_file if args.archived_draft else SCHOOL/"nyu"/f"{method}.csv"
        metrics = data[method] = get_metrics(path, ids)
        values = [metrics[m].mean() for m in METRICS]
        shown = [f"{values[0]:.6f}", f"{values[1]:.5f}", f"{100*values[2]:.3f}"] + [
            f"{v:.5f}" for v in values[3:]]
        if method == "fm_13":
            label = r"\textbf{" + label + "}"
        if method == "continued_13":
            rows.append(r"\midrule")
        rows.append(" & ".join([label, *shown]) + r" \\")
    tables = HERE/"tables"
    (tables/"nyu.tex").write_text("\n".join(rows)+"\n", encoding="utf-8")
    raw, cal, base, reg, full = (data[k] for k in ("raw","calibrated","base","continued_13","fm_13"))
    avg = lambda d, m: float(d[m].mean())
    change = lambda a, b, m: avg(a,m) - avg(b,m)
    macros = {
        "runDevice": "previously published RTX 5060 Ti" if args.archived_draft else "school RTX A6000",
        "rawAR": f"{avg(raw,'absrel'):.5f}", "fullAR": f"{avg(full,'absrel'):.5f}",
        "baseAR": f"{avg(base,'absrel'):.5f}", "calAR": f"{avg(cal,'absrel'):.5f}",
        "rawFullGain": f"{100*(1-avg(full,'absrel')/avg(raw,'absrel')):.1f}",
        "scaleShare": f"{100*(change(raw,cal,'absrel')/change(raw,full,'absrel')):.1f}",
        "baseF": f"{avg(base,'canny_edge_f1'):.5f}", "fullF": f"{avg(full,'canny_edge_f1'):.5f}",
        "warpDelta": f"{change(full,base,'canny_edge_f1'):+.5f}",
        "regDelta": f"{change(full,reg,'canny_edge_f1'):+.5f}",
        "rawBetter": str(np.count_nonzero(full['absrel'] < raw['absrel'])),
        "rawWorse": str(np.count_nonzero(full['absrel'] > raw['absrel'])),
        "warpBetter": str(np.count_nonzero(full['canny_edge_f1'] > base['canny_edge_f1'])),
        "warpWorse": str(np.count_nonzero(full['canny_edge_f1'] < base['canny_edge_f1'])),
    }
    for i, label in [(468,"Study"),(516,"Bedroom"),(87,"Books")]:
        for method, label2 in [("raw","Raw"),("base","Base"),("fm_13","Final")]:
            macros[label+label2] = f"{data[method]['absrel'][ids.index(i)]:.4f}"
    if not args.archived_draft:
        macros.update(intervals())
    (tables/"numbers.tex").write_text("".join(
        "\\newcommand{\\"+name+"}{"+value+"}\n" for name,value in macros.items()), encoding="utf-8")
    paired_plot(data)

if __name__ == "__main__":
    main()
