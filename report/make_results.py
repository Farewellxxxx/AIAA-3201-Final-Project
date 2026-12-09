"""Build the NYU ablation table, numeric macros, and paired plot from unified school A6000 results."""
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
NYU_EFF = SCHOOL / "nyu_efficient"
NYU_LEG = SCHOOL / "nyu"
ANALYSIS = SCHOOL / "analysis_efficient"
BENCH = SCHOOL / "efficiency_efficient" / "benchmark.json"

# (key, source_dir, csv_stem, display_label, params_m_str, bold_row, midrule_before)
TABLE_ROWS = [
    ("raw", NYU_EFF, "raw", "Pretrained UniDepthV2 ViT-S", "34.18", False, False),
    ("calibrated", NYU_EFF, "calibrated", "+ Global scale ($s=0.938853$)", "34.18", False, False),
    ("base", NYU_EFF, "base", "+ Frozen 4-step base", "34.57", False, False),
    ("four_13", NYU_EFF, "four_13", "+ Distilled student + GPU warp (official)", "34.81", True, False),
    ("fm_13", NYU_LEG, "fm_13", "Online SAM + CPU geom. (quality ref.)", "128.43", False, True),
    ("nosam_fm_13", NYU_LEG, "nosam_fm_13", "Base + FM without masks", "34.69", False, False),
    ("four_13_unadapted", NYU_EFF, "four_13_unadapted", "Distilled student + unadapted head", "34.81", False, False),
    ("four_13_cpu", NYU_EFF, "four_13_cpu", "Distilled student + CPU geometry", "34.81", False, False),
    ("single_13", NYU_EFF, "single_13", "1-step base + distilled GPU warp", "34.81", False, False),
]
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
    raw, base, full = (data[m] for m in ("raw", "base", "four_13"))
    fig, axes = plt.subplots(1, 2, figsize=(7.65, 2.35), layout="constrained")
    plt.rcParams["pdf.fonttype"] = 42
    ax, bx = axes
    ax.scatter(raw["absrel"], full["absrel"], s=9, color="#237a76", alpha=.45,
               linewidths=0, rasterized=True)
    hi = np.ceil(max(raw["absrel"].max(), full["absrel"].max()) * 10) / 10
    ax.plot([0, hi], [0, hi], ls="--", color="#565b62", lw=.9)
    ax.set(xlim=(0, hi), ylim=(0, hi), xlabel="Pretrained AbsRel", ylabel="Final AbsRel",
           title="Metric error per image")
    ax.set_aspect("equal", adjustable="box")
    delta = full["canny_edge_f1"] - base["canny_edge_f1"]
    limit, step = .06, .006
    bins = np.linspace(-limit - step, limit + step, 23)
    plotted = np.clip(delta, -limit - step / 2, limit + step / 2)
    _, _, bars = bx.hist(plotted, bins=bins, color="#237a76", edgecolor="white", linewidth=.5)
    for bar in bars:
        if bar.get_x() + bar.get_width() / 2 < 0:
            bar.set_facecolor("#a35d43")
    bx.axvline(0, color="#333333", ls="--", lw=.8)
    bx.set_xticks([-.063, -.03, 0, .03, .063],
                  labels=["<−.06", "−.03", "0", ".03", ">.06"])
    bx.set(xlabel="Final minus frozen base, Canny F1", ylabel="Test images",
           title="Boundary response to the warp")
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.title.set_fontsize(11)
        axis.tick_params(labelsize=8)
    fig.savefig(HERE / "figures" / "paired.pdf", dpi=220)
    plt.close(fig)


def intervals():
    with (ANALYSIS / "paired.csv").open(encoding="utf-8-sig", newline="") as stream:
        pairs = {(r["method"], r["control"], r["metric"]): r for r in csv.DictReader(stream)}
    rows = []
    controls = [
        ("base", "Frozen 4-step base"),
        ("nosam_fm_13", "Without masks"),
        ("four_13_unadapted", "Unadapted head"),
        ("four_13_cpu", "CPU geometry"),
        ("single_13", "1-step base + distilled"),
        ("fm_13", "Online SAM teacher"),
    ]
    for control, name in controls:
        r = pairs["four_13", control, "canny_edge_f1"]
        est = [f"{float(r[key]):+.5f}" for key in ("mean_delta", "ci95_lo", "ci95_hi")]
        rows.append(f"{name} & {est[0]} & [{est[1]}, {est[2]}] " + r"\\")
    (HERE / "tables" / "intervals.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")

    info = json.loads((ANALYSIS / "paired_protocol.json").read_text())
    seeds = json.loads((ANALYSIS / "seed_summary.json").read_text())
    with (ANALYSIS / "means.csv").open(encoding="utf-8-sig", newline="") as stream:
        means = {r["method"]: r for r in csv.DictReader(stream)}
    full = means["four_13"]
    s_four = seeds["seed_summary"]["four"]
    s_sam = seeds["seed_summary"]["online_sam"]
    s_single = seeds["seed_summary"]["single"]
    c_four_sam = seeds["seed_averaged_contrasts"]["four_3seed vs online_sam_3seed"]["canny_edge_f1"]
    c_single_four = seeds["seed_averaged_contrasts"]["single_3seed vs four_3seed"]["canny_edge_f1"]

    return {
        "scenesCount": str(info["scene_count"]),
        "nResamples": f'{info["bootstrap"]["resamples"]:,}',
        "protectedPct": f'{100 * float(full["protected_fraction"]):.1f}',
        "activeMove": f'{float(full["mean_displacement_px"]):.2f}',
        "localizationDelta": f'{float(pairs["four_13", "base", "edge_accuracy_px"]["mean_delta"]):+.3f}',
        "completenessDelta": f'{float(pairs["four_13", "base", "edge_completeness_px"]["mean_delta"]):+.3f}',
        "samDelta": f'{float(pairs["four_13", "fm_13", "canny_edge_f1"]["mean_delta"]):+.5f}',
        "samJumpDelta": f'{float(pairs["four_13", "fm_13", "hard_edge_f1"]["mean_delta"]):+.5f}',
        "nosamDelta": f'{float(pairs["four_13", "nosam_fm_13", "canny_edge_f1"]["mean_delta"]):+.5f}',
        "unadaptedDelta": f'{float(pairs["four_13", "four_13_unadapted", "canny_edge_f1"]["mean_delta"]):+.5f}',
        "singleDelta": f'{float(pairs["four_13", "single_13", "canny_edge_f1"]["mean_delta"]):+.5f}',
        "regDelta": f'{float(pairs["fm_13", "continued_13", "canny_edge_f1"]["mean_delta"]):+.5f}',
        "fourThreeSeedF": f'{s_four["canny_edge_f1"]["mean"]:.5f}',
        "samThreeSeedF": f'{s_sam["canny_edge_f1"]["mean"]:.5f}',
        "singleThreeSeedF": f'{s_single["canny_edge_f1"]["mean"]:.5f}',
        "threeSeedGap": f'{c_four_sam["mean_delta"]:+.5f}',
        "threeSeedLo": f'{c_four_sam["ci95_lo"]:+.5f}',
        "threeSeedHi": f'{c_four_sam["ci95_hi"]:+.5f}',
        "singleGapThree": f'{c_single_four["mean_delta"]:+.5f}',
    }


def main():
    ids = sorted(json.loads((ROOT / "part3" / "assets" / "split.json").read_text())["test_ids"])
    assert len(ids) == len(set(ids)) == 654
    data, rows = {}, []
    for key, src_dir, stem, label, params_m, is_bold, add_rule in TABLE_ROWS:
        metrics = data[key] = get_metrics(src_dir / f"{stem}.csv", ids)
        values = [metrics[m].mean() for m in METRICS]
        shown = [
            params_m,
            f"{values[0]:.6f}",
            f"{values[1]:.5f}",
            f"{100 * values[2]:.3f}",
            f"{values[3]:.5f}",
            f"{values[4]:.5f}",
            f"{values[5]:.5f}",
        ]
        if is_bold:
            label = r"\textbf{" + label + "}"
        if add_rule:
            rows.append(r"\midrule")
        rows.append(" & ".join([label, *shown]) + r" \\")
    tables = HERE / "tables"
    (tables / "nyu.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")

    raw, cal, base, full, sam = (data[k] for k in ("raw", "calibrated", "base", "four_13", "fm_13"))
    avg = lambda d, m: float(d[m].mean())
    change = lambda a, b, m: avg(a, m) - avg(b, m)
    macros = {
        "runDevice": "school RTX A6000",
        "rawAR": f"{avg(raw, 'absrel'):.5f}",
        "fullAR": f"{avg(full, 'absrel'):.5f}",
        "baseAR": f"{avg(base, 'absrel'):.5f}",
        "calAR": f"{avg(cal, 'absrel'):.5f}",
        "samAR": f"{avg(sam, 'absrel'):.5f}",
        "rawFullGain": f"{100 * (1 - avg(full, 'absrel') / avg(raw, 'absrel')):.1f}",
        "scaleShare": f"{100 * (change(raw, cal, 'absrel') / change(raw, full, 'absrel')):.1f}",
        "baseF": f"{avg(base, 'canny_edge_f1'):.5f}",
        "fullF": f"{avg(full, 'canny_edge_f1'):.5f}",
        "samF": f"{avg(sam, 'canny_edge_f1'):.5f}",
        "fullJ": f"{avg(full, 'hard_edge_f1'):.5f}",
        "warpDelta": f"{change(full, base, 'canny_edge_f1'):+.5f}",
        "rawBetter": str(np.count_nonzero(full["absrel"] < raw["absrel"])),
        "rawWorse": str(np.count_nonzero(full["absrel"] > raw["absrel"])),
        "warpBetter": str(np.count_nonzero(full["canny_edge_f1"] > base["canny_edge_f1"])),
        "warpWorse": str(np.count_nonzero(full["canny_edge_f1"] < base["canny_edge_f1"])),
    }
    for i, label in [(468, "Study"), (516, "Bedroom"), (87, "Books")]:
        for method, label2 in [("raw", "Raw"), ("base", "Base"), ("four_13", "Final")]:
            macros[label + label2] = f"{data[method]['absrel'][ids.index(i)]:.4f}"
    macros.update(intervals())
    (tables / "numbers.tex").write_text(
        "".join("\\newcommand{\\" + name + "}{" + value + "}\n" for name, value in macros.items()),
        encoding="utf-8",
    )
    paired_plot(data)
    print("Generated nyu.tex, intervals.tex, numbers.tex, and paired.pdf")


if __name__ == "__main__":
    main()
