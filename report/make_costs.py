"""Generate the unified school RTX A6000 efficiency table and inline cost macros."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results" / "school_a6000"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    eff = read(RESULTS / "efficiency_efficient" / "benchmark.json")
    legacy_timing = read(RESULTS / "efficiency" / "timing_summary.json")
    cpu = read(RESULTS / "stereo" / "timing.json")

    rows = [
        f"StereoSGBM (CPU) & --- & {1000 * cpu['mean_of_scene_medians_seconds']:.1f} & --- " + r"\\"
    ]
    nyu_specs = [
        ("raw", "UniDepthV2 ViT-S (raw)", False),
        ("single_gpu", "Distilled 1-step + GPU", False),
        ("four_gpu", "Distilled 4-step + GPU (Ours)", True),
        ("four_cpu", "Distilled 4-step + CPU", False),
        ("nosam_original", "No-SAM + 4-step + CPU", False),
        ("original", "Online-SAM reference (CPU)", False),
    ]
    for key, label, bold in nyu_specs:
        item = eff[key]
        params_m = item["total_parameters"] / 1e6
        latency = item["median"]["total_seconds"] * 1000
        peak = item["median"]["peak_allocated_MiB"]
        if bold:
            label = r"\textbf{" + label + "}"
        rows.append(f"{label} & {params_m:.2f} & {latency:.1f} & {peak:,.0f} " + r"\\")

    rows.append(r"\midrule")
    for method, label in [("dav2", "DA V2 Small (video)"), ("vda", "VDA Small (offline)")]:
        result = read(RESULTS / "video" / "timing_repeat" / f"{method}_timing.json")
        latency = result["seconds_per_source_frame"] * 1000
        peak = result["peak_allocated_MB"] * 1e6 / 2**20
        rows.append(f"{label} & --- & {latency:.1f} & {peak:,.0f} " + r"\\")

    table = HERE / "tables"
    (table / "costs.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")

    four = eff["four_gpu"]
    four_cpu = eff["four_cpu"]
    orig = eff["original"]
    single = eff["single_gpu"]
    shape_strings = {
        name: str(s[-2]) + r"\times" + str(s[-1])
        for name, s in legacy_timing["fm_13"]["observed_encoder_input_bchw"].items()
    }
    speedup = orig["median"]["total_seconds"] / four["median"]["total_seconds"]
    post_speedup = orig["median"]["post_seconds"] / four["median"]["post_seconds"]
    gpu_geom_speedup = four_cpu["median"]["post_seconds"] / four["median"]["post_seconds"]
    mem_drop = 100.0 * (1.0 - four["median"]["peak_allocated_MiB"] / orig["median"]["peak_allocated_MiB"])
    param_drop = 100.0 * (1.0 - four["total_parameters"] / orig["total_parameters"])

    stats = {
        "timedImages": str(len(four["rows"])),
        "warmImages": "2",
        "fullMedianMS": f"{1000 * four['median']['total_seconds']:.1f}",
        "fullPostMS": f"{1000 * four['median']['post_seconds']:.1f}",
        "fullPninety": f"{1000 * four['p90_total_seconds']:.1f}",
        "fourCpuMS": f"{1000 * four_cpu['median']['total_seconds']:.1f}",
        "fourCpuPostMS": f"{1000 * four_cpu['median']['post_seconds']:.1f}",
        "singleMedianMS": f"{1000 * single['median']['total_seconds']:.1f}",
        "origMedianMS": f"{1000 * orig['median']['total_seconds']:.1f}",
        "segmentMS": f"{1000 * orig['median']['SAM_SLIC_seconds']:.0f}",
        "speedupFactor": f"{speedup:.1f}",
        "postSpeedup": f"{post_speedup:.0f}",
        "gpuGeomSpeedup": f"{gpu_geom_speedup:.1f}",
        "memDropPct": f"{mem_drop:.0f}",
        "paramDropPct": f"{param_drop:.0f}",
        "netInputs": "$" + shape_strings["unidepth_vit"] + "$",
        "samInputs": "$" + shape_strings["sam_vit"] + "$",
    }
    (table / "cost-numbers.tex").write_text(
        "".join("\\newcommand{\\" + key + "}{" + value + "}\n" for key, value in stats.items()),
        encoding="utf-8",
    )
    print("Generated costs.tex and cost-numbers.tex")


if __name__ == "__main__":
    main()
