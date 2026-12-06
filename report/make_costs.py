"""Generate the report efficiency table and its inline statistics."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent/"results"/"school_a6000"

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def main():
    timing = read(RESULTS/"efficiency"/"timing_summary.json")
    cpu = read(RESULTS/"stereo"/"timing.json")
    rows = [f"StereoSGBM (CPU) & {1000*cpu['mean_of_scene_medians_seconds']:.1f} & --- " + r"\\"]
    for method, label in [("raw","UniDepthV2"),("nosam_fm_13","Full without masks"),("fm_13","Full pipeline")]:
        result = timing[method]
        latency = result["metrics"]["total_s"]["median"] * 1000
        peak = result["metrics"]["peak_allocated_mib"]["max"]
        rows.append(f"{label} & {latency:.1f} & {peak:,.0f} " + r"\\")
    rows.append(r"\midrule")
    for method, label in [("dav2","DA V2 Small"), ("vda","VDA Small (offline)")]:
        result = read(RESULTS/"video"/"timing_repeat"/f"{method}_timing.json")
        latency = result["seconds_per_source_frame"] * 1000
        peak = result["peak_allocated_MB"] * 1e6 / 2**20
        rows.append(f"{label} & {latency:.1f} & {peak:,.0f} " + r"\\")
    table = HERE/"tables"
    (table/"costs.tex").write_text("\n".join(rows)+"\n",encoding="utf-8")
    full = timing["fm_13"]
    metrics = full["metrics"]
    shape_strings = {name: str(s[-2])+r"\times"+str(s[-1]) for name,s in
                     full["observed_encoder_input_bchw"].items()}
    stats = {
        "timedImages": str(len(full["ids"])),
        "warmImages": str(len(full["warmup_ids"])),
        "segmentMS": f"{1000*metrics['sam_slic_partition_s']['median']:.0f}",
        "fullPninety": f"{1000*metrics['total_s']['p90']:.0f}",
        "fullMedianMS": f"{1000*metrics['total_s']['median']:.0f}",
        "netInputs": "$"+shape_strings["unidepth_vit"]+"$",
        "samInputs": "$"+shape_strings["sam_vit"]+"$",
    }
    (table/"cost-numbers.tex").write_text("".join(
        "\\newcommand{\\"+key+"}{"+value+"}\n" for key,value in stats.items()),encoding="utf-8")

if __name__ == "__main__":
    main()
