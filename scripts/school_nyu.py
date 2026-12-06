"""Run fixed-weight NYU evaluation in restartable shards and join by official image ID."""
import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("raw", "calibrated", "base", "fm_13", "continued_13", "rollout_13", "nosam_fm_13")
CASES = (0, 1, 8, 13, 87, 468, 516)


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def evaluate(output, shard_size):
    work = Path(os.environ.get("PART3_WORK_DIR", ROOT / "outputs/part3"))
    ids = json.loads((work / "split.json").read_text())["test_ids"]
    if len(ids) != 654 or len(set(ids)) != 654 or not set(CASES).issubset(ids):
        raise ValueError("Unexpected NYU test split")
    selection = hashlib.sha256((work / "evaluation/selection_frozen.json").read_bytes()).hexdigest()
    # Early case backups use the same frozen model. Final CSVs follow official split order.
    ordered = list(CASES) + [i for i in ids if i not in CASES]
    output.mkdir(parents=True, exist_ok=True)
    collected = {name: {} for name in MODELS}
    max_difference = 0.0
    for offset in range(0, len(ids), shard_size):
        chunk = ordered[offset:offset + shard_size]
        dest = output / "shards" / f"{offset:04d}"
        dest.mkdir(parents=True, exist_ok=True)
        id_file = dest / "ids.json"
        if id_file.exists() and json.loads(id_file.read_text()) != chunk:
            raise ValueError(f"Existing shard uses a different partition: {dest}")
        write_json(id_file, chunk)
        started = time.perf_counter()
        summary_file = dest / "summary.json"
        if not summary_file.exists():
            subprocess.run([sys.executable, "part3/run.py", "evaluate", "--models", *MODELS,
                            "--ids-file", str(id_file), "--output", str(dest), "--save-predictions"],
                           cwd=ROOT, check=True)
        report = json.loads(summary_file.read_text())
        if (report["selection_sha256"] != selection or report["count"] != len(chunk)
                or report["GT_used_for_inference"] or report["source"] != "recurrent"):
            raise ValueError(f"Configuration mismatch: {dest}")
        max_difference = max(max_difference, report["max_course_metric_difference"])
        for name in MODELS:
            rows = read_rows(dest / f"{name}.csv")
            if [int(row["id"]) for row in rows] != chunk:
                raise ValueError(f"Missing or misordered {name} predictions in {dest}")
            collected[name].update((int(row["id"]), row) for row in rows)
            if name in {"raw", "base", "fm_13"}:
                for image_id in set(chunk).intersection(CASES):
                    filename = f"{image_id:04d}.npy"
                    source = dest / "predictions" / name / filename
                    target = output / "predictions" / name / filename
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, target)
        print(f"VERIFIED {offset+len(chunk)}/{len(ids)}; shard seconds {time.perf_counter()-started:.1f}", flush=True)
    means = {}
    for name, lookup in collected.items():
        rows = [lookup[i] for i in ids]
        with (output / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        means[name] = {k: float(np.mean([float(row[k]) for row in rows]))
                       for k in rows[0] if k != "id"}
        if not all(np.isfinite(x) for x in means[name].values()):
            raise ValueError(f"Nonfinite result for {name}")
    write_json(output / "summary.json", {"count": len(ids), "complete_official_test": True,
               "selection_sha256": selection, "source": "recurrent", "backbone": "UniDepthV2 ViT-S",
               "GT_used_for_inference": False, "max_course_metric_difference": max_difference,
               "methods": means})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/school_final/nyu")
    parser.add_argument("--shard-size", type=int, default=32)
    args = parser.parse_args()
    if args.shard_size < 1:
        parser.error("--shard-size must be positive")
    evaluate(args.output.resolve(), args.shard_size)
