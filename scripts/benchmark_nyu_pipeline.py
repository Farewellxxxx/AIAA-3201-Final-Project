"""Measure warm, batch-one RGB-to-metric-depth latency without feature caches.

Historical online-SAM benchmark. Run part3/run.py init and supply the same environment paths as for evaluation.
Each method runs in a fresh subprocess so peak memory excludes other methods.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "part3" / "boundary_transport"))
METHODS = ("raw", "fm_13", "nosam_fm_13")


def measure(method, frame_count, warmup_count, output):
    import cv2
    import h5py
    from scipy.io import loadmat
    import torch
    from locations import DATA
    from predict import Pipeline
    from semantics import load_generator, native_slic, sam_partition
    from unidepth_input import load_model, predict

    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(1337)
    ids = np.asarray(loadmat(DATA / "splits.mat")["testNdxs"]).ravel().astype(int) - 1
    if frame_count + warmup_count > len(ids) or min(frame_count, warmup_count) < 1:
        raise ValueError("Choose positive warm-up and timed sizes within the test split.")
    indices = np.linspace(warmup_count, len(ids) - 1, frame_count, dtype=int)
    selected = [int(i) for i in np.r_[ids[:warmup_count], ids[indices]]]
    with h5py.File(DATA / "nyu_depth_v2_labeled.mat") as data:
        frames = [data["images"][i].transpose(2, 1, 0).copy() for i in selected]
    if any(rgb.shape != (480, 640, 3) for rgb in frames):
        raise ValueError("Expected native 480 x 640 NYU RGB frames.")
    backbone = load_model()
    refiner = Pipeline(method) if method != "raw" else None
    generator = load_generator(None) if method == "fm_13" else None
    encoder_shapes = {}
    def shape_probe(name):
        def record_shape(_module, args):
            encoder_shapes[name] = list(args[0].shape)
        return record_shape
    probes = [backbone.pixel_encoder.register_forward_pre_hook(shape_probe("unidepth_vit"))]
    if generator is not None:
        probes.append(generator.predictor.model.image_encoder.register_forward_pre_hook(shape_probe("sam_vit")))
    rows = []
    with torch.inference_mode():
        for position, (image_id, rgb) in enumerate(zip(selected, frames)):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            raw = predict(backbone, rgb)
            torch.cuda.synchronize()
            after_raw = time.perf_counter()
            labels = None
            if generator is not None:
                with torch.autocast("cuda", dtype=torch.float16):
                    masks = generator.generate(rgb)
                labels, _, _ = sam_partition(masks, native_slic(rgb, raw))
                del masks
                torch.cuda.synchronize()
            after_labels = time.perf_counter() if generator is not None else after_raw
            if refiner is not None:
                depth, info = refiner(rgb, raw, labels, "recurrent")
                torch.cuda.synchronize()
                end = time.perf_counter()
                del info
            else:
                depth = raw
                end = after_raw
            if depth.shape != (480, 640) or not np.isfinite(depth).all() or (depth <= 0).any():
                raise ValueError(f"Invalid depth for image {image_id} from {method}")
            if position == 0:
                for probe in probes:
                    probe.remove()
                if len(encoder_shapes) != len(probes):
                    raise RuntimeError("An encoder did not report its input size during warm-up.")
            if position >= warmup_count:
                rows.append({
                    "id": image_id, "total_s": end - start,
                    "raw_s": after_raw - start, "sam_slic_partition_s": after_labels - after_raw,
                    "refinement_s": end - after_labels,
                    "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                    "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
                })
                print(f"{method} {image_id} {end - start:.4f} s", flush=True)
    summary = {
        "ids": selected[warmup_count:], "warmup_ids": selected[:warmup_count],
        "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
        "cuda": torch.version.cuda, "python": platform.python_version(),
        "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "input_hw": [480, 640], "output_hw": [480, 640], "batch_size": 1,
        "observed_encoder_input_bchw": encoder_shapes,
        "timing_scope": "In-memory RGB through CPU float32 depth, synchronized wall time. Model loading, image decoding, disk I/O and scoring excluded. A fresh process per method.",
        "precision": "Official UniDepthV2 infer FP16 autocast; SAM generator FP16 autocast; learned refinement FP32 (geometry features round-tripped through FP16); TF32 disabled.",
        "cache": "Resident weights only; raw depth and segmentation regenerated for each frame when used.",
        "stage_definitions": {"raw_s": "RGB preprocessing, UniDepthV2 and CPU depth transfer",
                              "sam_slic_partition_s": "SAM mask generation, SLIC fallback and CPU mask partition",
                              "refinement_s": "Calibration, recurrent base, CPU geometry and transport including CPU output"},
        "metrics": {key: {"median": float(np.median(vals)), "mean": float(np.mean(vals)),
                          "p90": float(np.percentile(vals, 90)), "max": float(np.max(vals))}
                    for key in rows[0] if key != "id" for vals in [[row[key] for row in rows]]},
    }
    with (output / f"{method}.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (output / f"{method}.json").write_text(json.dumps(summary, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--output", type=Path, default=ROOT / "results/school_a6000/efficiency")
    parser.add_argument("--worker", choices=METHODS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.worker:
        measure(args.worker, args.frames, args.warmup, args.output)
        return
    methods = {}
    for method in args.methods:
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", method,
                        "--frames", str(args.frames), "--warmup", str(args.warmup),
                        "--output", str(args.output.resolve())], check=True)
        methods[method] = json.loads((args.output / f"{method}.json").read_text())
    (args.output / "timing_summary.json").write_text(json.dumps(methods, indent=2) + "\n")


if __name__ == "__main__":
    main()
