"""
SENTINELAI - Block 2 (Person Detection) - Variant benchmark (v2)
=============================================================
Measures REAL inference speed of YOLOv8n/s/m/l/x on THIS machine's GPU,
using real CHAD frames (not synthetic images), both one-frame-at-a-time
and batched, and checks each against the actual expected Block 2 load.

Why this exists: the model comparison report (block2_persondetector_report.md)
only has published literature numbers (different GPUs, different frames).
Following the same "actual results, not estimates" standard used for Block 1
(supervisor asked for the whole-dataset numbers instead of the 4-clip sample),
Block 2's variant choice should be picked from a benchmark run on the actual
laptop GPU, not from someone else's RTX 3050/4060/3090 numbers.

V2 CHANGE -- corrected demand model (v1 asked the wrong question): v1 divided
single-stream fps by the stream count and demanded EVERY stream independently
sustain the full source fps, all the time -- that models 4 separate always-on
detectors competing for one GPU. The design that actually fits this pipeline
is a single shared Block 2 worker draining one queue fed by all 4 streams,
and it only ever sees frames Block 1 already flagged (30.96% of frames,
dataset-wide, with Frame Differencing -- see full_dataset_safetynet_summary.json).
So the real AVERAGE demand is:
    demand_fps = streams * source_fps * block1_flagged_fraction
On a real RTX 3060 Laptop GPU run, this changed the answer completely: v1's
per-stream framing said no variant cleared the bar; against the corrected
~37fps average-demand bar, yolov8n/s clear it comfortably, m is razor-thin,
and l/x are actually below it outright (can't sustain the average, not just
bursts). Bursts (several cameras flagged at once) will still briefly exceed
any variant's capacity -- that's expected and fine for a surveillance
pipeline as long as Block 2 buffers rather than drops frames during them,
the same "bound it, don't chase eliminating it" logic as Block 1's safety net.

V2 ADDITION -- batched inference: v1 timed one `model.predict(frame)` call
per frame. Real per-call Python/CUDA-launch overhead dominates at these small
sizes, so this also times submitting `batch_size` frames as ONE call
(`model.predict([f1, f2, ...])`), which is closer to how a real multi-camera
Block 2 would be built (a shared worker draining several streams' frames
together) and can show meaningfully higher effective throughput.

Usage:
    python block2_yolo_benchmark.py
    python block2_yolo_benchmark.py --clip CHAD_Videos/1_001_0.mp4 --n-frames 200
    python block2_yolo_benchmark.py --variants n s          # skip m/l/x
    python block2_yolo_benchmark.py --streams 4 --block1-flagged-fraction 0.3096

Notes:
  - First run downloads each variant's .pt weights automatically via the
    `ultralytics` package (needs internet once; cached after that).
  - Requires: pip install ultralytics
  - Uses whatever device `ultralytics`/`torch` picks automatically (CUDA GPU
    if available, else CPU) and prints which one it used -- if this prints
    "cpu" on a machine with a dedicated NVIDIA GPU, torch's CUDA build isn't
    installed correctly; worth fixing before trusting the numbers, since CPU
    inference is 50-100x slower and will look artificially bad.
"""
import argparse
import json
import time
from pathlib import Path

import cv2

VARIANTS = ["n", "s", "m", "l", "x"]
PERSON_CLASS = 0  # COCO class 0 = "person"


def sample_frames(clip_path, n_frames):
    """Evenly-spaced frames across the clip, not just the first N (which
    could all be near-identical / near-empty and give a misleadingly easy
    benchmark)."""
    cap = cv2.VideoCapture(str(clip_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        raise RuntimeError(f"Could not read frame count from {clip_path}")
    n_frames = min(n_frames, total)
    idxs = sorted(set(int(i * total / n_frames) for i in range(n_frames)))
    frames = []
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if ok:
            frames.append(frame)
    cap.release()
    return frames


def _device_and_name():
    import torch
    device = 0 if torch.cuda.is_available() else "cpu"
    name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    return device, name


def benchmark_variant_sequential(model, frames, device, warmup=10):
    """One model.predict() call per frame -- v1's approach."""
    for f in frames[:min(warmup, len(frames))]:
        model.predict(f, classes=[PERSON_CLASS], device=device, verbose=False)

    t0 = time.perf_counter()
    n_detections = 0
    for f in frames:
        result = model.predict(f, classes=[PERSON_CLASS], device=device, verbose=False)[0]
        n_detections += len(result.boxes)
    elapsed = time.perf_counter() - t0

    fps = len(frames) / elapsed if elapsed > 0 else float("nan")
    return {
        "fps": round(fps, 1),
        "elapsed_sec": round(elapsed, 2),
        "avg_person_detections_per_frame": round(n_detections / len(frames), 2),
    }


def benchmark_variant_batched(model, frames, device, batch_size, warmup_batches=3):
    """batch_size frames per model.predict() call -- simulates a shared
    worker draining several camera streams' flagged frames together."""
    batches = [frames[i:i + batch_size] for i in range(0, len(frames), batch_size)]
    batches = [b for b in batches if b]  # drop empty tail
    for b in batches[:min(warmup_batches, len(batches))]:
        model.predict(b, classes=[PERSON_CLASS], device=device, verbose=False)

    t0 = time.perf_counter()
    n_frames_processed = 0
    n_detections = 0
    for b in batches:
        results = model.predict(b, classes=[PERSON_CLASS], device=device, verbose=False)
        n_frames_processed += len(b)
        n_detections += sum(len(r.boxes) for r in results)
    elapsed = time.perf_counter() - t0

    fps = n_frames_processed / elapsed if elapsed > 0 else float("nan")
    return {
        "fps": round(fps, 1),
        "elapsed_sec": round(elapsed, 2),
        "batch_size": batch_size,
        "avg_person_detections_per_frame": round(n_detections / n_frames_processed, 2),
    }


def benchmark_variant(size, frames, batch_size):
    from ultralytics import YOLO

    model = YOLO(f"yolov8{size}.pt")
    device, device_name = _device_and_name()

    seq = benchmark_variant_sequential(model, frames, device)
    batched = benchmark_variant_batched(model, frames, device, batch_size)

    return {
        "variant": f"yolov8{size}",
        "device": device_name,
        "n_frames": len(frames),
        "fps_sequential": seq["fps"],
        "fps_batched": batched["fps"],
        "batch_size": batch_size,
        "avg_person_detections_per_frame": seq["avg_person_detections_per_frame"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default="CHAD_Videos/1_001_0.mp4",
                     help="A CHAD clip to sample frames from (path relative to cwd, or absolute)")
    ap.add_argument("--n-frames", type=int, default=150,
                     help="Number of frames to sample+time per variant (default 150)")
    ap.add_argument("--variants", nargs="+", default=VARIANTS, choices=VARIANTS,
                     help="Which variants to test (default: all 5)")
    ap.add_argument("--streams", type=int, default=4,
                     help="Number of simultaneous camera streams (default 4)")
    ap.add_argument("--source-fps", type=float, default=30.0,
                     help="Source video frame rate each camera captures at (default 30)")
    ap.add_argument("--block1-flagged-fraction", type=float, default=0.3096,
                     help="Fraction of frames Block 1 forwards to Block 2, dataset-wide "
                          "(default 0.3096 = Frame Differencing, k=30 safety net, from "
                          "full_dataset_safetynet_summary.json). Use 0.5107 for MOG2, or "
                          "1.0 to benchmark against undiscounted full frame rate.")
    ap.add_argument("--batch-size", type=int, default=None,
                     help="Frames per batched predict() call (default: --streams)")
    ap.add_argument("--out", default="block2_benchmark_results.json")
    args = ap.parse_args()
    batch_size = args.batch_size or args.streams

    clip_path = Path(args.clip)
    if not clip_path.exists():
        raise SystemExit(f"Clip not found: {clip_path}")

    print(f"Sampling {args.n_frames} frames from {clip_path} ...")
    frames = sample_frames(clip_path, args.n_frames)
    print(f"Got {len(frames)} frames.\n")

    demand_fps = args.streams * args.source_fps * args.block1_flagged_fraction
    print(f"Demand model: {args.streams} streams x {args.source_fps} fps x "
          f"{args.block1_flagged_fraction:.4f} flagged-fraction = "
          f"{demand_fps:.1f} fps average demand on a single shared Block 2 worker\n")

    results = []
    for size in args.variants:
        print(f"--- yolov8{size} ---")
        r = benchmark_variant(size, frames, batch_size)
        r["demand_fps"] = round(demand_fps, 1)
        r["margin_sequential"] = round(r["fps_sequential"] / demand_fps, 2) if demand_fps else None
        r["margin_batched"] = round(r["fps_batched"] / demand_fps, 2) if demand_fps else None
        r["clears_avg_demand_sequential"] = r["fps_sequential"] >= demand_fps
        r["clears_avg_demand_batched"] = r["fps_batched"] >= demand_fps
        print(f"  device: {r['device']}")
        print(f"  sequential: {r['fps_sequential']} fps  (margin {r['margin_sequential']}x over "
              f"{demand_fps:.1f} fps average demand, "
              f"{'OK' if r['clears_avg_demand_sequential'] else 'BELOW DEMAND'})")
        print(f"  batched(x{batch_size}): {r['fps_batched']} fps  (margin {r['margin_batched']}x, "
              f"{'OK' if r['clears_avg_demand_batched'] else 'BELOW DEMAND'})")
        print(f"  avg person detections/frame: {r['avg_person_detections_per_frame']}\n")
        results.append(r)

    print("=" * 100)
    print(f"SUMMARY  ({args.streams} streams x {args.source_fps} fps x "
          f"{args.block1_flagged_fraction:.4f} flagged = {demand_fps:.1f} fps avg demand, "
          f"clip={clip_path.name})")
    print("=" * 100)
    print(f"{'variant':<10}{'sequential fps':<16}{'batched fps':<16}"
          f"{'margin(seq)':<14}{'margin(batch)':<14}{'clears demand?':<16}")
    for r in results:
        mark = "YES" if (r["clears_avg_demand_sequential"] or r["clears_avg_demand_batched"]) else "no"
        print(f"{r['variant']:<10}{r['fps_sequential']:<16}{r['fps_batched']:<16}"
              f"{r['margin_sequential']:<14}{r['margin_batched']:<14}{mark:<16}")

    # Prefer the largest (most accurate) variant that clears average demand with
    # reasonable margin (>=1.2x) on EITHER path, since accuracy is free once the
    # throughput budget is met, and margin matters for absorbing bursts.
    order = [f"yolov8{s}" for s in VARIANTS]
    candidates = [r for r in results
                  if max(r["margin_sequential"], r["margin_batched"]) >= 1.2]
    if candidates:
        best = max(candidates, key=lambda r: order.index(r["variant"]))
        best_path = "batched" if best["margin_batched"] >= best["margin_sequential"] else "sequential"
        print(f"\nRecommendation: {best['variant']} ({best_path} path, "
              f"{max(best['margin_sequential'], best['margin_batched'])}x margin over average "
              f"demand) -- the most accurate variant with real headroom to absorb bursts where "
              f"several cameras are flagged at once.")
    else:
        near = [r for r in results if max(r["margin_sequential"], r["margin_batched"]) >= 1.0]
        if near:
            best = max(near, key=lambda r: order.index(r["variant"]))
            print(f"\nNo variant has >=1.2x margin over average demand. {best['variant']} is the "
                  f"largest that at least clears it (thin margin) -- expect queueing lag during "
                  f"bursts; consider dropping to a smaller variant or reducing --streams/"
                  f"--source-fps assumptions if that's not acceptable.")
        else:
            print(f"\nNo variant clears the {demand_fps:.1f} fps AVERAGE demand at all, sequential "
                  f"or batched -- this is a persistent bottleneck, not just a burst problem. "
                  f"Consider: fewer simultaneous streams, a lower Block 1 flagged-fraction "
                  f"(stricter motion threshold), smaller input resolution, or yolov8n as the "
                  f"floor with an explicit frame-drop policy under sustained overload.")

    with open(args.out, "w") as f:
        json.dump({"args": vars(args), "demand_fps": demand_fps, "results": results}, f, indent=2)
    print(f"\nSaved: {args.out}")


if __name__ == "__main__":
    main()
