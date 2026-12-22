"""
SENTINELAI -- Block 1: matched-operating-point comparison (audit of the
FrameDiff-vs-MOG2 decision in block1_predetection_report.md).
========================================================================

WHY THIS EXISTS
---------------
`full_dataset_eval.py` scores each algorithm at ONE fixed setting
(FrameDiff thresh=25, MOG2 varThreshold=25) and compares their actor
recall. Over all 412 clips that gave:

    FrameDiff   recall 59.97%   frames flagged 28.57%
    MOG2_clean  recall 72.05%   frames flagged 49.38%

MOG2 "wins" by 12 points -- but it also flags 1.73x as many frames. The
recall metric is "does the mask have ANY foreground pixel inside the
actor's box", which any looser mask wins by default. So that comparison
cannot distinguish "MOG2 is a better detector" from "MOG2 is the same
detector turned up louder". A pre-filter's whole purpose is to forward
FEWER frames, so recall at an uncontrolled flag rate is not a decision
metric.

This script sweeps each algorithm's sensitivity knob and reports recall
as a function of the flag rate it costs, so the two can be compared at
equal cost -- the ROC-style comparison the choice actually needs.

WHAT ELSE IT FIXES vs full_dataset_eval.py
------------------------------------------
1. Bounding-box coordinate space. CHAD's camera-4 annotations are in
   1280x720 space, but clip 4_008_0's VIDEO is 1920x1080 (all 112 other
   camera-4 clips are 1280x720). full_dataset_eval.py derives its scale
   from the video header, so on that one clip every box is placed at 2/3
   of its true position and size. Verified by IoU against YOLOv8 person
   detections: 0.782 with the 1.5x correction, 0.151 without.
   Here the scale comes from the ANNOTATION space (per camera), not the
   video header.
2. MOG2 cold start. MOG2 needs ~history frames before its background
   model is usable; full_dataset_eval.py scores from frame 0, so MOG2's
   early frames are scored against an immature model. Here the first
   WARMUP frames are processed (to build the model) but not scored, for
   BOTH algorithms, so neither gets a handicap.
3. Strictness of the hit test. "Any foreground pixel in the box" is a
   very lenient bar -- the report itself flags this. Both the lenient
   test and a stricter one (>=COVERAGE_STRICT of the box's pixels are
   foreground) are recorded, so we can see whether the ranking depends
   on the bar.

Usage:
    python deliverables/block1_fair_comparison.py                # full run
    python deliverables/block1_fair_comparison.py --limit 4      # smoke test
Resumable: writes after every clip, skips clips already recorded.
"""
import argparse
import glob
import json
import os
import pickle
import time

import cv2
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(SCRIPT_DIR)
VIDEO_DIR = os.path.join(BASE, "CHAD_Videos")
ANNOT_DIR = os.path.join(BASE, "CHAD_Meta", "annotations")
LABEL_DIR = os.path.join(BASE, "CHAD_Meta", "anomaly_labels")
OUT_JSON = os.path.join(SCRIPT_DIR, "block1_fair_comparison.json")

SCHEMA = 1
RESIZE_WIDTH = 640
WARMUP = 150            # frames processed but not scored (MOG2 model build-up)
MAX_SCORED = 1000       # scored frames per clip, keeps the sweep affordable
COVERAGE_STRICT = 0.05  # strict hit: >=5% of the box's pixels are foreground
CLIPS_PER_CELL = 5      # clips per (camera, normal/anomalous) cell -> 40 total

FD_THRESHOLDS = [8, 12, 16, 20, 25, 30, 40, 60]
MOG2_VARTHRESHOLDS = [16, 25, 50]

# Coordinate space CHAD's annotations are expressed in, per camera. Cameras
# 1-3 annotate at 1920x1080, camera 4 at 1280x720 -- INCLUDING clip 4_008_0,
# whose video was re-encoded to 1920x1080 without the boxes being updated.
ANNOT_WIDTH = {"1": 1920, "2": 1920, "3": 1920, "4": 1280}

KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def mog2_clean(sub, frame_bgr):
    mask = sub.apply(frame_bgr)
    fg = (mask == 255).astype(np.uint8) * 255
    clean = cv2.morphologyEx(fg, cv2.MORPH_OPEN, KERNEL, iterations=1)
    return cv2.morphologyEx(clean, cv2.MORPH_CLOSE, KERNEL, iterations=2)


def box_coverage(mask, bbox_scaled):
    """Fraction of the box's pixels that are foreground. 0.0 if box is off-frame."""
    x, y, w, h = bbox_scaled
    H, W = mask.shape
    x0, y0 = max(0, int(round(x))), max(0, int(round(y)))
    x1 = min(W, int(round(x + max(w, 1))))
    y1 = min(H, int(round(y + max(h, 1))))
    if x1 <= x0 or y1 <= y0:
        return 0.0
    region = mask[y0:y1, x0:x1]
    return float((region > 0).mean())


def new_cell():
    return {"hit_lenient": 0, "hit_strict": 0, "total": 0,
            "hit_lenient_anom": 0, "hit_strict_anom": 0, "total_anom": 0,
            "frames_flagged": 0, "frames_scored": 0}


def setting_names():
    return ([f"FrameDiff@{t}" for t in FD_THRESHOLDS]
            + [f"MOG2_clean@{v}" for v in MOG2_VARTHRESHOLDS])


def pick_clips():
    """Stratified sample: CLIPS_PER_CELL clips per (camera, anomalous?) cell,
    preferring clips with the most annotated actor instances so each clip
    contributes real statistics rather than an empty parking lot."""
    by_cell = {}
    for p in sorted(glob.glob(os.path.join(ANNOT_DIR, "*.pkl"))):
        clip = os.path.splitext(os.path.basename(p))[0]
        cam, _, flag = clip.split("_")
        if not os.path.exists(os.path.join(VIDEO_DIR, clip + ".mp4")):
            continue
        n_inst = sum(len(v) for v in pickle.load(open(p, "rb")).values())
        if n_inst == 0:
            continue
        by_cell.setdefault((cam, flag), []).append((n_inst, clip))
    chosen = []
    for cell in sorted(by_cell):
        ranked = sorted(by_cell[cell], reverse=True)[:CLIPS_PER_CELL]
        chosen += [c for _, c in ranked]
    return chosen


def eval_clip(clip):
    annots = pickle.load(open(os.path.join(ANNOT_DIR, clip + ".pkl"), "rb"))
    labels = np.load(os.path.join(LABEL_DIR, clip + ".npy"))

    cap = cv2.VideoCapture(os.path.join(VIDEO_DIR, clip + ".mp4"))
    if not cap.isOpened():
        cap.release()
        return {"error": "could not open video"}

    # Scale from the ANNOTATION coordinate space, not the video header.
    scale = RESIZE_WIDTH / ANNOT_WIDTH[clip[0]]

    cells = {name: new_cell() for name in setting_names()}
    subs = {v: cv2.createBackgroundSubtractorMOG2(
                history=120, varThreshold=v, detectShadows=True)
            for v in MOG2_VARTHRESHOLDS}

    prev_blur = None
    idx = 0
    scored = 0
    t0 = time.time()
    while scored < MAX_SCORED:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (RESIZE_WIDTH, int(h * RESIZE_WIDTH / w)))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)

        masks = {}
        for v, sub in subs.items():
            masks[f"MOG2_clean@{v}"] = mog2_clean(sub, small)
        if prev_blur is not None:
            diff = cv2.absdiff(blur, prev_blur)          # both blurred
            for t in FD_THRESHOLDS:
                masks[f"FrameDiff@{t}"] = cv2.threshold(
                    diff, t, 255, cv2.THRESH_BINARY)[1]
        prev_blur = blur

        # Warm-up frames build the models but are never scored, for any setting.
        if idx < WARMUP or len(masks) != len(cells):
            idx += 1
            continue

        frame_annots = annots.get(idx, {})
        is_anom = bool(idx < len(labels) and labels[idx] == 1)
        boxes = [[v * scale for v in val[0]] for val in frame_annots.values()]

        for name, mask in masks.items():
            c = cells[name]
            c["frames_scored"] += 1
            c["frames_flagged"] += int((mask.mean() / 255.0) > 0.001)
            for bb in boxes:
                cov = box_coverage(mask, bb)
                lenient, strict = cov > 0.0, cov >= COVERAGE_STRICT
                c["total"] += 1
                c["hit_lenient"] += int(lenient)
                c["hit_strict"] += int(strict)
                if is_anom:
                    c["total_anom"] += 1
                    c["hit_lenient_anom"] += int(lenient)
                    c["hit_strict_anom"] += int(strict)
        scored += 1
        idx += 1
    cap.release()

    return {"frames_read": idx, "frames_scored": scored,
            "elapsed_sec": round(time.time() - t0, 1), "cells": cells}


def summarise(results):
    agg = {name: new_cell() for name in setting_names()}
    for r in results.values():
        if "error" in r:
            continue
        for name, c in r["cells"].items():
            for k in agg[name]:
                agg[name][k] += c[k]
    rows = []
    for name, c in agg.items():
        if not c["total"]:
            continue
        rows.append({
            "setting": name,
            "algo": name.split("@")[0],
            "knob": int(name.split("@")[1]),
            "flag_rate": c["frames_flagged"] / c["frames_scored"],
            "recall_lenient": c["hit_lenient"] / c["total"],
            "recall_strict": c["hit_strict"] / c["total"],
            "recall_anom_lenient": (c["hit_lenient_anom"] / c["total_anom"]
                                    if c["total_anom"] else None),
            "recall_anom_strict": (c["hit_strict_anom"] / c["total_anom"]
                                   if c["total_anom"] else None),
            "actor_instances": c["total"],
            "anom_instances": c["total_anom"],
            "frames_scored": c["frames_scored"],
        })
    return sorted(rows, key=lambda r: (r["algo"], r["flag_rate"]))


def print_table(rows):
    print("\n" + "=" * 104)
    print("MATCHED-OPERATING-POINT COMPARISON  (recall at the flag rate it costs)")
    print("=" * 104)
    print(f"{'setting':<18}{'flag rate':>11}{'recall':>10}{'recall':>10}"
          f"{'anom rec':>11}{'anom rec':>11}{'actors':>11}")
    print(f"{'':<18}{'(cost)':>11}{'lenient':>10}{'strict':>10}"
          f"{'lenient':>11}{'strict':>11}{'':>11}")
    print("-" * 104)
    last = None
    for r in rows:
        if last and r["algo"] != last:
            print("-" * 104)
        last = r["algo"]
        aL = f"{r['recall_anom_lenient']:.4f}" if r["recall_anom_lenient"] is not None else "n/a"
        aS = f"{r['recall_anom_strict']:.4f}" if r["recall_anom_strict"] is not None else "n/a"
        print(f"{r['setting']:<18}{r['flag_rate']:>11.4f}{r['recall_lenient']:>10.4f}"
              f"{r['recall_strict']:>10.4f}{aL:>11}{aS:>11}{r['actor_instances']:>11}")
    print("=" * 104)
    print("\nRead this by COLUMN, not by row: compare two settings only where their\n"
          "flag rates are similar. A setting with a higher recall AND a higher flag\n"
          "rate has not been shown to be better -- it has been shown to be louder.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()

    results = {}
    if os.path.exists(OUT_JSON):
        data = json.load(open(OUT_JSON))
        if data.get("_schema") == SCHEMA:
            results = data.get("clips", {})

    if not args.summary_only:
        clips = pick_clips()
        if args.limit:
            clips = clips[:args.limit]
        todo = [c for c in clips if c not in results]
        print(f"{len(clips)} clips selected, {len(results)} already done, "
              f"{len(todo)} to go.\n")
        for i, clip in enumerate(todo, 1):
            r = eval_clip(clip)
            results[clip] = r
            tmp = OUT_JSON + ".tmp"
            json.dump({"_schema": SCHEMA, "clips": results}, open(tmp, "w"), indent=1)
            os.replace(tmp, OUT_JSON)
            if "error" in r:
                print(f"[{i}/{len(todo)}] {clip}: ERROR {r['error']}")
            else:
                print(f"[{i}/{len(todo)}] {clip}: {r['frames_scored']} frames scored "
                      f"in {r['elapsed_sec']}s")

    rows = summarise(results)
    print_table(rows)
    json.dump(rows, open(os.path.join(SCRIPT_DIR, "block1_fair_comparison_summary.json"),
                         "w"), indent=2)
    print(f"\nWrote block1_fair_comparison_summary.json ({len(results)} clips)")


if __name__ == "__main__":
    main()
