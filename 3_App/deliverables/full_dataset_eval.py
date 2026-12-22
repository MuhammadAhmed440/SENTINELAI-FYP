"""
SENTINELAI -- Block 1 Full-Dataset Ground-Truth Evaluation (MOG2 vs Frame Diff)
=================================================================================
Extends ground_truth_eval.py (which only checked 4 sample clips) to the WHOLE
CHAD dataset, running BOTH finalist Block 1 candidates side by side so they
can be compared on equal footing at full scale:

  - FrameDiff  : predetection_framediff_final.py's method (thresholded
                 frame-to-frame grayscale difference)
  - MOG2_clean : predetection_mog2_final.py's method (adaptive MOG2
                 background subtraction + morphological open->close cleanup)

Also adds the breakdown the supervisor asked for: results split by how many
people are in frame (0 / 1 / 2+), not just an overall number, for EACH
algorithm.

Method (same metric as ground_truth_eval.py / block1_predetection_report.md
Section 8, just run over every clip instead of 4, and for both algorithms):
  For every frame, get each algorithm's motion mask. For every frame that
  has >=1 CHAD-annotated actor, check whether that mask has ANY foreground
  pixel inside the actor's (rescaled) bounding box -> hit or miss ("actor
  recall"). Frames where the actor is also CHAD-labeled anomalous get
  counted separately ("anomaly-frame recall"). Frames are additionally
  bucketed by actor count in that frame:
      0 actors   -> not counted in single/multi (nothing to detect)
      1 actor    -> "single" bucket
      >=2 actors -> "multi" bucket   <-- what the supervisor asked about

Run this from the FYP folder root (or anywhere -- paths are computed
relative to this script's own location, deliverables\\..).

Usage:
    python deliverables\\full_dataset_eval.py            # full run, all clips
    python deliverables\\full_dataset_eval.py --limit 5   # quick sanity check, first 5 clips only
    python deliverables\\full_dataset_eval.py --clip 1_066_1   # just one named clip

Resumable: writes deliverables\\full_dataset_results.json after EVERY clip
and skips clips already recorded there on restart. Safe to Ctrl+C and
re-run later -- it picks up where it left off.

NOTE ON THE OLD RESULTS FILE: this version scores two algorithms per clip
instead of one, so its results.json schema differs from the earlier
single-algorithm version. If deliverables\\full_dataset_results.json exists
from an earlier run of the old script, this version detects the schema
mismatch, backs it up to full_dataset_results.json.bak_v1, and starts a
fresh file automatically -- no manual cleanup needed.
"""
import cv2
import numpy as np
import pickle
import json
import os
import time
import glob
import argparse

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))      # ...\FYP\deliverables
BASE = os.path.dirname(SCRIPT_DIR)                            # ...\FYP
VIDEO_DIR = os.path.join(BASE, "CHAD_Videos")
ANNOT_DIR = os.path.join(BASE, "CHAD_Meta", "annotations")
LABEL_DIR = os.path.join(BASE, "CHAD_Meta", "anomaly_labels")
OUT_JSON = os.path.join(SCRIPT_DIR, "full_dataset_results.json")
SUMMARY_JSON = os.path.join(SCRIPT_DIR, "full_dataset_summary.json")

SCHEMA_VERSION = 2

RESIZE_WIDTH = 640
THRESH = 25
MIN_MOTION_RATIO = 0.001
MULTI_PERSON_CUTOFF = 2  # >=2 actors in frame counts as "multi-person"
ALGOS = ["FrameDiff", "MOG2_clean"]
KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def frame_diff_mask(prev_gray_blurred, gray_blurred, thresh=THRESH):
    """Both inputs must already be Gaussian-blurred (see main loop) -- matches
    predetection_framediff_final.py's PreDetector.process(), which blurs both
    the current and the stored previous frame identically before diffing."""
    diff = cv2.absdiff(gray_blurred, prev_gray_blurred)
    _, m = cv2.threshold(diff, thresh, 255, cv2.THRESH_BINARY)
    return m


def mog2_clean_mask(sub, frame_bgr):
    mask = sub.apply(frame_bgr)
    fg = (mask == 255).astype(np.uint8) * 255
    clean = cv2.morphologyEx(fg, cv2.MORPH_OPEN, KERNEL, iterations=1)
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, KERNEL, iterations=2)
    return clean


def hit(mask, bbox_scaled):
    x, y, w, h = [int(round(v)) for v in bbox_scaled]
    H, W = mask.shape
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + max(w, 1)), min(H, y + max(h, 1))
    if x1 <= x0 or y1 <= y0:
        return False
    region = mask[y0:y1, x0:x1]
    return region.size > 0 and region.max() > 0


def new_bucket():
    return {"hit": 0, "total": 0, "hit_anom": 0, "total_anom": 0,
            "frames_flagged": 0, "frames_total": 0}


def new_algo_buckets():
    return {algo: {"single": new_bucket(), "multi": new_bucket(), "overall": new_bucket()}
            for algo in ALGOS}


def discover_clips():
    pkls = sorted(glob.glob(os.path.join(ANNOT_DIR, "*.pkl")))
    clips = []
    for p in pkls:
        clip = os.path.splitext(os.path.basename(p))[0]
        video = os.path.join(VIDEO_DIR, clip + ".mp4")
        label = os.path.join(LABEL_DIR, clip + ".npy")
        if os.path.exists(video) and os.path.exists(label):
            clips.append(clip)
        else:
            print(f"  [skip] {clip}: missing video or label file")
    return clips


def load_results():
    if not os.path.exists(OUT_JSON):
        return {}
    with open(OUT_JSON) as f:
        data = json.load(f)
    if data.get("_schema") != SCHEMA_VERSION:
        bak = OUT_JSON + ".bak_v1"
        print(f"Existing results file is from an older script version -- "
              f"backing it up to {os.path.basename(bak)} and starting fresh.\n")
        os.replace(OUT_JSON, bak)
        return {}
    return data.get("clips", {})


def save_results(clips_dict):
    tmp = OUT_JSON + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"_schema": SCHEMA_VERSION, "clips": clips_dict}, f, indent=2)
    os.replace(tmp, OUT_JSON)


def eval_clip(clip):
    video_path = os.path.join(VIDEO_DIR, clip + ".mp4")
    annot_path = os.path.join(ANNOT_DIR, clip + ".pkl")
    label_path = os.path.join(LABEL_DIR, clip + ".npy")

    with open(annot_path, "rb") as f:
        annots = pickle.load(f)
    labels = np.load(label_path)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        cap.release()
        return {"error": "could not open video"}
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    if orig_w == 0:
        cap.release()
        return {"error": "zero frame width"}
    scale = RESIZE_WIDTH / orig_w

    buckets = new_algo_buckets()
    sub = cv2.createBackgroundSubtractorMOG2(history=120, varThreshold=25, detectShadows=True)
    prev_gray = None
    idx = 0
    t0 = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        frame_small = cv2.resize(frame, (RESIZE_WIDTH, int(h * RESIZE_WIDTH / w)))
        gray = cv2.cvtColor(frame_small, cv2.COLOR_BGR2GRAY)
        gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)

        mog_mask = mog2_clean_mask(sub, frame_small)
        fd_mask = frame_diff_mask(prev_gray, gray_blur) if prev_gray is not None else None

        masks = {"FrameDiff": fd_mask, "MOG2_clean": mog_mask}

        frame_annots = annots.get(idx, {})
        n_actors = len(frame_annots)
        is_anom = bool(idx < len(labels) and labels[idx] == 1)
        bucket_name = "multi" if n_actors >= MULTI_PERSON_CUTOFF else ("single" if n_actors == 1 else None)
        names = ["overall"] + ([bucket_name] if bucket_name else [])

        for algo, mask in masks.items():
            has_motion = bool(mask is not None and (mask.mean() / 255.0) > MIN_MOTION_RATIO)
            for name in names:
                buckets[algo][name]["frames_total"] += 1
                buckets[algo][name]["frames_flagged"] += int(has_motion)

            if mask is not None:
                for actor_id, val in frame_annots.items():
                    bbox = val[0]
                    bbox_scaled = [v * scale for v in bbox]
                    is_hit = hit(mask, bbox_scaled)
                    for name in names:
                        buckets[algo][name]["total"] += 1
                        buckets[algo][name]["hit"] += int(is_hit)
                        if is_anom:
                            buckets[algo][name]["total_anom"] += 1
                            buckets[algo][name]["hit_anom"] += int(is_hit)

        prev_gray = gray_blur
        idx += 1
    cap.release()
    elapsed = time.time() - t0

    return {
        "n_frames": idx,
        "n_anomalous_frames": int(labels.sum()),
        "elapsed_sec": round(elapsed, 1),
        "fps": round(idx / elapsed, 1) if elapsed > 0 else None,
        "buckets": buckets,
    }


def fmt(b):
    rec = b["hit"] / b["total"] if b["total"] else float("nan")
    rec_a = b["hit_anom"] / b["total_anom"] if b["total_anom"] else float("nan")
    flag = b["frames_flagged"] / b["frames_total"] if b["frames_total"] else float("nan")
    return (f"actor-recall={rec:.4f} ({b['hit']}/{b['total']})  "
            f"anomaly-frame-recall={rec_a:.4f} ({b['hit_anom']}/{b['total_anom']})  "
            f"frames-flagged={flag:.4f} ({b['frames_flagged']}/{b['frames_total']})")


def print_summary(results):
    agg = new_algo_buckets()
    n_clips_ok, n_clips_err = 0, 0
    for clip, r in results.items():
        if "error" in r:
            n_clips_err += 1
            continue
        n_clips_ok += 1
        for algo in ALGOS:
            for name in ["single", "multi", "overall"]:
                for k in agg[algo][name]:
                    agg[algo][name][k] += r["buckets"][algo][name][k]

    print("\n" + "=" * 90)
    print(f"FULL-DATASET SUMMARY  ({n_clips_ok} clips OK, {n_clips_err} errored)")
    print("=" * 90)
    for algo in ALGOS:
        print(f"\n--- {algo} ---")
        print("  OVERALL      :", fmt(agg[algo]["overall"]))
        print("  SINGLE-PERSON:", fmt(agg[algo]["single"]), " (exactly 1 actor in frame)")
        print("  MULTI-PERSON :", fmt(agg[algo]["multi"]), f" (>= {MULTI_PERSON_CUTOFF} actors in frame)")

    with open(SUMMARY_JSON, "w") as f:
        json.dump({"n_clips_ok": n_clips_ok, "n_clips_err": n_clips_err, "aggregate": agg}, f, indent=2)
    print(f"\nPer-clip results: {OUT_JSON}")
    print(f"Summary:          {SUMMARY_JSON}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="only process the first N (new) clips")
    ap.add_argument("--clip", type=str, default=None, help="only process this one clip (basename, no extension)")
    args = ap.parse_args()

    if args.clip:
        clips = [args.clip]
    else:
        clips = discover_clips()
    print(f"Found {len(clips)} clip(s) with matching video + annotation + label files.\n")

    results = load_results()
    done = set(results.keys())
    todo = [c for c in clips if c not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(done)} already done, {len(todo)} to process this run.\n")

    run_t0 = time.time()
    for i, clip in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}] {clip} ...", flush=True)
        try:
            r = eval_clip(clip)
        except Exception as e:
            print(f"  ERROR on {clip}: {e}")
            r = {"error": str(e)}

        results[clip] = r
        save_results(results)

        if "error" not in r:
            b_fd = r["buckets"]["FrameDiff"]["overall"]
            b_mg = r["buckets"]["MOG2_clean"]["overall"]
            rec_fd = b_fd["hit"] / b_fd["total"] if b_fd["total"] else float("nan")
            rec_mg = b_mg["hit"] / b_mg["total"] if b_mg["total"] else float("nan")
            elapsed_total = time.time() - run_t0
            avg_per_clip = elapsed_total / i
            remaining = (len(todo) - i) * avg_per_clip
            print(f"  {r['n_frames']} frames, {r['fps']} fps  |  "
                  f"FrameDiff recall={rec_fd:.3f}  MOG2 recall={rec_mg:.3f}  |  "
                  f"ETA remaining: {remaining/60:.1f} min")
        else:
            print(f"  -> {r['error']}")

    print_summary(results)


if __name__ == "__main__":
    main()
