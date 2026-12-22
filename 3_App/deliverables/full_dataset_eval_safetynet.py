"""
SENTINELAI -- Block 1 Full-Dataset SAFETY-NET Validation (MOG2 vs Frame Diff)
================================================================================
Follow-up to full_dataset_eval.py, which established the core recall numbers
across all 412 CHAD clips. This script validates the safety-net fix added to
predetection_framediff_final.py / predetection_mog2_final.py (see those files'
docstrings): a periodic override that forces has_motion=True at least once
every `SAFETY_NET_K` frames, to bound how long a continuously-present but
near-static actor (e.g. someone seated) can go completely undetected.

On the single worst clip found in the first full run (4_070_0, an outdoor
cafe scene), the blackout -- longest unbroken run of frames where an actor
is present but never flagged by the algorithm -- was:
    FrameDiff : 1,672 frames (55.7s @30fps) with no safety net -> 29 frames (0.97s) with k=30
    MOG2      :   318 frames (10.6s)        with no safety net -> 29 frames (0.97s) with k=30
This script re-runs that measurement across ALL 412 clips (not just the one
worst case) to confirm the bound actually holds dataset-wide, and reports
how much it costs in extra frames forwarded downstream.

NOTE ON RECALL: the safety net does NOT change actor-recall (the mask
content itself is identical -- only the has_motion forwarding decision
changes), so this script does not need to redo the actor-vs-bbox overlap
comparison from full_dataset_eval.py; those numbers already stand. What's
new here is purely the blackout-duration and frames-forwarded metrics.

Writes to SEPARATE output files from full_dataset_eval.py (full_dataset_
safetynet_results.json / _summary.json) so the original recall results are
left untouched for comparison.

Usage:
    python deliverables\\full_dataset_eval_safetynet.py            # full run, all clips
    python deliverables\\full_dataset_eval_safetynet.py --limit 5   # quick sanity check
    python deliverables\\full_dataset_eval_safetynet.py --clip 4_070_0   # one named clip
    python deliverables\\full_dataset_eval_safetynet.py --k 15      # try a different safety-net interval

Resumable exactly like full_dataset_eval.py: writes results after every
clip, skips clips already done on restart, safe to Ctrl+C and resume.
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
OUT_JSON = os.path.join(SCRIPT_DIR, "full_dataset_safetynet_results.json")
SUMMARY_JSON = os.path.join(SCRIPT_DIR, "full_dataset_safetynet_summary.json")

SCHEMA_VERSION = 1
RESIZE_WIDTH = 640
THRESH = 25
MIN_MOTION_RATIO = 0.001
DEFAULT_SAFETY_NET_K = 30
ALGOS = ["FrameDiff", "MOG2_clean"]
KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def mog2_clean_mask(sub, frame_bgr):
    mask = sub.apply(frame_bgr)
    fg = (mask == 255).astype(np.uint8) * 255
    clean = cv2.morphologyEx(fg, cv2.MORPH_OPEN, KERNEL, iterations=1)
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, KERNEL, iterations=2)
    return clean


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
    if data.get("_schema") != SCHEMA_VERSION or data.get("_k") != CURRENT_K:
        bak = OUT_JSON + ".bak"
        print(f"Existing results file is from a different script version or a different --k -- "
              f"backing it up to {os.path.basename(bak)} and starting fresh.\n")
        os.replace(OUT_JSON, bak)
        return {}
    return data.get("clips", {})


def save_results(clips_dict):
    tmp = OUT_JSON + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"_schema": SCHEMA_VERSION, "_k": CURRENT_K, "clips": clips_dict}, f, indent=2)
    os.replace(tmp, OUT_JSON)


def eval_clip(clip, k):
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

    sub = cv2.createBackgroundSubtractorMOG2(history=120, varThreshold=25, detectShadows=True)
    prev_gray = None
    idx = 0
    t0 = time.time()

    # per-algo running state
    frames_flagged = {a: 0 for a in ALGOS}
    frames_flagged_no_safetynet = {a: 0 for a in ALGOS}
    cur_blackout = {a: 0 for a in ALGOS}
    max_blackout = {a: 0 for a in ALGOS}
    frames_total = 0
    frames_with_actor = 0
    n_anomalous_frames = int(labels.sum())

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        frame_small = cv2.resize(frame, (RESIZE_WIDTH, int(h * RESIZE_WIDTH / w)))
        gray = cv2.cvtColor(frame_small, cv2.COLOR_BGR2GRAY)
        gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)

        mog_mask = mog2_clean_mask(sub, frame_small)
        mog_has_raw = (mog_mask.mean() / 255.0) > MIN_MOTION_RATIO

        if prev_gray is not None:
            diff = cv2.absdiff(gray_blur, prev_gray)
            _, fd_mask = cv2.threshold(diff, THRESH, 255, cv2.THRESH_BINARY)
            fd_has_raw = (fd_mask.mean() / 255.0) > MIN_MOTION_RATIO
        else:
            fd_has_raw = False

        is_safety_net_frame = bool(k and idx % k == 0)
        has_raw = {"FrameDiff": fd_has_raw, "MOG2_clean": mog_has_raw}
        has_final = {a: (has_raw[a] or is_safety_net_frame) for a in ALGOS}

        n_actors = len(annots.get(idx, {}))
        present = n_actors > 0
        frames_total += 1
        if present:
            frames_with_actor += 1

        for a in ALGOS:
            frames_flagged[a] += int(has_final[a])
            frames_flagged_no_safetynet[a] += int(has_raw[a])
            if present and not has_final[a]:
                cur_blackout[a] += 1
                max_blackout[a] = max(max_blackout[a], cur_blackout[a])
            else:
                cur_blackout[a] = 0

        prev_gray = gray_blur
        idx += 1
    cap.release()
    elapsed = time.time() - t0

    return {
        "n_frames": idx,
        "n_anomalous_frames": n_anomalous_frames,
        "frames_with_actor": frames_with_actor,
        "elapsed_sec": round(elapsed, 1),
        "fps": round(idx / elapsed, 1) if elapsed > 0 else None,
        "frames_flagged": frames_flagged,
        "frames_flagged_no_safetynet": frames_flagged_no_safetynet,
        "max_blackout_frames": max_blackout,
    }


def print_summary(results, k):
    n_ok, n_err = 0, 0
    agg = {a: {"frames_flagged": 0, "frames_flagged_no_safetynet": 0, "frames_total": 0,
               "worst_blackout_frames": 0, "worst_blackout_clip": None} for a in ALGOS}
    for clip, r in results.items():
        if "error" in r:
            n_err += 1
            continue
        n_ok += 1
        for a in ALGOS:
            agg[a]["frames_flagged"] += r["frames_flagged"][a]
            agg[a]["frames_flagged_no_safetynet"] += r["frames_flagged_no_safetynet"][a]
            agg[a]["frames_total"] += r["n_frames"]
            if r["max_blackout_frames"][a] > agg[a]["worst_blackout_frames"]:
                agg[a]["worst_blackout_frames"] = r["max_blackout_frames"][a]
                agg[a]["worst_blackout_clip"] = clip

    print("\n" + "=" * 90)
    print(f"FULL-DATASET SAFETY-NET SUMMARY  (k={k})  ({n_ok} clips OK, {n_err} errored)")
    print("=" * 90)
    for a in ALGOS:
        b = agg[a]
        flag_pct = 100 * b["frames_flagged"] / b["frames_total"] if b["frames_total"] else float("nan")
        flag_pct_orig = 100 * b["frames_flagged_no_safetynet"] / b["frames_total"] if b["frames_total"] else float("nan")
        print(f"\n--- {a} ---")
        print(f"  Worst blackout across ALL clips: {b['worst_blackout_frames']} frames "
              f"(~{b['worst_blackout_frames']/30:.2f}s @30fps)  on clip {b['worst_blackout_clip']}")
        print(f"  Frames flagged (with safety net):    {flag_pct:.2f}%  ({b['frames_flagged']}/{b['frames_total']})")
        print(f"  Frames flagged (without, for compare): {flag_pct_orig:.2f}%  ({b['frames_flagged_no_safetynet']}/{b['frames_total']})")
        print(f"  Extra frames forwarded due to safety net: {flag_pct - flag_pct_orig:.2f} percentage points")

    with open(SUMMARY_JSON, "w") as f:
        json.dump({"k": k, "n_clips_ok": n_ok, "n_clips_err": n_err, "aggregate": agg}, f, indent=2)
    print(f"\nPer-clip results: {OUT_JSON}")
    print(f"Summary:          {SUMMARY_JSON}")


def main():
    global CURRENT_K
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="only process the first N (new) clips")
    ap.add_argument("--clip", type=str, default=None, help="only process this one clip (basename, no extension)")
    ap.add_argument("--k", type=int, default=DEFAULT_SAFETY_NET_K, help="safety-net interval in frames (default 30)")
    args = ap.parse_args()
    CURRENT_K = args.k

    if args.clip:
        clips = [args.clip]
    else:
        clips = discover_clips()
    print(f"Found {len(clips)} clip(s). Safety-net k={args.k}.\n")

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
            r = eval_clip(clip, args.k)
        except Exception as e:
            print(f"  ERROR on {clip}: {e}")
            r = {"error": str(e)}

        results[clip] = r
        save_results(results)

        if "error" not in r:
            elapsed_total = time.time() - run_t0
            remaining = (len(todo) - i) * (elapsed_total / i)
            fd_bk = r["max_blackout_frames"]["FrameDiff"]
            mg_bk = r["max_blackout_frames"]["MOG2_clean"]
            print(f"  {r['n_frames']} frames, {r['fps']} fps  |  "
                  f"blackout: FrameDiff={fd_bk}f MOG2={mg_bk}f  |  ETA remaining: {remaining/60:.1f} min")
        else:
            print(f"  -> {r['error']}")

    print_summary(results, args.k)


CURRENT_K = DEFAULT_SAFETY_NET_K

if __name__ == "__main__":
    main()
