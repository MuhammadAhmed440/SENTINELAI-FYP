"""
SENTINELAI - Block 1 + Block 2 combined pipeline - ground-truth evaluation
=============================================================================
Measures the REAL end-to-end recall of the pipeline AS IT WILL ACTUALLY RUN:
Block 1 (Frame Differencing + k=30 safety net) decides which frames get
forwarded; Block 2 (YOLOv8l) detects persons only in those forwarded frames;
this script checks those detections against CHAD's own ground-truth actor
boxes using IoU.

Why this is a different (better) metric than Block 1's own eval:
  full_dataset_eval.py / full_dataset_eval_safetynet.py measured whether
  Block 1's MOTION MASK overlapped a ground-truth actor box by even one
  pixel -- a deliberately lenient bar, and one that never checked whether
  Block 2 would actually have found and localized the person. This script
  runs the real Block 2 model and uses IoU (the standard object-detection
  overlap metric), so it answers the actual question that matters for the
  FYP: "of every ground-truth actor-frame in CHAD, what fraction does the
  DEPLOYED pipeline (Block 1 forwarding decision + Block 2 detection)
  successfully detect and localize?"

A ground-truth actor in a given frame counts as "missed" in two distinct
ways, both tracked separately so the report doesn't conflate them:
  (a) Block 1 didn't forward the frame at all (has_motion=False) -- Block 2
      never got a chance to see it.
  (b) Block 1 forwarded the frame, but Block 2's detections didn't overlap
      the actor's box at >= the IoU threshold -- Block 2 missed it despite
      getting the frame.
Two IoU thresholds are reported (0.3, a looser "roughly found them" bar
appropriate for a tracker that just needs a starting point, and 0.5, the
standard COCO-style "correctly localized" bar) rather than picking one,
since which is "the" right bar is a judgment call worth showing both sides
of, not deciding unilaterally.

Detections with no matching ground-truth box at all count as false
positives (also reported per threshold) -- something Block 1's mask-based
method had no way to measure, since a motion mask doesn't have a notion of
"an extra detection".

Runtime note: with yolov8l at ~49fps (sequential) on the actual laptop GPU,
and Block 1 forwarding ~31% of ~1.15M total dataset frames (~355k frames),
a full 412-clip run is roughly 355000/49 =~ 7250s =~ 2 hours. Sanity-check
with --limit 5 first, same as Block 1's full-dataset run.

Usage:
    python block1_2_pipeline_eval.py --limit 5          # sanity check
    python block1_2_pipeline_eval.py                    # full 412-clip run
    python block1_2_pipeline_eval.py --clip 4_070_0      # one clip
"""
import argparse
import glob
import json
import os
import pickle
import time

import cv2

from predetection_framediff_final import PreDetector as FrameDiffDetector
from block2_persondetector import PersonDetector

SCHEMA_VERSION = 1
IOU_THRESHOLDS = [0.3, 0.5]


def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    inter = max(0.0, xB - xA) * max(0.0, yB - yA)
    areaA = max(0.0, boxA[2] - boxA[0]) * max(0.0, boxA[3] - boxA[1])
    areaB = max(0.0, boxB[2] - boxB[0]) * max(0.0, boxB[3] - boxB[1])
    union = areaA + areaB - inter
    return inter / union if union > 0 else 0.0


def eval_clip(clip, k, person_detector, video_dir, ann_dir):
    ann_path = os.path.join(ann_dir, f"{clip}.pkl")
    with open(ann_path, "rb") as f:
        annotations = pickle.load(f)

    predetector = FrameDiffDetector(safety_net_k=k)
    cap = cv2.VideoCapture(os.path.join(video_dir, f"{clip}.mp4"))

    n_frames = 0
    n_frames_flagged = 0
    gt_total = 0
    gt_hit = {str(thr): 0 for thr in IOU_THRESHOLDS}
    n_dets_total = 0
    n_dets_false_positive = {str(thr): 0 for thr in IOU_THRESHOLDS}

    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        n_frames += 1
        _, has_motion = predetector.process(frame)

        frame_ann = annotations.get(idx, {})
        gt_boxes = [(b[0], b[1], b[0] + b[2], b[1] + b[3]) for (b, kp) in frame_ann.values()]
        gt_total += len(gt_boxes)

        if has_motion:
            n_frames_flagged += 1
            dets = person_detector.detect(frame)
            n_dets_total += len(dets)

            iou_mat = [[iou(d[:4], g) for g in gt_boxes] for d in dets]
            for thr in IOU_THRESHOLDS:
                for gi in range(len(gt_boxes)):
                    if any(iou_mat[di][gi] >= thr for di in range(len(dets))):
                        gt_hit[str(thr)] += 1
                for di in range(len(dets)):
                    if not any(iou_mat[di][gi] >= thr for gi in range(len(gt_boxes))):
                        n_dets_false_positive[str(thr)] += 1
        # else: frame not forwarded at all -- any gt_boxes here contribute
        # to gt_total but not to gt_hit (a Block-1-side miss, not Block 2's)

        idx += 1

    cap.release()
    return {
        "n_frames": n_frames,
        "n_frames_flagged": n_frames_flagged,
        "gt_actor_frames_total": gt_total,
        "gt_actor_frames_hit": gt_hit,
        "n_detections_total": n_dets_total,
        "n_detections_false_positive": n_dets_false_positive,
    }


def load_results(path):
    if not os.path.exists(path):
        return {"_schema": SCHEMA_VERSION, "clips": {}}
    with open(path) as f:
        data = json.load(f)
    if data.get("_schema") != SCHEMA_VERSION:
        backup = path + ".bak"
        os.replace(path, backup)
        print(f"Schema mismatch -- backed up old results to {backup}, starting fresh.")
        return {"_schema": SCHEMA_VERSION, "clips": {}}
    return data


def save_results(data, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video-dir", default="CHAD_Videos")
    ap.add_argument("--ann-dir", default="CHAD_Meta/annotations")
    ap.add_argument("--k", type=int, default=30)
    ap.add_argument("--weights", default="yolov8l.pt")
    ap.add_argument("--conf-threshold", type=float, default=0.4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--clip", default=None, help="Run a single clip by name (no .mp4)")
    ap.add_argument("--out", default="block1_2_pipeline_results.json")
    args = ap.parse_args()

    if args.clip:
        clips = [args.clip]
    else:
        clips = sorted(os.path.splitext(os.path.basename(p))[0]
                        for p in glob.glob(os.path.join(args.video_dir, "*.mp4")))
        if args.limit:
            clips = clips[:args.limit]

    results = load_results(args.out)
    done = set(results["clips"].keys())
    todo = [c for c in clips if c not in done]
    print(f"{len(done)} already done, {len(todo)} to process.")

    person_detector = PersonDetector(weights=args.weights, conf_threshold=args.conf_threshold)
    print(f"PersonDetector device: {person_detector.device}")

    for i, clip in enumerate(todo):
        t0 = time.time()
        try:
            r = eval_clip(clip, args.k, person_detector, args.video_dir, args.ann_dir)
            r["error"] = None
        except Exception as e:
            r = {"error": str(e)}
        r["elapsed_sec"] = round(time.time() - t0, 1)
        results["clips"][clip] = r
        save_results(results, args.out)

        status = "OK" if r.get("error") is None else f"ERROR: {r['error']}"
        print(f"[{i+1}/{len(todo)}] {clip}: {status} ({r['elapsed_sec']}s)")

    # aggregate
    ok_clips = {c: v for c, v in results["clips"].items() if v.get("error") is None}
    err_clips = [c for c, v in results["clips"].items() if v.get("error") is not None]

    agg = {
        "n_frames": 0, "n_frames_flagged": 0, "gt_total": 0,
        "gt_hit": {thr: 0 for thr in IOU_THRESHOLDS},
        "n_dets_total": 0,
        "n_dets_fp": {thr: 0 for thr in IOU_THRESHOLDS},
    }
    for v in ok_clips.values():
        agg["n_frames"] += v["n_frames"]
        agg["n_frames_flagged"] += v["n_frames_flagged"]
        agg["gt_total"] += v["gt_actor_frames_total"]
        agg["n_dets_total"] += v["n_detections_total"]
        for thr in IOU_THRESHOLDS:
            agg["gt_hit"][str(thr)] = agg["gt_hit"].get(str(thr), 0) + v["gt_actor_frames_hit"][str(thr)]
            agg["n_dets_fp"][str(thr)] = agg["n_dets_fp"].get(str(thr), 0) + v["n_detections_false_positive"][str(thr)]

    print("\n" + "=" * 90)
    print(f"BLOCK 1 + BLOCK 2 PIPELINE SUMMARY  ({len(ok_clips)} clips OK, {len(err_clips)} errored)")
    print("=" * 90)
    if err_clips:
        print("Errored clips:", err_clips)
    print(f"Frames forwarded by Block 1: {agg['n_frames_flagged']}/{agg['n_frames']} "
          f"({100*agg['n_frames_flagged']/max(agg['n_frames'],1):.2f}%)")
    print(f"Ground-truth actor-frames total: {agg['gt_total']}")
    for thr in IOU_THRESHOLDS:
        hit = agg["gt_hit"][str(thr)]
        fp = agg["n_dets_fp"][str(thr)]
        print(f"  IoU>={thr}: end-to-end recall {hit}/{agg['gt_total']} "
              f"({100*hit/max(agg['gt_total'],1):.2f}%)  |  "
              f"false positives {fp}/{agg['n_dets_total']} detections "
              f"({100*fp/max(agg['n_dets_total'],1):.2f}%)")

    with open(args.out.replace(".json", "_summary.json"), "w") as f:
        json.dump({"k": args.k, "weights": args.weights,
                    "n_clips_ok": len(ok_clips), "n_clips_err": len(err_clips),
                    "aggregate": agg}, f, indent=2)


if __name__ == "__main__":
    main()
