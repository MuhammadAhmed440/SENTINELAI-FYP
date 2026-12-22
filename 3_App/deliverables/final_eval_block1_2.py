"""
SENTINELAI -- FINAL full-dataset evaluation of Block 1 + Block 2 (one pass)
============================================================================
Runs on Ahmed's laptop (RTX 3060 Laptop GPU) over all 412 CHAD clips and
records, for EVERY frame, everything needed to answer the Block 1 and Block 2
questions from the same data -- so no conclusion depends on a separate run
with slightly different settings.

Per frame it records:
  Block 1 (pre-detection), several settings side by side:
    - Frame Differencing at 640px, thresholds 12/16/20/25/30/40 (25 = deployed)
    - Frame Differencing at 1280px, thresholds 16/20/25/30/40 (the working-
      resolution question raised by the audit)
    - MOG2 + cleanup at 640px (varThreshold 25, the fallback algorithm)
    The motion-pixel COUNT is stored (not just a yes/no flag), so the forwarding
    decision can be re-derived offline for any ratio threshold, and the
    periodic safety net can be applied offline for any k -- it is a pure
    function of the frame index.
    Per annotated actor it also stores the fraction of the actor's box that
    each setting's motion mask covers (the old "mask recall", now with the
    audit's fixes: annotation-space scaling and warm-up exclusion).
  Block 2 (person detection):
    - YOLOv8s on EVERY frame (the variant that meets the real-time peak-load
      requirement -- see block2 report), every person box with conf >= 0.10
    - YOLOv8n and YOLOv8l on every 5th frame, for an apples-to-apples accuracy
      comparison of the candidate variants on CHAD itself
    Boxes are stored raw; confidence and IoU thresholds are applied offline
    (verified: filtering conf>=0.10 output at 0.4 gives exactly the same boxes
    as running the model at conf=0.4, and batched calls give exactly the same
    boxes as single-frame calls).
  Ground truth: CHAD actor boxes, converted from the camera's ANNOTATION space
  into video pixels (fixes clip 4_008_0, whose video is 1920x1080 while its
  boxes are in camera 4's 1280x720 space), plus the per-frame anomaly label.

Everything is written per clip to deliverables/final_eval_raw/<clip>.npz.
final_analysis_block1_2.py turns those files into every number in the
reports; it can be re-run anywhere without touching the videos again.

The pass is pipelined: decoding + FrameDiff@640, FrameDiff@1280, MOG2 and the
GPU work each run in their own thread, so the CPU-side work overlaps with the
GPU instead of queueing behind it. (OpenCV and PyTorch release Python's GIL
inside their heavy calls, so the threads genuinely run in parallel.)

Resumable: a clip is skipped if its .npz already exists. Safe to Ctrl+C.

Usage (normally called by run_final_block1_2.py):
    python deliverables/final_eval_block1_2.py
    python deliverables/final_eval_block1_2.py --clips 1_066_1 4_070_0
    python deliverables/final_eval_block1_2.py --limit 3
"""
import argparse
import json
import os
import pickle
import queue
import sys
import threading
import time
import traceback

import cv2
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(SCRIPT_DIR)
VIDEO_DIR = os.path.join(BASE, "CHAD_Videos")
ANNOT_DIR = os.path.join(BASE, "CHAD_Meta", "annotations")
LABEL_DIR = os.path.join(BASE, "CHAD_Meta", "anomaly_labels")
RAW_DIR = os.path.join(SCRIPT_DIR, "final_eval_raw")
sys.path.insert(0, SCRIPT_DIR)

SCHEMA = 1

# ---- Block 1 settings (must match predetection_*_final.py exactly) ----------
W640, W1280 = 640, 1280
FD640_THRESHOLDS = [12, 16, 20, 25, 30, 40]
FD1280_THRESHOLDS = [16, 20, 25, 30, 40]
COVERAGE_FD_THRESH = 25                 # deployed FrameDiff threshold
MOG2_HISTORY, MOG2_VARTHRESHOLD = 120, 25
KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
COVERAGE_SETTINGS = ["FD640@25", "FD1280@25", "MOG2@25"]

# ---- Block 2 settings -------------------------------------------------------
VARIANTS_EVERY_FRAME = ["s"]
VARIANTS_SUBSAMPLED = ["n", "l"]
SUBSAMPLE_EVERY = 5
DET_CONF_FLOOR = 0.10
BATCH = 8

# CHAD annotation coordinate space per camera (camera 4 is 1280x720 -- including
# clip 4_008_0, whose VIDEO was encoded at 1920x1080).
ANNOT_WIDTH = {"1": 1920, "2": 1920, "3": 1920, "4": 1280}

QUEUE_SIZE = 32
_SENTINEL = object()


def resized_dims(w, h, target_w):
    # Identical expression to PreDetector._resize() in predetection_*_final.py
    scale = target_w / w
    return target_w, int(h * scale)


def box_coverage(mask_region_fn, box, sx, sy, work_w, work_h):
    """Fraction of the (scaled) box's pixels that are set in the mask."""
    x0 = max(0, int(round(box[0] * sx)))
    y0 = max(0, int(round(box[1] * sy)))
    x1 = min(work_w, int(round(box[2] * sx)))
    y1 = min(work_h, int(round(box[3] * sy)))
    if x1 <= x0 or y1 <= y0:
        return 0.0
    region = mask_region_fn(y0, y1, x0, x1)
    return float(np.count_nonzero(region)) / float(region.size)


def _put(q, item, stop):
    while not stop.is_set():
        try:
            q.put(item, timeout=0.5)
            return True
        except queue.Full:
            continue
    return False


def _get(q, stop):
    while True:
        try:
            return q.get(timeout=0.5)
        except queue.Empty:
            if stop.is_set():
                return None


def load_ground_truth(clip, video_w):
    annots = pickle.load(open(os.path.join(ANNOT_DIR, clip + ".pkl"), "rb"))
    scale = video_w / ANNOT_WIDTH[clip.split("_")[0]]
    rows = []
    for f, actors in annots.items():
        for aid, val in actors.items():
            x, y, w, h = [float(v) for v in np.asarray(val[0]).reshape(-1)[:4]]
            rows.append((int(f), int(aid), x * scale, y * scale, (x + w) * scale, (y + h) * scale))
    rows.sort(key=lambda r: (r[0], r[1]))
    if rows:
        arr = np.array(rows, dtype=np.float64)
        gt_frame = arr[:, 0].astype(np.int32)
        gt_actor = arr[:, 1].astype(np.int32)
        gt_box = arr[:, 2:6].astype(np.float32)
    else:
        gt_frame = np.zeros(0, np.int32)
        gt_actor = np.zeros(0, np.int32)
        gt_box = np.zeros((0, 4), np.float32)
    by_frame = {}
    for i, f in enumerate(gt_frame.tolist()):
        by_frame.setdefault(f, []).append(i)
    return gt_frame, gt_actor, gt_box, by_frame, scale


def process_clip(clip, detectors, max_frames=None):
    t0 = time.time()
    cap = cv2.VideoCapture(os.path.join(VIDEO_DIR, clip + ".mp4"))
    if not cap.isOpened():
        raise RuntimeError("could not open video")
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = float(cap.get(cv2.CAP_PROP_FPS))
    frame_count_prop = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    gt_frame, gt_actor, gt_box, gt_by_frame, gt_scale = load_ground_truth(clip, W)
    labels_full = np.load(os.path.join(LABEL_DIR, clip + ".npy")).reshape(-1)
    n_gt = len(gt_frame)
    gt_cov = np.zeros((n_gt, len(COVERAGE_SETTINGS)), np.float32)

    w640, h640 = resized_dims(W, H, W640)
    w1280, h1280 = resized_dims(W, H, W1280)

    stop = threading.Event()
    errors = []
    q_fd1280 = queue.Queue(QUEUE_SIZE)
    q_mog = queue.Queue(QUEUE_SIZE)
    q_gpu = queue.Queue(QUEUE_SIZE)
    out = {}

    # -- thread 1: decode + FrameDiff@640 -------------------------------------
    def reader():
        try:
            prev = None
            counts = []
            idx = 0
            sx, sy = w640 / W, h640 / H
            while not stop.is_set():
                if max_frames is not None and idx >= max_frames:
                    break
                ok, frame = cap.read()
                if not ok:
                    break
                if frame.shape[1] != W or frame.shape[0] != H:
                    raise RuntimeError(f"frame {idx} size {frame.shape} != header {W}x{H}")
                small = cv2.resize(frame, (w640, h640))
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                blur = cv2.GaussianBlur(gray, (5, 5), 0)
                if prev is None:
                    counts.append([0] * len(FD640_THRESHOLDS))
                    for gi in gt_by_frame.get(idx, ()):
                        gt_cov[gi, 0] = 0.0
                else:
                    diff = cv2.absdiff(blur, prev)
                    counts.append([int(np.count_nonzero(diff > t)) for t in FD640_THRESHOLDS])
                    for gi in gt_by_frame.get(idx, ()):
                        gt_cov[gi, 0] = box_coverage(
                            lambda a, b, c, d: diff[a:b, c:d] > COVERAGE_FD_THRESH,
                            gt_box[gi], sx, sy, w640, h640)
                prev = blur
                item = (idx, frame, small)
                for q in (q_fd1280, q_mog, q_gpu):
                    if not _put(q, item, stop):
                        return
                idx += 1
            out["fd640_count"] = np.array(counts, np.uint32).reshape(-1, len(FD640_THRESHOLDS))
            out["n_read"] = idx
        except Exception:
            errors.append("reader:\n" + traceback.format_exc())
            stop.set()
        finally:
            for q in (q_fd1280, q_mog, q_gpu):
                _put(q, _SENTINEL, stop)

    # -- thread 2: FrameDiff@1280 ----------------------------------------------
    def fd1280_worker():
        try:
            prev = None
            counts = []
            sx, sy = w1280 / W, h1280 / H
            while True:
                item = _get(q_fd1280, stop)
                if item is None or item is _SENTINEL:
                    break
                idx, frame, _ = item
                big = cv2.resize(frame, (w1280, h1280))
                gray = cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)
                blur = cv2.GaussianBlur(gray, (5, 5), 0)
                if prev is None:
                    counts.append([0] * len(FD1280_THRESHOLDS))
                    for gi in gt_by_frame.get(idx, ()):
                        gt_cov[gi, 1] = 0.0
                else:
                    diff = cv2.absdiff(blur, prev)
                    counts.append([int(np.count_nonzero(diff > t)) for t in FD1280_THRESHOLDS])
                    for gi in gt_by_frame.get(idx, ()):
                        gt_cov[gi, 1] = box_coverage(
                            lambda a, b, c, d: diff[a:b, c:d] > COVERAGE_FD_THRESH,
                            gt_box[gi], sx, sy, w1280, h1280)
                prev = blur
            out["fd1280_count"] = np.array(counts, np.uint32).reshape(-1, len(FD1280_THRESHOLDS))
        except Exception:
            errors.append("fd1280:\n" + traceback.format_exc())
            stop.set()

    # -- thread 3: MOG2 + cleanup @640 -----------------------------------------
    def mog2_worker():
        try:
            sub = cv2.createBackgroundSubtractorMOG2(
                history=MOG2_HISTORY, varThreshold=MOG2_VARTHRESHOLD, detectShadows=True)
            counts = []
            sx, sy = w640 / W, h640 / H
            while True:
                item = _get(q_mog, stop)
                if item is None or item is _SENTINEL:
                    break
                idx, _, small = item
                raw = sub.apply(small)
                fg = (raw == 255).astype(np.uint8) * 255
                clean = cv2.morphologyEx(fg, cv2.MORPH_OPEN, KERNEL, iterations=1)
                clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, KERNEL, iterations=2)
                counts.append(int(np.count_nonzero(clean)))
                for gi in gt_by_frame.get(idx, ()):
                    gt_cov[gi, 2] = box_coverage(
                        lambda a, b, c, d: clean[a:b, c:d],
                        gt_box[gi], sx, sy, w640, h640)
            out["mog_count"] = np.array(counts, np.uint32)
        except Exception:
            errors.append("mog2:\n" + traceback.format_exc())
            stop.set()

    threads = [threading.Thread(target=fn, daemon=True)
               for fn in (reader, fd1280_worker, mog2_worker)]
    for th in threads:
        th.start()

    # -- main thread: GPU (Block 2) --------------------------------------------
    dets = {v: {"frame": [], "box": [], "conf": []} for v in VARIANTS_EVERY_FRAME + VARIANTS_SUBSAMPLED}
    n_gpu_frames = 0
    batch = []       # every frame -> VARIANTS_EVERY_FRAME
    sub_batch = []   # every SUBSAMPLE_EVERY-th frame -> VARIANTS_SUBSAMPLED (kept separate so
                     # those models also get full batches instead of 1-2 frame calls)

    def run(variants, items):
        idxs = [i for i, _ in items]
        frames = [f for _, f in items]
        for v in variants:
            for i, (b, c) in zip(idxs, detectors[v].predict_arrays(frames)):
                if len(c):
                    dets[v]["frame"].append(np.full(len(c), i, np.int32))
                    dets[v]["box"].append(b)
                    dets[v]["conf"].append(c)

    def flush(final=False):
        nonlocal n_gpu_frames
        if batch and (final or len(batch) >= BATCH):
            run(VARIANTS_EVERY_FRAME, batch)
            n_gpu_frames += len(batch)
            batch.clear()
        if sub_batch and (final or len(sub_batch) >= BATCH):
            run(VARIANTS_SUBSAMPLED, sub_batch)
            sub_batch.clear()

    try:
        while True:
            item = _get(q_gpu, stop)
            if item is None or item is _SENTINEL:
                break
            idx, frame, _ = item
            batch.append((idx, frame))
            if idx % SUBSAMPLE_EVERY == 0:
                sub_batch.append((idx, frame))
            flush()
        if not stop.is_set():
            flush(final=True)
    except BaseException:
        stop.set()
        for th in threads:
            th.join(timeout=10)
        cap.release()
        raise
    for th in threads:
        th.join(timeout=120)
    cap.release()
    if any(th.is_alive() for th in threads):
        errors.append("a worker thread did not finish")
    if errors:
        raise RuntimeError("\n".join(errors))

    n_read = out["n_read"]
    for key, arr in (("fd640_count", out["fd640_count"]), ("fd1280_count", out["fd1280_count"]),
                     ("mog_count", out["mog_count"])):
        if len(arr) != n_read:
            raise RuntimeError(f"{key} has {len(arr)} rows but {n_read} frames were read")
    if n_gpu_frames != n_read:
        raise RuntimeError(f"GPU processed {n_gpu_frames} frames but {n_read} were read")

    # Keep ground truth only for frames that exist in the video (truncated clips)
    keep = gt_frame < n_read
    n_gt_beyond = int((~keep).sum())
    labels = np.zeros(n_read, np.uint8)
    m = min(n_read, len(labels_full))
    labels[:m] = labels_full[:m].astype(np.uint8)
    n_gt_beyond_anom = int(sum(1 for f in gt_frame[~keep].tolist()
                               if f < len(labels_full) and labels_full[f] == 1))

    elapsed = time.time() - t0
    arrays = {
        "fd640_count": out["fd640_count"],
        "fd1280_count": out["fd1280_count"],
        "mog_count": out["mog_count"],
        "labels": labels,
        "gt_frame": gt_frame[keep],
        "gt_actor": gt_actor[keep],
        "gt_box": gt_box[keep],
        "gt_cov": gt_cov[keep].astype(np.float16),
    }
    for v, d in dets.items():
        arrays[f"det_{v}_frame"] = (np.concatenate(d["frame"]) if d["frame"] else np.zeros(0, np.int32))
        arrays[f"det_{v}_box"] = (np.concatenate(d["box"]) if d["box"] else np.zeros((0, 4), np.float32))
        arrays[f"det_{v}_conf"] = (np.concatenate(d["conf"]) if d["conf"] else np.zeros(0, np.float32)).astype(np.float16)

    meta = {
        "schema": SCHEMA, "clip": clip,
        "video_w": W, "video_h": H, "src_fps": src_fps, "frame_count_prop": frame_count_prop,
        "n_read": n_read, "n_labels": int(len(labels_full)),
        "gt_scale": gt_scale, "n_gt_total": int(n_gt), "n_gt_beyond_video": n_gt_beyond,
        "n_gt_beyond_video_anomalous": n_gt_beyond_anom,
        "work640": [w640, h640], "work1280": [w1280, h1280],
        "fd640_thresholds": FD640_THRESHOLDS, "fd1280_thresholds": FD1280_THRESHOLDS,
        "coverage_settings": COVERAGE_SETTINGS, "coverage_fd_thresh": COVERAGE_FD_THRESH,
        "mog2": {"history": MOG2_HISTORY, "varThreshold": MOG2_VARTHRESHOLD},
        "variants_every_frame": VARIANTS_EVERY_FRAME, "variants_subsampled": VARIANTS_SUBSAMPLED,
        "subsample_every": SUBSAMPLE_EVERY, "det_conf_floor": DET_CONF_FLOOR, "batch": BATCH,
        "elapsed_sec": round(elapsed, 1), "fps": round(n_read / max(elapsed, 1e-9), 1),
        "truncated_by_max_frames": max_frames is not None,
    }
    return meta, arrays


def save_npz(path, meta, arrays):
    tmp = path[:-4] + ".tmp.npz"
    np.savez_compressed(tmp, meta=np.array(json.dumps(meta)), **arrays)
    os.replace(tmp, path)


def clip_done(path):
    if not os.path.exists(path):
        return False
    try:
        with np.load(path) as d:
            return json.loads(str(d["meta"]))["schema"] == SCHEMA
    except Exception:
        return False


def environment_info(device_name):
    import torch
    import ultralytics
    return {"device": device_name, "torch": torch.__version__, "ultralytics": ultralytics.__version__,
            "opencv": cv2.__version__, "numpy": np.__version__, "python": sys.version.split()[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="+", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-frames", type=int, default=None, help="testing only")
    ap.add_argument("--allow-cpu", action="store_true", help="testing only")
    ap.add_argument("--log", default=None)
    args = ap.parse_args()

    import torch
    from block2_persondetector import PersonDetector

    if not torch.cuda.is_available() and not args.allow_cpu:
        raise SystemExit("CUDA GPU not available to PyTorch -- this run would take days on CPU. "
                         "Fix the CUDA build of torch first (see run_final_block1_2.py output).")
    device = 0 if torch.cuda.is_available() else "cpu"
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    def log(msg):
        print(msg, flush=True)
        if args.log:
            with open(args.log, "a", encoding="utf-8") as f:
                f.write(msg + "\n")

    os.makedirs(RAW_DIR, exist_ok=True)
    clips = args.clips or sorted(os.path.splitext(f)[0] for f in os.listdir(VIDEO_DIR) if f.endswith(".mp4"))
    if args.limit:
        clips = clips[:args.limit]
    todo = [c for c in clips if not clip_done(os.path.join(RAW_DIR, c + ".npz"))]
    log(f"[final_eval] {len(clips)} clips selected, {len(clips) - len(todo)} already done, {len(todo)} to process")
    log(f"[final_eval] environment: {json.dumps(environment_info(device_name))}")
    if not todo:
        return

    detectors = {v: PersonDetector(f"yolov8{v}.pt", conf_threshold=DET_CONF_FLOOR, device=device)
                 for v in VARIANTS_EVERY_FRAME + VARIANTS_SUBSAMPLED}

    # Frame totals for an honest ETA
    remaining = {}
    for c in todo:
        cap = cv2.VideoCapture(os.path.join(VIDEO_DIR, c + ".mp4"))
        remaining[c] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 0
        cap.release()
    if args.max_frames:
        remaining = {c: min(n, args.max_frames) for c, n in remaining.items()}
    total_left = sum(remaining.values())
    done_frames, done_time = 0, 0.0

    for i, clip in enumerate(todo, 1):
        path = os.path.join(RAW_DIR, clip + ".npz")
        err_path = os.path.join(RAW_DIR, clip + ".error.txt")
        try:
            meta, arrays = process_clip(clip, detectors, args.max_frames)
            meta["environment"] = environment_info(device_name)
            save_npz(path, meta, arrays)
            if os.path.exists(err_path):
                os.remove(err_path)
            done_frames += meta["n_read"]
            done_time += meta["elapsed_sec"]
            total_left -= remaining[clip]
            rate = done_frames / max(done_time, 1e-9)
            eta_h = total_left / max(rate, 1e-9) / 3600
            log(f"[{i}/{len(todo)}] {clip}: {meta['n_read']} frames in {meta['elapsed_sec']}s "
                f"({meta['fps']} fps) | running avg {rate:.1f} fps | ETA {eta_h:.1f} h")
        except KeyboardInterrupt:
            log(f"[final_eval] interrupted during {clip} -- completed clips are saved; re-run to resume")
            raise
        except Exception as e:
            with open(err_path, "w", encoding="utf-8") as f:
                f.write(traceback.format_exc())
            total_left -= remaining[clip]
            last = (str(e).strip().splitlines() or [type(e).__name__])[-1]
            log(f"[{i}/{len(todo)}] {clip}: ERROR {type(e).__name__}: {last} "
                f"(full details in final_eval_raw/{clip}.error.txt; it will be retried on the next run)")

    log("[final_eval] pass complete")


if __name__ == "__main__":
    main()
