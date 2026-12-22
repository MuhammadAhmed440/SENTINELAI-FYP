"""
Module 3 benchmark: tracking quality on many CHAD clips, not just the three
test clips, and a fair comparison of tracker settings (e.g. re-entry re-ID on/off).

Run from 2_My_Module_M1-M4_M12 (the first run takes ~20-30 min on the GPU,
later runs reuse the cache and take a minute or two):

    ..\\1_SENTINELAI_Full_Project\\3_App\\.venv\\Scripts\\python.exe -m sentinel_runtime.tools.eval_tracking_chad

1. Picks CHAD segments (SEG_FRAMES long) with the most different people, 10
   per camera, skipping clips the tests use and 4_008_0 (its boxes are in the
   wrong pixel space). Odd-ranked segments are the "dev" set used to choose
   settings; even-ranked ones are the "test" set the thesis numbers come from.
2. Stage 1 (GPU, cached in sentinel_runtime/data/eval_cache): YOLOv8l
   detections (conf >= 0.25) and DeepSORT appearance fingerprints per frame.
3. Stage 2 (CPU, fast): every tracker setting in CONFIGS on the cached
   detections, scored against CHAD's own person IDs.

Scores (CLEAR-MOT / identity measures, IoU >= 0.5 matching):
  IDF1      share of correctly identified detections (main tracking score)
  IDsw      times a real person's matched ID changed
  frag      average number of IDs a real person was split into (1 = ideal)
  MOTA      1 - (misses + false positives + IDsw) / real boxes
CHAD does not label bystanders, so their (correct) tracks count as false
positives: absolute MOTA/IDF1 are pessimistic; comparisons between settings
on the same detections are fair.
"""
import argparse
import json
import os
import pickle
import time
from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))       # sentinel_runtime
ROOT = os.path.dirname(HERE)                                              # 2_My_Module_M1-M4_M12
CHAD_ANN = os.path.join(ROOT, "CHAD_Meta", "annotations")
CHAD_VID = os.path.join(ROOT, "CHAD_Videos")
CACHE = os.path.join(HERE, "data", "eval_cache")
OUT = os.path.join(HERE, "docs", "tracking_benchmark.json")
SEG_FRAMES = 900          # 30 s at 30 fps: long enough for people to leave and come back
PER_CAMERA = 10
DET_FLOOR = 0.25
RUNTIME_CONF = 0.40       # the app's detection threshold
USED_BY_TESTS = {"2_002_0", "2_003_0", "4_008_0"}

CONFIGS = {
    "baseline (no re-entry)": {"reentry": False},
    "re-entry 0.05 (app default)": {"reentry": True, "reentry_max_distance": 0.05},
    "re-entry 0.10": {"reentry": True, "reentry_max_distance": 0.10},
    "re-entry 0.15": {"reentry": True, "reentry_max_distance": 0.15},
    "re-entry 0.20": {"reentry": True, "reentry_max_distance": 0.20},
    "re-entry 0.25": {"reentry": True, "reentry_max_distance": 0.25},
}


def test_clip_sources():
    used = set(USED_BY_TESTS)
    data = os.path.join(HERE, "tests", "data")
    for n in os.listdir(data):
        if n.endswith("_groundtruth.json"):
            used.add(json.load(open(os.path.join(data, n)))["source_clip"])
    return used


def pick_segments():
    used = test_clip_sources()
    by_cam = defaultdict(list)
    for name in sorted(os.listdir(CHAD_ANN)):
        clip = name[:-4]
        if clip in used:
            continue
        ann = pickle.load(open(os.path.join(CHAD_ANN, name), "rb"))
        if not ann:
            continue
        n = max(ann) + 1
        best = None
        for start in range(0, max(1, n - SEG_FRAMES + 1), 150):
            ids = set()
            boxes = 0
            for i in range(start, min(n, start + SEG_FRAMES)):
                ids.update(ann.get(i, {}).keys())
                boxes += len(ann.get(i, {}))
            score = (len(ids), boxes)
            if best is None or score > best[0]:
                best = (score, start)
        if best and best[0][0] >= 2:
            by_cam[clip.split("_")[0]].append({"clip": clip, "start": best[1], "people": best[0][0], "boxes": best[0][1]})
    segs = []
    for cam, lst in sorted(by_cam.items()):
        lst.sort(key=lambda s: (-s["people"], -s["boxes"]))
        for rank, s in enumerate(lst[:PER_CAMERA]):
            segs.append({**s, "split": "dev" if rank % 2 == 0 else "test"})
    return segs


def ground_truth(seg):
    ann = pickle.load(open(os.path.join(CHAD_ANN, seg["clip"] + ".pkl"), "rb"))
    gt = []
    for i in range(seg["start"], seg["start"] + SEG_FRAMES):
        gt.append([[b[0], b[1], b[0] + b[2], b[1] + b[3], pid] for pid, (b, _kp) in ann.get(i, {}).items()])
    return gt


def cache_segment(seg, detector, tracker_for_embeds):
    import cv2
    path = os.path.join(CACHE, f"{seg['clip']}_{seg['start']}.npz")
    if os.path.exists(path):
        return path
    cap = cv2.VideoCapture(os.path.join(CHAD_VID, seg["clip"] + ".mp4"))
    idx = 0
    while idx < seg["start"]:
        if not cap.grab():
            break
        idx += 1
    boxes, embeds, offsets = [], [], [0]
    for _ in range(SEG_FRAMES):
        ok, frame = cap.read()
        if not ok:
            break
        dets = detector.detect(frame)
        people = [{"box": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)], "conf": round(c, 3)}
                  for x1, y1, x2, y2, c in dets if x2 > x1 and y2 > y1]
        emb = tracker_for_embeds.embed(frame, people)
        for p, e in zip(people, emb):
            boxes.append(p["box"] + [p["conf"]])
            embeds.append(np.asarray(e, dtype=np.float16))
        offsets.append(len(boxes))
    cap.release()
    np.savez_compressed(path, boxes=np.array(boxes, np.float32).reshape(-1, 5),
                        embeds=np.array(embeds, np.float16).reshape(len(embeds), -1) if embeds else np.zeros((0, 1280), np.float16),
                        offsets=np.array(offsets, np.int64))
    return path


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match(dets, gts, thr=0.5):
    pairs = sorted(((iou(d, g), di, gi) for di, d in enumerate(dets) for gi, g in enumerate(gts)), reverse=True)
    ud, ug, out = set(), set(), []
    for v, di, gi in pairs:
        if v < thr:
            break
        if di not in ud and gi not in ug:
            ud.add(di)
            ug.add(gi)
            out.append((di, gi))
    return out


def run_tracker(cache_path, params, conf=RUNTIME_CONF):
    from sentinel_runtime.tracking import PersonTracker
    d = np.load(cache_path)
    boxes, embeds, offsets = d["boxes"], d["embeds"].astype(np.float32), d["offsets"]
    tr = PersonTracker(**params)
    frames = []
    for f in range(len(offsets) - 1):
        a, b = offsets[f], offsets[f + 1]
        keep = [k for k in range(a, b) if boxes[k, 4] >= conf]
        people = [{"box": boxes[k, :4].tolist(), "conf": float(boxes[k, 4])} for k in keep]
        tr.update(None, people, embeds=[embeds[k] for k in keep])
        frames.append(people)
    return frames, tr.reentries


def score(frames, gt):
    n_gt = n_pred = matched = idsw = 0
    pair = Counter()
    last = {}
    ids_per_gt = defaultdict(set)
    for people, gts in zip(frames, gt):
        n_gt += len(gts)
        n_pred += sum(1 for p in people if p.get("id"))
        for di, gi in match([p["box"] for p in people], [g[:4] for g in gts]):
            pid, gid = people[di].get("id"), gts[gi][4]
            if not pid:
                continue
            matched += 1
            pair[(gid, pid)] += 1
            ids_per_gt[gid].add(pid)
            if gid in last and last[gid] != pid:
                idsw += 1
            last[gid] = pid
    gids = sorted({g for g, _ in pair})
    pids = sorted({p for _, p in pair})
    m = np.zeros((len(gids), len(pids)))
    for (g, p), c in pair.items():
        m[gids.index(g), pids.index(p)] = c
    idtp = float(m[linear_sum_assignment(-m)].sum()) if m.size else 0.0
    return {"n_gt": n_gt, "n_pred": n_pred, "matched": matched, "idsw": idsw, "idtp": idtp,
            "fp": n_pred - matched, "fn": n_gt - matched,
            "frag_sum": sum(len(v) for v in ids_per_gt.values()), "gt_people": len(ids_per_gt)}


def combine(rows):
    t = {k: sum(r[k] for r in rows) for k in rows[0]}
    idf1 = 2 * t["idtp"] / max(1, t["n_gt"] + t["n_pred"])
    mota = 1 - (t["fn"] + t["fp"] + t["idsw"]) / max(1, t["n_gt"])
    return {"IDF1": round(idf1, 4), "MOTA": round(mota, 4), "IDsw": t["idsw"],
            "frag": round(t["frag_sum"] / max(1, t["gt_people"]), 3), "recall": round(t["matched"] / max(1, t["n_gt"]), 4),
            "segments": len(rows)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-cache", action="store_true", help="stage 1 only")
    ap.add_argument("--limit", type=int, default=None, help="use only the first N segments (quick check)")
    args = ap.parse_args()
    os.makedirs(CACHE, exist_ok=True)
    seg_file = os.path.join(CACHE, "segments.json")
    if os.path.exists(seg_file):
        segs = json.load(open(seg_file))
    else:
        print("Choosing CHAD segments (reads every annotation file once)...", flush=True)
        segs = pick_segments()
        json.dump(segs, open(seg_file, "w"), indent=1)
    if args.limit:
        segs = segs[:args.limit]
    print(f"{len(segs)} segments: {sum(s['split'] == 'dev' for s in segs)} dev, "
          f"{sum(s['split'] == 'test' for s in segs)} test", flush=True)

    todo = [s for s in segs if not os.path.exists(os.path.join(CACHE, f"{s['clip']}_{s['start']}.npz"))]
    if todo:
        from sentinel_runtime.tracking import PersonTracker
        from sentinel_runtime.video_pipeline import load_detector
        detector = load_detector(conf_threshold=DET_FLOOR)
        embedder = PersonTracker()
        for k, s in enumerate(todo):
            t0 = time.time()
            cache_segment(s, detector, embedder)
            print(f"  cached {k + 1}/{len(todo)} {s['clip']} @{s['start']} in {time.time() - t0:.0f} s", flush=True)
    if args.only_cache:
        return

    gts = {(s["clip"], s["start"]): ground_truth(s) for s in segs}
    report = {"segments": segs, "seg_frames": SEG_FRAMES, "conf": RUNTIME_CONF, "results": {}}
    for name, params in CONFIGS.items():
        rows = {"dev": [], "test": []}
        reentries = 0
        for s in segs:
            frames, n_re = run_tracker(os.path.join(CACHE, f"{s['clip']}_{s['start']}.npz"), params)
            reentries += n_re
            rows[s["split"]].append(score(frames, gts[(s["clip"], s["start"])]))
        report["results"][name] = {split: combine(r) for split, r in rows.items() if r}
        report["results"][name]["reentries"] = reentries
        print(f"{name:28s} dev {report['results'][name].get('dev')}  test {report['results'][name].get('test')}  "
              f"re-entries {reentries}", flush=True)
    json.dump(report, open(OUT, "w"), indent=1)
    print("Saved", OUT)


if __name__ == "__main__":
    main()
