"""
Module 2 benchmark: does a crowd-adaptive detection threshold help?

Proposal, Module 2: "Adaptive detection sensitivity based on scene density --
crowded scenes trigger tighter thresholds to reduce false positives."

Uses the detections cached by eval_tracking_chad.py (YOLOv8l, every box with
confidence >= 0.25, on 40 CHAD segments) and CHAD's own person boxes, so it
needs no GPU. Run from 2_My_Module_M1-M4_M12 after eval_tracking_chad.py:

    ..\\1_SENTINELAI_Full_Project\\3_App\\.venv\\Scripts\\python.exe -m sentinel_runtime.tools.eval_detection_density

For every rule it reports precision, recall and F1 (IoU >= 0.5), overall and
for crowded frames only, on the "dev" segments (used to choose) and the
"test" segments (reported). CHAD doesn't label bystanders, so precision is
pessimistic for every rule alike; the comparison between rules is fair.
"""
import json
import os

import numpy as np

from .eval_tracking_chad import CACHE, ground_truth, iou

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "detection_density_benchmark.json")
BASE = 0.40
RULES = {"fixed 0.40 (current)": None}
for crowd in (6, 8, 10):
    for thr in (0.45, 0.50, 0.55):
        RULES[f"{crowd}+ people -> {thr:.2f}"] = (crowd, thr)


def keep(confs, rule):
    """Which boxes survive: the crowd count is taken at the normal threshold."""
    base = confs >= BASE
    if rule is None:
        return base
    crowd, thr = rule
    return confs >= thr if base.sum() >= crowd else base


def match_count(dets, gts, thr=0.5):
    pairs = sorted(((iou(d, g), di, gi) for di, d in enumerate(dets) for gi, g in enumerate(gts)), reverse=True)
    ud, ug, hits = set(), set(), 0
    for v, di, gi in pairs:
        if v < thr:
            break
        if di not in ud and gi not in ug:
            ud.add(di)
            ug.add(gi)
            hits += 1
    return hits


def prf(c):
    p = c["tp"] / max(1, c["tp"] + c["fp"])
    r = c["tp"] / max(1, c["tp"] + c["fn"])
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(2 * p * r / max(1e-9, p + r), 4),
            "frames": c["frames"]}


def main():
    segs = json.load(open(os.path.join(CACHE, "segments.json")))
    segs = [s for s in segs if os.path.exists(os.path.join(CACHE, f"{s['clip']}_{s['start']}.npz"))]
    parts = ("all", "crowded", "ten_plus")   # ten_plus: frames where CHAD marks 10 or more people
    counts = {name: {split: {part: dict(tp=0, fp=0, fn=0, frames=0) for part in parts}
                     for split in ("dev", "test")} for name in RULES}
    crowd_frames = {"gt_10_plus": 0, "gt_6_plus": 0, "max_gt": 0, "frames": 0}
    for s in segs:
        d = np.load(os.path.join(CACHE, f"{s['clip']}_{s['start']}.npz"))
        boxes, offsets = d["boxes"], d["offsets"]
        gt = ground_truth(s)
        for f in range(len(offsets) - 1):
            b = boxes[offsets[f]:offsets[f + 1]]
            gts = [g[:4] for g in gt[f]]
            crowd_frames["frames"] += 1
            crowd_frames["max_gt"] = max(crowd_frames["max_gt"], len(gts))
            crowd_frames["gt_10_plus"] += len(gts) >= 10
            crowd_frames["gt_6_plus"] += len(gts) >= 6
            crowded = (b[:, 4] >= BASE).sum() >= 6
            for name, rule in RULES.items():
                k = b[keep(b[:, 4], rule)]
                tp = match_count(k[:, :4].tolist(), gts)
                for part in ("all",) + (("crowded",) if crowded else ()) + (("ten_plus",) if len(gts) >= 10 else ()):
                    c = counts[name][s["split"]][part]
                    c["tp"] += tp
                    c["fp"] += len(k) - tp
                    c["fn"] += len(gts) - tp
                    c["frames"] += 1
    report = {"segments": len(segs), "base_threshold": BASE, "crowding": crowd_frames, "rules": {}}
    for name in RULES:
        report["rules"][name] = {split: {part: prf(c) for part, c in parts.items()} for split, parts in counts[name].items()}
        r = report["rules"][name]
        print(f"{name:24s} dev all F1 {r['dev']['all']['f1']:.4f} crowded F1 {r['dev']['crowded']['f1']:.4f} | "
              f"test all F1 {r['test']['all']['f1']:.4f} crowded F1 {r['test']['crowded']['f1']:.4f} "
              f"(P {r['test']['crowded']['precision']:.3f} R {r['test']['crowded']['recall']:.3f})")
    print("crowding in CHAD:", crowd_frames)
    for name in ("fixed 0.40 (current)", "6+ people -> 0.55"):
        both = {k: counts[name]["dev"]["ten_plus"][k] + counts[name]["test"]["ten_plus"][k] for k in ("tp", "fp", "fn", "frames")}
        report["rules"][name]["ten_plus_dev_and_test"] = prf(both)
        print(f"frames with 10+ people, {name}: {prf(both)}")
    json.dump(report, open(OUT, "w"), indent=1)
    print("Saved", OUT)


if __name__ == "__main__":
    main()
