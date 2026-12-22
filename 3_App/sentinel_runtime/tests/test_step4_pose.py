"""
Step 4 test: Module 4 pose on its own (no server), compared with CHAD's own
body points. Run from the FYP folder:
    .venv\\Scripts\\python.exe sentinel_runtime\\tests\\test_step4_pose.py

CHAD stores 17 COCO body points per person as (y, x, confidence) -- checked:
100% of points fall inside the person's box read that way, 4.9% as (x, y).
MediaPipe's 33 points include those 17; MP_TO_COCO picks them out.

Pass bars, fixed BEFORE the first run (people >= 100 px tall):
  found        : a pose for >= 80% of person boxes
  accuracy     : PCK@0.2 >= 0.70  (a point is right if within 0.2 x the
                 person's CHAD box height of CHAD's point)
  left/right   : PCK must be higher than with left and right swapped
  smoothing    : "shakiness" (frame-to-frame acceleration of the points)
                 down >= 30%, measured on A and B (enough people >= 100 px)
  no side effect: boxes and IDs identical with pose on and off
  empty video  : no poses
Speed is reported only (step 6 measures it properly).

History of the smoothing check (kept so the numbers can be traced):
  run 1  smoothing was measured on H, which has only 23 boxes >= 100 px --
         too few; the 46% "improvement" there did not hold on A and B.
  run 2  on A and B the first filter made points SHAKIER: it divided absolute
         pixel coordinates by the jittery box height, so box-size jitter
         looked like motion. Fixed in pose.py.
  sweep  with the fix, no setting both cut shakiness >= 30% AND kept PCK@0.1
         within 0.01 (smoothing lags fast movement). So the design changed:
         raw points stay the main output ("pose", accuracy bars above) and the
         smoothed copy ("pose_smooth") is extra; its PCK is reported, not barred.
"""
import json
import os
import pickle
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FYP = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, FYP)
sys.path.insert(0, HERE)
from sentinel_runtime.video_pipeline import draw_people, load_detector, process_video  # noqa: E402
from test_step1_api import DATA  # noqa: E402
from test_step3_tracking import match_pairs  # noqa: E402

OUT = os.path.join(HERE, "step4_frames")
MIN_H = 100
# COCO order: nose, eyes (L, R), ears (L, R), shoulders, elbows, wrists, hips, knees, ankles
MP_TO_COCO = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
COCO_LR_SWAP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]


def chad_people(name):
    """CHAD's boxes and 17 body points for each frame of a test clip, as (x, y, conf)."""
    meta = json.load(open(os.path.join(DATA, name.replace(".mp4", "_groundtruth.json"))))
    ann = pickle.load(open(os.path.join(FYP, "CHAD_Meta", "annotations", f"{meta['source_clip']}.pkl"), "rb"))
    out = {}
    for i in range(meta["n_frames"]):
        out[i] = [{"box": [b[0], b[1], b[0] + b[2], b[1] + b[3]], "pid": pid,
                   "kp": np.asarray(kp, dtype=float)[:, [1, 0, 2]]}  # (y, x, c) -> (x, y, c)
                  for pid, (b, kp) in ann.get(meta["start_frame"] + i, {}).items()]
    return out


def _xy(p, smooth):
    """A person's 33 points as an array of [x, y, visibility]: raw, or the
    smoothed positions with the raw visibility. None if not available."""
    if not p.get("pose") or (smooth and not p.get("pose_smooth")):
        return None
    pts = np.asarray(p["pose"], dtype=float)
    if smooth:
        pts[:, :2] = np.asarray(p["pose_smooth"], dtype=float)
    return pts


def evaluate(res, chad, smooth=False):
    """Coverage, PCK@0.1/0.2 (and with left/right swapped) and shakiness,
    for the raw points or (smooth=True) the smoothed ones."""
    tried = found = 0
    hits = {0.1: 0, 0.2: 0, "swap": 0}
    n_pts = 0
    for fr in res["frames"]:
        gts = chad.get(fr["i"], [])
        for p in fr["people"]:
            if "pose" in p and p["box"][3] - p["box"][1] >= MIN_H:
                tried += 1
                found += p["pose"] is not None
        for di, gi in match_pairs([p["box"] for p in fr["people"]], [g["box"] for g in gts]):
            p, g = fr["people"][di], gts[gi]
            h = g["box"][3] - g["box"][1]
            pts = _xy(p, smooth)
            if h < MIN_H or pts is None:
                continue
            mp_pts = pts[MP_TO_COCO, :2]
            ok = g["kp"][:, 2] > 0
            d = np.linalg.norm(mp_pts - g["kp"][:, :2], axis=1)[ok]
            d_swap = np.linalg.norm(mp_pts[COCO_LR_SWAP] - g["kp"][:, :2], axis=1)[ok]
            n_pts += ok.sum()
            hits[0.1] += (d <= 0.1 * h).sum()
            hits[0.2] += (d <= 0.2 * h).sum()
            hits["swap"] += (d_swap <= 0.2 * h).sum()

    # shakiness: mean size of the second difference of each visible point, per person
    # ID, divided by box height (real walking is smooth; jitter shows up here)
    seq = {}
    for fr in res["frames"]:
        for p in fr["people"]:
            pts = _xy(p, smooth)
            # only people with a smoothed copy, so raw and smoothed cover the same samples
            if p.get("id") and p.get("pose_smooth") and pts is not None and p["box"][3] - p["box"][1] >= MIN_H:
                seq.setdefault(p["id"], []).append((fr["i"], pts, p["box"][3] - p["box"][1]))
    acc = []
    for s in seq.values():
        for (i0, a, _), (i1, b, h), (i2, c, _) in zip(s, s[1:], s[2:]):
            if i1 == i0 + 1 and i2 == i1 + 1:
                vis = (a[:, 2] > 0.5) & (b[:, 2] > 0.5) & (c[:, 2] > 0.5)
                if vis.any():
                    acc.append(np.linalg.norm((a[vis, :2] - 2 * b[vis, :2] + c[vis, :2]), axis=1).mean() / h)
    return {
        "pose_found": round(found / max(1, tried), 3), "boxes_checked": tried,
        "pck_0.1": round(hits[0.1] / max(1, n_pts), 3), "pck_0.2": round(hits[0.2] / max(1, n_pts), 3),
        "pck_0.2_left_right_swapped": round(hits["swap"] / max(1, n_pts), 3), "points_compared": int(n_pts),
        # median = the typical frame; the mean is dominated by a few big jumps
        "shakiness": round(float(np.median(acc)), 5) if acc else None,
        "shakiness_mean": round(float(np.mean(acc)), 5) if acc else None,
    }


def save_frames(name, res, picks):
    os.makedirs(OUT, exist_ok=True)
    cap = cv2.VideoCapture(os.path.join(DATA, name))
    tiles, idx = [], 0
    while idx <= max(picks):
        ok, frame = cap.read()
        if not ok:
            break
        if idx in picks:
            img = draw_people(frame, res["frames"][idx]["people"], max_width=960)
            cv2.putText(img, f"frame {idx}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            tiles.append(img)
        idx += 1
    cap.release()
    cv2.imwrite(os.path.join(OUT, name.replace(".mp4", "_pose.jpg")), np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:4])]))


def main():
    detector = load_detector()
    results = []

    def record(name, passed, **details):
        results.append(passed)
        print(f"[{'PASS' if passed else 'FAIL'}] {name}: {json.dumps(details)}")

    for name in ["A_2_002_0_multi_person.mp4", "B_3_scene_people.mp4", "H_4_scene_h264.mp4"]:
        res = process_video(os.path.join(DATA, name), detector)
        chad = chad_people(name)
        m = evaluate(res, chad)
        record(f"pose {name.split('_')[0]}", m["pose_found"] >= 0.80 and m["pck_0.2"] >= 0.70
               and m["pck_0.2"] > m["pck_0.2_left_right_swapped"], **m, fps=res["summary"]["processing_fps"])
        save_frames(name, res, [0, 100, 200, 299])

        if not name.startswith("H"):  # H has too few people >= 100 px for a stable shakiness figure
            s = evaluate(res, chad, smooth=True)
            cut = 1 - s["shakiness"] / m["shakiness"]
            record(f"smoothing {name.split('_')[0]}", cut >= 0.30, shakiness_raw=m["shakiness"],
                   shakiness_smoothed=s["shakiness"], shakiness_cut=f"{cut:.0%}",
                   pck01_raw=m["pck_0.1"], pck01_smoothed=s["pck_0.1"],
                   pck02_raw=m["pck_0.2"], pck02_smoothed=s["pck_0.2"])
        else:
            plain = process_video(os.path.join(DATA, name), detector, pose=False)
            same = all([(p["box"], p.get("id")) for p in a["people"]] == [(p["box"], p.get("id")) for p in b["people"]]
                       for a, b in zip(res["frames"], plain["frames"]))
            record("pose leaves boxes and IDs unchanged", same,
                   fps_with_pose=res["summary"]["processing_fps"], fps_without=plain["summary"]["processing_fps"])

    empty = process_video(os.path.join(DATA, "C_2_003_0_no_people.mp4"), detector)
    record("empty video -> no poses", empty["summary"]["people_pose_tried"] == 0,
           tried=empty["summary"]["people_pose_tried"])

    print(f"\n{sum(results)}/{len(results)} tests passed  (pose frames saved in {OUT})")


if __name__ == "__main__":
    main()
