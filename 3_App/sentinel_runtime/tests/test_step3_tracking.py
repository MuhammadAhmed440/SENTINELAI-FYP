"""
Step 3 test: Module 3 tracking on its own (no server), measured against
CHAD's own person IDs. Run from the FYP folder:
    .venv\\Scripts\\python.exe sentinel_runtime\\tests\\test_step3_tracking.py

Pass bars, fixed BEFORE the first run (people seen in >= 10 matched frames):
  main-ID share  : on average a real person carries their most common ID in
                   >= 80% of the frames where they were found
  ID switches    : total switches <= number of real people
  speed          : >= 15 frames/s (proposal success criterion)
  no side effect : tracking on/off gives exactly the same detection boxes
  empty video    : 0 people tracked
IDF1 / ID recall are reported for the thesis but not used as pass/fail:
CHAD doesn't label bystanders, so their (correct) tracks count against IDF1.
"""
import json
import os
import sys
from collections import Counter, defaultdict

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)
from sentinel_runtime.video_pipeline import draw_people, load_detector, process_video  # noqa: E402
from test_step1_api import DATA, iou  # noqa: E402

OUT = os.path.join(HERE, "step3_frames")
MIN_FRAMES = 10


def match_pairs(dets, gts, thr=0.5):
    pairs = sorted(((iou(d, g), di, gi) for di, d in enumerate(dets) for gi, g in enumerate(gts)), reverse=True)
    used_d, used_g, out = set(), set(), []
    for v, di, gi in pairs:
        if v < thr:
            break
        if di not in used_d and gi not in used_g:
            used_d.add(di)
            used_g.add(gi)
            out.append((di, gi))
    return out


def tracking_metrics(frames, gt):
    seq = defaultdict(list)   # real person -> predicted ID in each frame they were found
    pair = Counter()          # (real person, predicted ID) -> frames matched
    n_gt = n_pred = 0
    for fr in frames:
        gts = gt.get(str(fr["i"]), [])
        dets = fr["people"]
        n_gt += len(gts)
        n_pred += sum(1 for p in dets if p["id"])
        for di, gi in match_pairs([p["box"] for p in dets], [g[:4] for g in gts]):
            pid, gid = dets[di]["id"], gts[gi][4]
            seq[gid].append(pid)
            if pid:
                pair[(gid, pid)] += 1

    people = {}
    for gid, s in seq.items():
        ids = [x for x in s if x]
        if len(ids) < MIN_FRAMES:
            continue
        top_id, top_n = Counter(ids).most_common(1)[0]
        people[gid] = {"frames": len(ids), "main_id": top_id, "main_share": round(top_n / len(ids), 3),
                       "switches": sum(1 for a, b in zip(ids, ids[1:]) if a != b),
                       "ids_used": sorted(set(ids))}

    gids = sorted({g for g, _ in pair})
    pids = sorted({p for _, p in pair})
    m = np.zeros((len(gids), len(pids)))
    for (g, p), c in pair.items():
        m[gids.index(g), pids.index(p)] = c
    idtp = m[linear_sum_assignment(-m)].sum() if m.size else 0.0
    idf1 = 2 * idtp / max(1, 2 * idtp + (n_pred - idtp) + (n_gt - idtp))
    return {
        "real_people": len(people),
        "mean_main_id_share": round(float(np.mean([p["main_share"] for p in people.values()])), 3) if people else None,
        "id_switches": sum(p["switches"] for p in people.values()),
        "idf1": round(float(idf1), 3),
        "id_recall": round(float(idtp / max(1, n_gt)), 3),
        "per_person": people,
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
    top, bottom = np.hstack(tiles[:2]), np.hstack(tiles[2:4])
    cv2.imwrite(os.path.join(OUT, name.replace(".mp4", "_ids.jpg")), np.vstack([top, bottom]))


def main():
    detector = load_detector()
    results = []

    def record(name, passed, **details):
        results.append(passed)
        print(f"[{'PASS' if passed else 'FAIL'}] {name}: {json.dumps(details)}")

    for name in ["A_2_002_0_multi_person.mp4", "B_3_scene_people.mp4", "H_4_scene_h264.mp4"]:
        # tracking on its own: body points have their own test (test_step4_pose.py)
        # and would slow this clip below the 15 fps checked here
        res = process_video(os.path.join(DATA, name), detector, track=True, pose=False)
        gt = json.load(open(os.path.join(DATA, name.replace(".mp4", "_groundtruth.json"))))["frames"]
        m = tracking_metrics(res["frames"], gt)
        s = res["summary"]
        passed = (m["mean_main_id_share"] is not None and m["mean_main_id_share"] >= 0.80
                  and m["id_switches"] <= m["real_people"] and s["processing_fps"] >= 15)
        record(f"tracking {name.split('_')[0]}", passed, unique_ids=s["unique_people"],
               real_people=m["real_people"], mean_main_id_share=m["mean_main_id_share"],
               id_switches=m["id_switches"], idf1=m["idf1"], id_recall=m["id_recall"],
               fps=s["processing_fps"])
        for gid, p in m["per_person"].items():
            print(f"      CHAD person {gid}: found in {p['frames']} frames, main ID {p['main_id']} "
                  f"({p['main_share']:.0%}), IDs used {p['ids_used']}, switches {p['switches']}")
        save_frames(name, res, [0, 100, 200, 299])

        if name.startswith("H"):
            plain = process_video(os.path.join(DATA, name), detector, track=False, pose=False)
            same = all([p["box"] for p in a["people"]] == [p["box"] for p in b["people"]]
                       for a, b in zip(res["frames"], plain["frames"]))
            record("tracking leaves detection boxes unchanged", same,
                   fps_with_tracking=s["processing_fps"], fps_without=plain["summary"]["processing_fps"])

    empty = process_video(os.path.join(DATA, "C_2_003_0_no_people.mp4"), detector, track=True, pose=False)
    record("empty video -> nobody tracked", empty["summary"]["unique_people"] == 0,
           unique_ids=empty["summary"]["unique_people"])

    print(f"\n{sum(results)}/{len(results)} tests passed  (ID frames saved in {OUT})")


if __name__ == "__main__":
    main()
