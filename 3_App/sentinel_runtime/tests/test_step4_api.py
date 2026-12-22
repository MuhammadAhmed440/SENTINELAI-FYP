"""
Step 4 test, server side: body points reach the API and the page. Needs the
server running (see test_step1_api.py). Short 3-second runs keep it quick.

Expectations, fixed before the first run:
  pose on (default) : every person has a "pose" key; found poses are 33
                      [x, y, visibility] points; tracked people with a pose
                      also have a 33-point "pose_smooth" -- except in their
                      first n_init-1 frames (corrected after run 1: a person's
                      ID is written back into those frames only once the
                      tracker confirms them, after pose already ran; 1 of 56
                      poses was affected)
  pose off          : no "pose" keys, settings.pose is null
  pose_every=3      : only every 3rd analysed frame carries poses
  frame JPEG        : skeletons on vs off give different pictures -- measured
                      as pixels that clearly changed (> 40 levels), >= 50 of them
                      (run 1 used a mean-difference cut-off of 0.2, a guess: small
                      skeletons moved the mean only 0.13 while clearly drawn)
  page = backend    : same skeleton line list and visibility threshold
"""
import os
import re
import sys

import cv2
import numpy as np
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)
from sentinel_runtime.video_pipeline import BODY_EDGES, MIN_VISIBILITY  # noqa: E402
from test_step1_api import BASE, upload, wait_done  # noqa: E402

results = []


def record(name, passed, **details):
    results.append(passed)
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: {details}")


def run(**params):
    job = wait_done(upload("H_4_scene_h264.mp4", max_seconds=3, **params).json()["job_id"])
    return job, requests.get(f"{BASE}/api/jobs/{job['job_id']}/results", timeout=60).json()


def main():
    job, res = run()
    people = [p for f in res["frames"] for p in f["people"]]
    found = [p for p in people if p.get("pose")]
    shapes_ok = all(len(p["pose"]) == 33 and all(len(q) == 3 for q in p["pose"]) for p in found)
    first = {t["id"]: t["first_frame"] for t in res["tracks"]}
    n_init = res["settings"]["tracking"]["n_init"]
    smooth_ok, no_smooth = True, 0
    for f in res["frames"]:
        for p in f["people"]:
            if not p.get("pose"):
                continue
            if "pose_smooth" in p:
                smooth_ok &= bool(p.get("id")) and len(p["pose_smooth"]) == 33
            elif p.get("id"):
                no_smooth += 1
                smooth_ok &= f["i"] < first[p["id"]] + n_init - 1
    vis_ok = all(0 <= q[2] <= 1 for p in found for q in p["pose"])
    record("pose on by default", all("pose" in p for p in people) and found and shapes_ok and smooth_ok and vis_ok
           and res["settings"]["pose"] is not None,
           people=len(people), with_pose=len(found), summary_with_pose=res["summary"]["people_with_pose"],
           shapes_ok=shapes_ok, smooth_copy_ok=smooth_ok, tracked_without_smooth_copy=no_smooth,
           visibility_in_0_1=vis_ok)

    _, off = run(pose="false")
    off_people = [p for f in off["frames"] for p in f["people"]]
    record("pose off when asked", off_people and not any("pose" in p for p in off_people)
           and off["settings"]["pose"] is None, people=len(off_people))

    _, every3 = run(pose_every=3)
    with_pose_frames = [f["i"] for f in every3["frames"] if any("pose" in p for p in f["people"])]
    record("pose_every=3", with_pose_frames == list(range(0, len(every3["frames"]), 3)),
           frames=len(every3["frames"]), pose_frames=len(with_pose_frames), first=with_pose_frames[:5])

    busy = max(range(len(res["frames"])), key=lambda i: sum(1 for p in res["frames"][i]["people"] if p.get("pose")))
    imgs = []
    for sk in ("true", "false"):
        r = requests.get(f"{BASE}/api/jobs/{job['job_id']}/frames/{busy}.jpg", params={"skeletons": sk}, timeout=30)
        imgs.append(cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR))
    changed = int((np.abs(imgs[0].astype(int) - imgs[1].astype(int)).max(axis=2) > 40).sum())
    record("frame JPEG skeletons on vs off", changed >= 50, frame=busy,
           people_with_pose=sum(1 for p in res["frames"][busy]["people"] if p.get("pose")),
           clearly_changed_pixels=changed)

    page = requests.get(f"{BASE}/video", timeout=10).text
    js_edges = [tuple(map(int, e)) for e in re.findall(r"\[(\d+), (\d+)\]",
                                                       re.search(r"const BODY_EDGES = \[(.*?)\];", page, re.S).group(1))]
    js_vis = float(re.search(r"const MIN_VIS = ([0-9.]+);", page).group(1))
    record("page and backend draw the same skeleton", js_edges == BODY_EDGES and js_vis == MIN_VISIBILITY,
           page_edges=len(js_edges), backend_edges=len(BODY_EDGES), page_min_vis=js_vis)

    print(f"\n{sum(results)}/{len(results)} tests passed")


if __name__ == "__main__":
    main()
