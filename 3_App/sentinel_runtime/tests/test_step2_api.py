"""
Step 2 test (backend side of the web page). Needs the server running, like
test_step1_api.py. The page itself is tested separately in a real browser.

Expectations, fixed before the first run:
  page             : GET / returns the HTML page
  new camera (H)   : same bars as step 1 -> recall >= 0.80, precision >= 0.70
  max_seconds=3    : exactly ceil(3 * fps) frames analysed
  frame viewer     : 409 before the job is done, 404 outside the video,
                     a real JPEG for a valid frame, boxes on/off differ
  seeking          : a frame fetched by jumping equals the same frame read in order
"""
import math
import os
import random
import sys

import cv2
import numpy as np
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)
from sentinel_runtime.video_pipeline import FrameReader  # noqa: E402
from test_step1_api import BASE, DATA, match_count, upload, wait_done  # noqa: E402

results = []


def record(name, passed, **details):
    results.append(passed)
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: {details}")


def main():
    r = requests.get(f"{BASE}/", timeout=10)
    record("page is served", r.status_code == 200 and "text/html" in r.headers["content-type"]
           and "SENTINELAI" in r.text, http=r.status_code, bytes=len(r.content))

    h = requests.get(f"{BASE}/api/health", timeout=10).json()
    record("health names the GPU", bool(h.get("device_name")) and h["device_name"] != "CPU", **h)

    # frames asked for before the job has finished must say "not ready"
    early = upload("A_2_002_0_multi_person.mp4", max_frames=60)
    job_a = early.json()["job_id"]
    r = requests.get(f"{BASE}/api/jobs/{job_a}/frames/0.jpg", timeout=10)
    record("frame before done -> 409", r.status_code == 409, http=r.status_code)
    wait_done(job_a)

    # full run on the new H.264 clip from camera 4
    job_h = upload("H_4_scene_h264.mp4").json()["job_id"]
    job = wait_done(job_h)
    res = requests.get(f"{BASE}/api/jobs/{job_h}/results", timeout=60).json()
    import json
    gt = json.load(open(os.path.join(DATA, "H_4_scene_h264_groundtruth.json")))["frames"]
    n_gt = n_det = hits = 0
    for fr in res["frames"]:
        gts = [g[:4] for g in gt.get(str(fr["i"]), [])]
        dets = [p["box"] for p in fr["people"]]
        n_gt += len(gts)
        n_det += len(dets)
        hits += match_count(dets, gts)
    rec, prec = hits / n_gt, hits / max(n_det, 1)
    record("H (camera 4, H.264) accuracy", job["status"] == "done" and rec >= 0.80 and prec >= 0.70,
           frames=res["summary"]["frames_read"], gt=n_gt, detections=n_det, matched=hits,
           recall=round(rec, 3), precision=round(prec, 3), fps=res["summary"]["processing_fps"])

    # "first N seconds" option
    j3 = wait_done(upload("H_4_scene_h264.mp4", max_seconds=3).json()["job_id"])
    expected = math.ceil(3 * res["video"]["fps"])
    record("max_seconds=3", j3["status"] == "done" and j3["summary"]["frames_read"] == expected,
           frames_read=j3["summary"]["frames_read"], expected=expected)

    # frame viewer endpoint
    busy = max(range(len(res["frames"])), key=lambda i: len(res["frames"][i]["people"]))
    r1 = requests.get(f"{BASE}/api/jobs/{job_h}/frames/{busy}.jpg", timeout=30)
    r0 = requests.get(f"{BASE}/api/jobs/{job_h}/frames/{busy}.jpg", params={"boxes": "false"}, timeout=30)
    img1 = cv2.imdecode(np.frombuffer(r1.content, np.uint8), cv2.IMREAD_COLOR)
    img0 = cv2.imdecode(np.frombuffer(r0.content, np.uint8), cv2.IMREAD_COLOR)
    ok = (r1.status_code == 200 and r1.headers["content-type"] == "image/jpeg"
          and img1 is not None and img0 is not None and img1.shape == img0.shape)
    diff = float(np.abs(img1.astype(int) - img0.astype(int)).mean()) if ok else None
    record("frame JPEG, boxes on vs off", ok and diff > 0.5, frame=busy,
           people=len(res["frames"][busy]["people"]), size=None if img1 is None else img1.shape[:2][::-1],
           mean_pixel_difference=None if diff is None else round(diff, 2))
    r = requests.get(f"{BASE}/api/jobs/{job_h}/frames/300.jpg", timeout=10)
    record("frame outside the video -> 404", r.status_code == 404, http=r.status_code)

    # seeking returns the right frame (checked directly, both codecs)
    for name in ["H_4_scene_h264.mp4", "A_2_002_0_multi_person.mp4"]:
        path = os.path.join(DATA, name)
        cap = cv2.VideoCapture(path)
        in_order = [cap.read()[1] for _ in range(300)]
        cap.release()
        reader = FrameReader(path)
        picks = random.Random(0).sample(range(300), 25)
        bad = [i for i in picks if not np.array_equal(reader.read(i), in_order[i])]
        reader.close()
        record(f"seek accuracy ({name.split('_')[0]})", not bad, checked=len(picks), mismatched=bad)

    print(f"\n{sum(results)}/{len(results)} tests passed")


if __name__ == "__main__":
    main()
