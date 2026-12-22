"""
Step 1 test: the backend accepts a user's video, runs the model at runtime
and returns real results. Talks to the running server over HTTP, exactly
like a frontend would.

Start the server first (from the FYP folder):
    .venv\\Scripts\\python.exe -m uvicorn sentinel_runtime.server:app --port 8000
Then:
    .venv\\Scripts\\python.exe sentinel_runtime\\tests\\test_step1_api.py

Pass bars were fixed BEFORE the first run:
  people clips (A, B) : recall >= 0.80 and precision >= 0.70 at IoU >= 0.5
  empty clips  (C, D) : detections in <= 5% of frames
  bad files (E, F, G) : refused with HTTP 400 and a readable reason
"""
import json
import os
import time

import requests

BASE = os.environ.get("SENTINEL_URL", "http://127.0.0.1:8000")
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
REPORT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "step1_report.json")


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match_count(dets, gts, thr=0.5):
    """One-to-one greedy matching: each real person can be claimed once."""
    pairs = sorted(((iou(d, g), di, gi) for di, d in enumerate(dets) for gi, g in enumerate(gts)), reverse=True)
    used_d, used_g, hits = set(), set(), 0
    for v, di, gi in pairs:
        if v < thr:
            break
        if di not in used_d and gi not in used_g:
            used_d.add(di)
            used_g.add(gi)
            hits += 1
    return hits


def upload(name, **params):
    with open(os.path.join(DATA, name), "rb") as f:
        return requests.post(f"{BASE}/api/videos", params={"filename": name, **params}, data=f, timeout=120)


def wait_done(job_id, timeout=900):
    t0 = time.time()
    while time.time() - t0 < timeout:
        job = requests.get(f"{BASE}/api/jobs/{job_id}", timeout=10).json()
        if job["status"] in ("done", "error"):
            return job
        time.sleep(1)
    raise TimeoutError(job_id)


def main():
    report = {"tests": []}

    def record(name, passed, **details):
        report["tests"].append({"test": name, "passed": passed, **details})
        print(f"[{'PASS' if passed else 'FAIL'}] {name}: {json.dumps(details)}")

    h = requests.get(f"{BASE}/api/health", timeout=10).json()
    record("health", h.get("status") == "ok", **h)

    # --- people / no-people videos -------------------------------------
    cases = [
        ("A_2_002_0_multi_person.mp4", "people"),
        ("B_3_scene_people.mp4", "people"),
        ("C_2_003_0_no_people.mp4", "empty"),
        ("D_synthetic_shapes.mp4", "empty"),
    ]
    summaries = {}
    for name, kind in cases:
        r = upload(name)
        if r.status_code != 202:
            record(name, False, http=r.status_code, body=r.text[:300])
            continue
        job_id = r.json()["job_id"]

        if name.startswith("A"):  # asking for results too early must say "not ready", not crash
            early = requests.get(f"{BASE}/api/jobs/{job_id}/results", timeout=10)
            record("results-before-finished", early.status_code == 409,
                   http=early.status_code, body=early.json())

        job = wait_done(job_id)
        if job["status"] != "done":
            record(name, False, status=job["status"], error=job["error"])
            continue
        res = requests.get(f"{BASE}/api/jobs/{job_id}/results", timeout=60).json()
        s = res["summary"]
        summaries[name] = s
        n = s["frames_read"]
        details = {"frames_read": n, "frames_with_people": s["frames_with_people"],
                   "detections": s["total_person_detections"],
                   "max_people_in_one_frame": s["max_people_in_one_frame"],
                   "processing_fps": s["processing_fps"], "device": res["settings"]["device"]}

        gt_path = os.path.join(DATA, name.replace(".mp4", "_groundtruth.json"))
        if kind == "people":
            gt = json.load(open(gt_path))["frames"]
            n_gt = n_det = hits = 0
            for fr in res["frames"]:
                gts = [g[:4] for g in gt.get(str(fr["i"]), [])]
                dets = [p["box"] for p in fr["people"]]
                n_gt += len(gts)
                n_det += len(dets)
                hits += match_count(dets, gts)
            recall = hits / n_gt if n_gt else 0.0
            precision = hits / n_det if n_det else 0.0
            details.update(gt_person_boxes=n_gt, matched=hits,
                           recall_iou50=round(recall, 3), precision_iou50=round(precision, 3))
            passed = n == 300 and recall >= 0.80 and precision >= 0.70
        else:
            frac = s["frames_with_people"] / n
            details.update(fraction_frames_with_detection=round(frac, 3))
            passed = frac <= 0.05
        record(name, passed, **details)

    # The two people videos must give different answers (not a canned result).
    # Only A and B are compared: the two no-people videos (C, D) are both
    # correctly 0, so "all totals differ" was a wrong check (fixed after run 1).
    a = summaries.get("A_2_002_0_multi_person.mp4", {}).get("total_person_detections")
    b = summaries.get("B_3_scene_people.mp4", {}).get("total_person_detections")
    record("different-inputs-give-different-results", None not in (a, b) and a != b,
           A_detections=a, B_detections=b)

    # --- the Block 1 (pre-detection) switch -----------------------------
    r = upload("A_2_002_0_multi_person.mp4", use_predetector="true")
    job = wait_done(r.json()["job_id"])
    s = job.get("summary", {})
    record("predetector-switch", job["status"] == "done" and s["frames_analyzed"] < s["frames_read"],
           frames_read=s.get("frames_read"), frames_analyzed=s.get("frames_analyzed"),
           detections=s.get("total_person_detections"))

    # --- inputs that must be refused ------------------------------------
    for name in ["E_fake_video.mp4", "F_empty.mp4", "G_notes.txt"]:
        r = upload(name)
        record(f"reject {name}", r.status_code == 400, http=r.status_code, reason=r.json().get("detail"))

    r = requests.get(f"{BASE}/api/jobs/doesnotexist", timeout=10)
    record("unknown-job-id", r.status_code == 404, http=r.status_code)

    n_pass = sum(t["passed"] for t in report["tests"])
    report["passed"] = n_pass
    report["total"] = len(report["tests"])
    print(f"\n{n_pass}/{len(report['tests'])} tests passed")
    with open(REPORT, "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
