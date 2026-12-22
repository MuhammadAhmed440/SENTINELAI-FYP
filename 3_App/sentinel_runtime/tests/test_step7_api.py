"""
Step 7 test, server side: sensor and skeleton files through the HTTP API.
Starts ITS OWN server (port 8016) on a throw-away database. Run from FYP:
    .venv\\Scripts\\python.exe sentinel_runtime\\tests\\test_step7_api.py

Expectations, fixed before the first run:
  sensor upload  : an AndroSensor file (phone at UTC+5) -> 201, format
                   AndroSensor, start 09:00:00.017 UTC, 4 channels; /samples
                   returns every sample; a 1-2 s window returns ~20 (20 Hz);
                   max_points thins to at most that many
  WISDM          : one recording per user; the original file stays while any
                   of them is kept and is removed with the last one
  bad files      : wrong extension / unreadable content -> 400 with a reason
  skeleton file  : CHAD 2_002_0 frames 2-301 (converted JSON) -> a "skeleton"
                   result with 300 frames, 1149 skeletons accounted for (run 1
                   expected all 1149 kept; 31 CHAD entries have no point with
                   confidence >= 0.05, so the reader now keeps 1118 and REPORTS
                   31 skipped -- checked against CHAD), one P-ID per CHAD
                   person, every point equal to CHAD's (x, y) within 0.1 px;
                   frames render as JPEG
  pickle / junk  : a pickle or a non-skeleton JSON -> 400 with a reason
  restart        : sensor recordings are still listed after a server restart
"""
import json
import os
import pickle
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
FYP = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from test_step7_sensors import androsensor  # noqa: E402

PORT = 8016
BASE = f"http://127.0.0.1:{PORT}"
TMP = tempfile.mkdtemp(prefix="sentinel_files_api_")
ENV = {**os.environ, "DATABASE_URL": os.environ.get("SENTINEL_TEST_DATABASE_URL") or "sqlite:///" + os.path.join(TMP, "files_api.db").replace("\\", "/"),
       "SENTINEL_UPLOAD_DIR": os.path.join(TMP, "uploads")}  # never write into the real uploads folder
DATA = os.path.join(HERE, "data")
SENSOR_DIR = os.path.join(ENV["SENTINEL_UPLOAD_DIR"], "sensors")
results = []


def record(name, passed, **details):
    results.append(passed)
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: {details}")


def start_server():
    log = open(os.path.join(TMP, "server.log"), "a")
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn",
                             "sentinel_runtime.server:app", "--host", "127.0.0.1", "--port", str(PORT)],
                            cwd=FYP, env=ENV, stdout=log, stderr=log)
    for _ in range(120):
        try:
            if requests.get(f"{BASE}/api/health", timeout=2).json().get("status") == "ok":
                return proc
        except requests.RequestException:
            pass
        time.sleep(1)
    raise RuntimeError("server did not start; see " + log.name)


def post(path, raw, **params):
    return requests.post(f"{BASE}{path}", params=params, data=raw, timeout=120)


def main():
    proc = start_server()
    try:
        raw, _ = androsensor()
        r = post("/api/sensors", raw, filename="Sensor_record_20261001_140000_AndroSensor.csv", utc_offset_minutes=300)
        rec = r.json()["recordings"][0]
        rid = rec["rec_id"]
        allr = requests.get(f"{BASE}/api/sensors/{rid}/samples", timeout=30).json()
        win = requests.get(f"{BASE}/api/sensors/{rid}/samples", params={"t0": 1, "t1": 2}, timeout=30).json()
        thin = requests.get(f"{BASE}/api/sensors/{rid}/samples", params={"max_points": 50}, timeout=30).json()
        record("sensor upload + samples", r.status_code == 201 and rec["format"] == "AndroSensor"
               and rec["started_at"].startswith("2026-10-01T09:00:00.017") and rec["start_known"]
               and set(rec["channels"]) == {"acc", "lin", "gyro", "mag"} and allr["count"] == rec["samples"]
               and 19 <= win["count"] <= 21 and thin["count"] <= 50 and all(1 <= s["t"] < 2 for s in win["samples"]),
               http=r.status_code, format=rec["format"], started_at=rec["started_at"], channels=sorted(rec["channels"]),
               samples=rec["samples"], window_1_2s=win["count"], thinned=thin["count"],
               first_sample=allr["samples"][0])

        wisdm_path = os.path.join(FYP, "Updated_HARS", "Updated_HARS", "WISDM_dataset_raw.txt")
        with open(wisdm_path, "rb") as f:
            head = b"".join(f.readline() for _ in range(30000))
        files_before = set(os.listdir(SENSOR_DIR)) if os.path.isdir(SENSOR_DIR) else set()
        w = post("/api/sensors", head, filename="WISDM_dataset_raw.txt").json()["recordings"]
        new_files = set(os.listdir(SENSOR_DIR)) - files_before
        kept_after_one = None
        for k, rr in enumerate(w):
            requests.delete(f"{BASE}/api/sensors/{rr['rec_id']}", timeout=30)
            if k == 0:
                kept_after_one = all(os.path.exists(os.path.join(SENSOR_DIR, f)) for f in new_files)
        gone_after_all = not any(os.path.exists(os.path.join(SENSOR_DIR, f)) for f in new_files)
        record("WISDM: one recording per user; shared original file", len(w) >= 2 and len(new_files) == 1
               and kept_after_one and gone_after_all, recordings=[(x["name"], x["samples"], x["labels"]) for x in w],
               original_kept_while_used=kept_after_one, removed_with_last=gone_after_all)

        bad = {"wrong extension": post("/api/sensors", b"x", filename="notes.pdf"),
               "unreadable content": post("/api/sensors", b"hello\nworld\n", filename="junk.csv")}
        record("bad sensor files refused", all(b.status_code == 400 for b in bad.values()),
               **{k: f"{b.status_code}: {b.json()['detail']}" for k, b in bad.items()})

        with open(os.path.join(DATA, "K_2_002_0_chad_skeleton.json"), "rb") as f:
            skel_raw = f.read()
        s = post("/api/skeletons", skel_raw, filename="K_2_002_0_chad_skeleton.json")
        job = s.json()
        res = requests.get(f"{BASE}/api/jobs/{job['job_id']}/results", timeout=60).json()
        with open(os.path.join(FYP, "CHAD_Meta", "annotations", "2_002_0.pkl"), "rb") as f:
            ann = pickle.load(f)
        coco_to_mp = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
        worst, compared, n_people = 0.0, 0, 0
        id_map = res["settings"]["skeleton"]["original_ids"]
        for fr in res["frames"]:
            chad = ann.get(fr["i"] + 2, {})
            n_people += len(fr["people"])
            for p in fr["people"]:
                kp = np.asarray(chad[int(id_map[p["id"]])][1], float)  # (y, x, c)
                mine = np.asarray(p["pose"])[coco_to_mp]
                ok = np.nan_to_num(kp[:, 2]) >= 0.05  # NaN confidence = missing (see converter)
                worst = max(worst, float(np.abs(mine[ok, :2] - kp[ok][:, [1, 0]]).max()))
                compared += int(ok.sum())
        chad_ids = {pid for i in range(2, 302) for pid in ann.get(i, {})}
        img = requests.get(f"{BASE}/api/jobs/{job['job_id']}/frames/100.jpg", timeout=30)
        pic = cv2.imdecode(np.frombuffer(img.content, np.uint8), cv2.IMREAD_COLOR)
        record("CHAD skeleton file", s.status_code == 201 and job["kind"] == "skeleton" and job["status"] == "done"
               and len(res["frames"]) == 300 and n_people == 1118
               and res["summary"]["skeletons_skipped_no_visible_points"] == 31 and len(res["tracks"]) == len(chad_ids)
               and worst <= 0.051 and pic is not None and pic.shape[:2] == (720, 1280),
               http=s.status_code, kind=job["kind"], frames=len(res["frames"]), skeletons=n_people,
               skipped_reported=res["summary"].get("skeletons_skipped_no_visible_points"),
               people=len(res["tracks"]), chad_people=len(chad_ids), points_compared=compared,
               worst_point_error_px=round(worst, 3), frame_jpeg=None if pic is None else pic.shape[:2][::-1])

        junk = {"pickle": post("/api/skeletons", pickle.dumps({"a": 1}), filename="x.json"),
                "other JSON": post("/api/skeletons", json.dumps({"hello": 1}).encode(), filename="x.json"),
                ".pkl name": post("/api/skeletons", b"{}", filename="2_002_0.pkl")}
        record("pickle / junk skeleton files refused", all(j.status_code == 400 for j in junk.values()),
               **{k: f"{j.status_code}: {j.json()['detail'][:90]}" for k, j in junk.items()})

        # one entry point for every file type (Module 1 automatic input-type detection), added 2026-10-14:
        # each file must be recognised by its type and handled like its own upload
        with open(os.path.join(DATA, "D_synthetic_shapes.mp4"), "rb") as f:
            vid = post("/api/ingest", f.read(), filename="D_synthetic_shapes.mp4")
        sk = post("/api/ingest", skel_raw, filename="K_2_002_0_chad_skeleton.json")
        se = post("/api/ingest", raw, filename="Sensor_record_20261001_140000_AndroSensor.csv", utc_offset_minutes=300)
        no = post("/api/ingest", b"MZ\x90\x00", filename="setup.exe")
        vj = vid.json()
        t0 = time.time()
        while vid.ok and time.time() - t0 < 120:
            st = requests.get(f"{BASE}/api/jobs/{vj['job_id']}", timeout=10).json()
            if st["status"] in ("done", "error"):
                break
            time.sleep(1)
        record("one entry point detects the file type", vid.status_code == 202 and vj.get("input_type") == "video"
               and st["status"] == "done" and sk.status_code == 202 and sk.json().get("input_type") == "skeleton"
               and sk.json().get("kind") == "skeleton" and se.status_code == 202
               and se.json().get("input_type") == "sensor" and se.json()["recordings"][0]["format"] == "AndroSensor"
               and no.status_code == 400,
               video=(vid.status_code, vj.get("input_type"), st["status"]),
               skeleton=(sk.status_code, sk.json().get("input_type")),
               sensor=(se.status_code, se.json().get("input_type"), se.json().get("recordings", [{}])[0].get("format")),
               exe=(no.status_code, no.json().get("detail", "")[:60]))
        for j in (vj, sk.json()):
            requests.delete(f"{BASE}/api/jobs/{j['job_id']}", timeout=30)
        for r_ in se.json().get("recordings", []):
            requests.delete(f"{BASE}/api/sensors/{r_['rec_id']}", timeout=30)

        proc.kill(); proc.wait(timeout=30)
        proc = start_server()
        listed = [x["rec_id"] for x in requests.get(f"{BASE}/api/sensors", timeout=10).json()]
        record("sensor recordings survive a restart", rid in listed, listed=listed)
        requests.delete(f"{BASE}/api/sensors/{rid}", timeout=30)
        requests.delete(f"{BASE}/api/jobs/{job['job_id']}", timeout=30)
    finally:
        proc.kill()
        proc.wait(timeout=30)
    print(f"\n{sum(results)}/{len(results)} tests passed  (temp folder {TMP})")


if __name__ == "__main__":
    main()
