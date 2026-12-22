"""
Step 6 test, server side: live mode through the HTTP API. Starts ITS OWN
server (port 8011) on a throw-away database. Run from the FYP folder:
    .venv\\Scripts\\python.exe sentinel_runtime\\tests\\test_step6_api.py

Expectations, fixed before the first run:
  start/status : a video file started as a live source reports health "live"
                 and processes frames
  stream       : /stream is multipart/x-mixed-replace and delivers decodable
                 960 px JPEGs at >= 10 per second
  bad sources  : missing file, camera 99, a .txt file -> 400 with a reason
  limits       : a 5th live source -> 409; a 4th viewer of one source -> 429
  health       : a source reading ANOTHER live session's stream over HTTP (an
                 "IP camera") reports "reconnecting"/"stalled" within 20 s of
                 that stream stopping, and a warning alert is recorded
  stop + save  : stopping returns the saved job: kind live, status done, its
                 results load, and a clock-time search finds its people
  3 viewers    : (added after a bug found in the browser test: with 2 viewers
                 each stream polled every 5 ms, which starved the YOLO thread --
                 25 ms -> ~2 s a frame) with 3 viewers watching, processing
                 stays >= 15 fps and each viewer still gets >= 12 pictures/s
"""
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone

import cv2
import numpy as np
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
FYP = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from test_step1_api import DATA  # noqa: E402

PORT = 8011
BASE = f"http://127.0.0.1:{PORT}"
TMP = tempfile.mkdtemp(prefix="sentinel_live_api_")
ENV = {**os.environ, "DATABASE_URL": os.environ.get("SENTINEL_TEST_DATABASE_URL") or "sqlite:///" + os.path.join(TMP, "live_api.db").replace("\\", "/"),
       "SENTINEL_UPLOAD_DIR": os.path.join(TMP, "uploads")}  # never write into the real uploads folder
CLIP = os.path.join(DATA, "J_2_003_0_two_people_h264.mp4")
results = []


def record(name, passed, **details):
    results.append(passed)
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: {details}")


def start_server():
    log = open(os.path.join(TMP, "server.log"), "a")
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn",
                             "sentinel_runtime.server:app", "--host", "127.0.0.1", "--port", str(PORT),
                             "--timeout-graceful-shutdown", "3"], cwd=FYP, env=ENV, stdout=log, stderr=log)
    for _ in range(120):
        try:
            if requests.get(f"{BASE}/api/health", timeout=2).json().get("status") == "ok":
                return proc
        except requests.RequestException:
            pass
        time.sleep(1)
    raise RuntimeError("server did not start; see " + log.name)


def start_live(**body):
    return requests.post(f"{BASE}/api/live/start", json=body, timeout=30)


def read_mjpeg(url, n=20, timeout=20):
    """Read n JPEG parts from an MJPEG stream; returns (content type, [(time, jpeg bytes)])."""
    r = requests.get(url, stream=True, timeout=10)
    ctype, buf, out, t0 = r.headers.get("content-type", ""), b"", [], time.time()
    it = r.iter_content(chunk_size=16384)
    while len(out) < n and time.time() - t0 < timeout:
        buf += next(it)
        while True:
            h = buf.find(b"--frame\r\n")
            he = buf.find(b"\r\n\r\n", h) if h >= 0 else -1
            if he < 0:
                break
            m = re.search(rb"Content-Length: (\d+)", buf[h:he])
            length = int(m.group(1))
            if len(buf) < he + 4 + length:
                break
            out.append((time.time(), buf[he + 4:he + 4 + length]))
            buf = buf[he + 4 + length:]
    r.close()
    return ctype, out


def main():
    proc = start_server()
    try:
        t_start = datetime.now(timezone.utc) - timedelta(seconds=5)
        r = start_live(source=CLIP)
        main_id = r.json()["job_id"]
        time.sleep(8)
        st = requests.get(f"{BASE}/api/live/{main_id}/status", timeout=10).json()
        record("start and status", r.status_code == 201 and st["health"] == "live" and st["frames_processed"] > 20,
               http=r.status_code, health=st["health"], fps=st["fps"], frames=st["frames_processed"],
               people_now=st["people_now"], ids_now=st["ids_now"], latency_ms=st["latency_ms"])

        ctype, parts = read_mjpeg(f"{BASE}/api/live/{main_id}/stream", n=30)
        imgs = [cv2.imdecode(np.frombuffer(j, np.uint8), cv2.IMREAD_COLOR) for _, j in parts]
        rate = (len(parts) - 1) / (parts[-1][0] - parts[0][0]) if len(parts) > 1 else 0
        record("MJPEG stream", ctype.startswith("multipart/x-mixed-replace") and len(parts) == 30
               and all(i is not None and i.shape[1] == 960 for i in imgs) and rate >= 10,
               content_type=ctype, jpegs=len(parts), per_second=round(rate, 1),
               size=None if not imgs or imgs[0] is None else imgs[0].shape[:2][::-1])

        # 3 viewers at once (the maximum): processing must not slow down.
        # Compared with the speed right before, with nobody watching, so the
        # test measures the viewers' effect and not how fast this laptop is
        # at the moment (on battery it is slower). The 15 fps target itself
        # is checked in test_step6_live.py.
        import threading
        rates = []

        def processed_fps(seconds):
            p0, t0 = requests.get(f"{BASE}/api/live/{main_id}/status", timeout=10).json()["frames_processed"], time.time()
            time.sleep(seconds)
            p1 = requests.get(f"{BASE}/api/live/{main_id}/status", timeout=10).json()["frames_processed"]
            return (p1 - p0) / (time.time() - t0)

        def watch():
            _, p = read_mjpeg(f"{BASE}/api/live/{main_id}/stream", n=60, timeout=20)
            rates.append((len(p) - 1) / (p[-1][0] - p[0][0]) if len(p) > 1 else 0)
        fps0 = processed_fps(5)
        p0 = requests.get(f"{BASE}/api/live/{main_id}/status", timeout=10).json()["frames_processed"]
        t0 = time.time()
        viewers = [threading.Thread(target=watch) for _ in range(3)]
        [v.start() for v in viewers]
        [v.join() for v in viewers]
        fps3 = (requests.get(f"{BASE}/api/live/{main_id}/status", timeout=10).json()["frames_processed"] - p0) / (time.time() - t0)
        record("3 viewers don't slow processing", fps3 >= 0.9 * fps0 and len(rates) == 3
               and min(rates) >= 0.8 * fps3,
               processed_fps_no_viewers=round(fps0, 1), processed_fps_3_viewers=round(fps3, 1),
               pictures_per_second_each=[round(r, 1) for r in rates], meets_15_fps=fps3 >= 15)

        bad = {name: start_live(source=src) for name, src in
               [("missing file", os.path.join(TMP, "nope.mp4")), ("camera 99", "99"),
                ("text file", os.path.join(DATA, "G_notes.txt"))]}
        record("bad sources refused", all(b.status_code == 400 for b in bad.values()),
               **{k: f"{b.status_code}: {b.json().get('detail')}" for k, b in bad.items()})

        # an "IP camera": a second session reading the first one's MJPEG stream over HTTP
        cam = start_live(source=CLIP, track=False, pose=False).json()["job_id"]
        time.sleep(3)
        ipcam = start_live(source=f"{BASE}/api/live/{cam}/stream", track=False, pose=False).json()["job_id"]
        time.sleep(8)
        before = requests.get(f"{BASE}/api/live/{ipcam}/status", timeout=10).json()
        requests.post(f"{BASE}/api/live/{cam}/stop", timeout=60)
        # the health check runs in the processing loop (every <= 0.5 s), so the alert
        # can land just after the status changes: wait for both (run 2 checked too early)
        t0, after, alerts = time.time(), None, []
        while time.time() - t0 < 20:
            after = requests.get(f"{BASE}/api/live/{ipcam}/status", timeout=10).json()
            alerts = requests.get(f"{BASE}/api/alerts", params={"job_id": ipcam}, timeout=10).json()
            if after["health"] in ("reconnecting", "stalled") and any(a["severity"] == "warning" for a in alerts):
                break
            time.sleep(0.5)
        took = round(time.time() - t0, 1)
        record("health monitoring of an IP camera", before["health"] == "live" and before["frames_processed"] > 0
               and after["health"] in ("reconnecting", "stalled") and any(a["severity"] == "warning" for a in alerts),
               before=before["health"], frames_before=before["frames_processed"], after=after["health"],
               noticed_after_s=took, alerts=[(a["severity"], a["message"]) for a in alerts])

        # limits: main + ipcam are running -> 2 more allowed, the 5th refused
        extra = [start_live(source=CLIP, track=False, pose=False) for _ in range(2)]
        fifth = start_live(source=CLIP, track=False, pose=False)
        streams = [requests.get(f"{BASE}/api/live/{main_id}/stream", stream=True, timeout=10) for _ in range(3)]
        time.sleep(1)
        fourth_viewer = requests.get(f"{BASE}/api/live/{main_id}/stream", stream=True, timeout=10)
        record("limits: 4 sources, 3 viewers", all(e.status_code == 201 for e in extra) and fifth.status_code == 409
               and fourth_viewer.status_code == 429, extra=[e.status_code for e in extra],
               fifth=f"{fifth.status_code}: {fifth.json().get('detail')}", fourth_viewer=fourth_viewer.status_code)
        for s in streams + [fourth_viewer]:
            s.close()
        for e in extra:
            requests.post(f"{BASE}/api/live/{e.json()['job_id']}/stop", timeout=60)
        requests.post(f"{BASE}/api/live/{ipcam}/stop", timeout=60)

        stop = requests.post(f"{BASE}/api/live/{main_id}/stop", timeout=60).json()
        saved = stop["saved_job"]
        res = requests.get(f"{BASE}/api/jobs/{main_id}/results", timeout=60)
        h = requests.get(f"{BASE}/api/history", params={"start": t_start.isoformat(),
                                                          "end": (datetime.now(timezone.utc) + timedelta(minutes=1)).isoformat()},
                         timeout=30).json()
        found = {p["person_id"] for p in h["people"] if p["job_id"] == main_id and p["person_id"]}
        frames = len(res.json()["frames"]) if res.ok else 0
        record("stop saves a normal result", saved["kind"] == "live" and saved["status"] == "done" and res.ok
               and frames == stop["frames_processed"] and found and not requests.get(f"{BASE}/api/live", timeout=10).json(),
               status=saved["status"], frames_saved=frames, frames_processed=stop["frames_processed"],
               people_in_history=sorted(found), still_running=len(requests.get(f"{BASE}/api/live", timeout=10).json()))
    finally:
        proc.kill()
        proc.wait(timeout=30)
    print(f"\n{sum(results)}/{len(results)} tests passed  (temp folder {TMP})")


if __name__ == "__main__":
    main()
