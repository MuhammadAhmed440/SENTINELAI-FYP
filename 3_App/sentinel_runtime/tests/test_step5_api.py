"""
Step 5 test, server side: results are saved to the database and survive a
restart. This test starts and restarts ITS OWN server (port 8010) on a
throw-away SQLite database, so the real database is never touched.
Run from the FYP folder (nothing else needs to be running):
    .venv\\Scripts\\python.exe sentinel_runtime\\tests\\test_step5_api.py

Expectations, fixed before the first run:
  persistence  : after a server restart the finished job is still listed as
                 done and its results are IDENTICAL to before the restart
  interrupted  : a job still running when the server stops is reported as an
                 error ("server stopped ...") after the restart, not "running"
  detections   : /detections with a time window or person returns exactly the
                 matching people from the results
  history      : with recorded_at=14:00:00Z, a 14:00:01-14:00:02 search finds
                 the people seen 1-2 s into the video; 15:00-16:00 finds none
  file gone    : if the uploaded file is missing, frames answer 410 (results stay)
  delete       : DELETE removes the job (then 404) and its uploaded file
  storage      : /storage reports SQLite and counts; /admin/backup makes a copy
"""
import os
import subprocess
import sys
import tempfile
import time

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
FYP = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from test_step1_api import DATA  # noqa: E402

PORT = 8010
BASE = f"http://127.0.0.1:{PORT}"
TMP = tempfile.mkdtemp(prefix="sentinel_api_db_")
ENV = {**os.environ, "DATABASE_URL": os.environ.get("SENTINEL_TEST_DATABASE_URL") or "sqlite:///" + os.path.join(TMP, "api_test.db").replace("\\", "/"),
       "SENTINEL_UPLOAD_DIR": os.path.join(TMP, "uploads")}  # never write into the real uploads folder
UPLOADS = ENV["SENTINEL_UPLOAD_DIR"]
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


def stop_server(proc):
    proc.kill()  # like closing the window: no graceful shutdown
    proc.wait(timeout=30)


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
    proc = start_server()
    try:
        job = wait_done(upload("A_2_002_0_multi_person.mp4", max_seconds=3,
                               recorded_at="2026-10-01T14:00:00Z").json()["job_id"])
        before = requests.get(f"{BASE}/api/jobs/{job['job_id']}/results", timeout=60).json()
        # a long job that will still be running when the server is killed
        long_id = upload("I_2_002_0_h264.mp4").json()["job_id"]
        for _ in range(60):
            if requests.get(f"{BASE}/api/jobs/{long_id}", timeout=10).json()["status"] == "running":
                break
            time.sleep(1)
        time.sleep(3)
        stop_server(proc)

        proc = start_server()
        jid = job["job_id"]
        listed = {j["job_id"]: j["status"] for j in requests.get(f"{BASE}/api/jobs", timeout=10).json()}
        after = requests.get(f"{BASE}/api/jobs/{jid}/results", timeout=60).json()
        frame = requests.get(f"{BASE}/api/jobs/{jid}/frames/10.jpg", timeout=30)
        record("results survive a restart", listed.get(jid) == "done" and after == before
               and frame.status_code == 200 and frame.headers["content-type"] == "image/jpeg",
               listed_status=listed.get(jid), identical=after == before, frame_http=frame.status_code,
               people_saved=sum(len(f["people"]) for f in after["frames"]))

        long_job = requests.get(f"{BASE}/api/jobs/{long_id}", timeout=10).json()
        record("interrupted job reported after restart", long_job["status"] == "error"
               and "stopped" in (long_job["error"] or ""), status=long_job["status"], error=long_job["error"])

        win = requests.get(f"{BASE}/api/jobs/{jid}/detections", params={"t0": 1, "t1": 2}, timeout=30).json()
        want = sum(len(f["people"]) for f in before["frames"] if 1 <= f["t"] < 2)
        pid = before["tracks"][0]["id"]
        per = requests.get(f"{BASE}/api/jobs/{jid}/detections", params={"person": pid}, timeout=30).json()
        want_p = sum(1 for f in before["frames"] for p in f["people"] if p.get("id") == pid)
        ok = (win["count"] == want and all(1 <= d["t"] < 2 for d in win["detections"])
              and per["count"] == want_p and all(d["id"] == pid for d in per["detections"])
              and win["detections"][0]["time"].startswith("2026-10-01T14:00:01"))
        record("detections by time window and person", ok, window_count=win["count"], expected=want,
               person=pid, person_count=per["count"], person_expected=want_p,
               first_time=win["detections"][0]["time"])

        h = requests.get(f"{BASE}/api/history", params={"start": "2026-10-01T14:00:01Z",
                                                          "end": "2026-10-01T14:00:02Z"}, timeout=30).json()
        none = requests.get(f"{BASE}/api/history", params={"start": "2026-10-01T15:00:00Z",
                                                             "end": "2026-10-01T16:00:00Z"}, timeout=30).json()
        want_people = {p.get("id") for f in before["frames"] if 1 <= f["t"] < 2 for p in f["people"]}
        got_people = {r["person_id"] for r in h["people"] if r["job_id"] == jid}
        bad = requests.get(f"{BASE}/api/history", params={"start": "2026-10-01T15:00:00Z",
                                                            "end": "2026-10-01T14:00:00Z"}, timeout=30)
        record("history by clock time", got_people == want_people and none["count"] == 0 and bad.status_code == 400,
               people=sorted(map(str, got_people)), later_window=none["count"], reversed_window_http=bad.status_code)

        info = requests.get(f"{BASE}/api/storage", timeout=10).json()
        bk = requests.post(f"{BASE}/api/admin/backup", timeout=60)
        expected_backend = "postgresql" if ENV["DATABASE_URL"].startswith("postgresql") else "sqlite"
        record("storage info and backup", info["backend"] == expected_backend and info["sessions"] >= 2
               and info["detections"] == sum(len(f["people"]) for f in before["frames"])
               and bk.status_code == 200 and os.path.exists(bk.json()["backup"]),
               storage=info, backup_http=bk.status_code)

        # a FINISHED job whose uploaded file disappears (e.g. retention) -> frames 410, results still there
        short_id = wait_done(upload("C_2_003_0_no_people.mp4", max_seconds=1).json()["job_id"])["job_id"]
        video_file = next(os.path.join(UPLOADS, f) for f in os.listdir(UPLOADS) if f.startswith(short_id))
        os.remove(video_file)
        gone = requests.get(f"{BASE}/api/jobs/{short_id}/frames/0.jpg", timeout=10)
        still = requests.get(f"{BASE}/api/jobs/{short_id}/results", timeout=30)
        record("missing video file -> 410", gone.status_code == 410 and still.status_code == 200,
               frame_http=gone.status_code, detail=gone.json().get("detail"), results_http=still.status_code)
        requests.delete(f"{BASE}/api/jobs/{short_id}", timeout=30)

        files_before = [f for f in os.listdir(UPLOADS) if f.startswith(jid)]
        d = requests.delete(f"{BASE}/api/jobs/{jid}", timeout=30)
        after_del = requests.get(f"{BASE}/api/jobs/{jid}", timeout=10)
        files_after = [f for f in os.listdir(UPLOADS) if f.startswith(jid)]
        record("delete removes results and file", d.status_code == 200 and after_del.status_code == 404
               and files_before and not files_after, delete_http=d.status_code, get_after_http=after_del.status_code,
               file_before=files_before, file_after=files_after)
        requests.delete(f"{BASE}/api/jobs/{long_id}", timeout=30)
        leftovers = [f for f in os.listdir(UPLOADS) if f.startswith((jid, long_id, short_id))]
        record("no test files left in uploads", not leftovers, leftovers=leftovers)
    finally:
        stop_server(proc)
    print(f"\n{sum(results)}/{len(results)} tests passed  (temp folder {TMP})")


if __name__ == "__main__":
    main()
