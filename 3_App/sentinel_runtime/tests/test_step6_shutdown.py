"""
Step 6 test: closing the server while a browser is watching a live view.
uvicorn waits for open connections before shutting down, and a live MJPEG
stream never ends by itself, so without launch.Server's fix it would hang.
Runs the real launcher's Server class in this process, on port 8012 and a
throw-away database. Run from the FYP folder:
    .venv\\Scripts\\python.exe sentinel_runtime\\tests\\test_step6_shutdown.py

Expectation, fixed before the first run: with a live source running and a
viewer connected, the server stops within 6 s of being told to, and the live
session is saved as "done" (its frames written) -- not left "running".
"""
import os
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = tempfile.mkdtemp(prefix="sentinel_shutdown_test_")
os.environ["DATABASE_URL"] = os.environ.get("SENTINEL_TEST_DATABASE_URL") or "sqlite:///" + os.path.join(TMP, "shutdown.db").replace("\\", "/")
os.environ["SENTINEL_UPLOAD_DIR"] = os.path.join(TMP, "uploads")  # never write into the real uploads folder
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)

import requests  # noqa: E402
import uvicorn  # noqa: E402

from sentinel_runtime.launch import Server  # noqa: E402
from test_step1_api import DATA  # noqa: E402

BASE = "http://127.0.0.1:8012"


def main():
    server = Server(uvicorn.Config("sentinel_runtime.server:app", host="127.0.0.1", port=8012,
                                   timeout_graceful_shutdown=3, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(120):
        try:
            if requests.get(f"{BASE}/api/health", timeout=2).json().get("status") == "ok":
                break
        except requests.RequestException:
            pass
        time.sleep(1)
    job_id = requests.post(f"{BASE}/api/live/start", json={"source": os.path.join(DATA, "J_2_003_0_two_people_h264.mp4")},
                           timeout=30).json()["job_id"]
    time.sleep(5)
    viewer = requests.get(f"{BASE}/api/live/{job_id}/stream", stream=True, timeout=10)
    reader = threading.Thread(target=lambda: [None for _ in viewer.iter_content(16384)], daemon=True)
    reader.start()  # a "browser" that keeps watching
    time.sleep(2)

    t0 = time.monotonic()
    server.should_exit = True  # what Ctrl+C / closing the window does
    thread.join(timeout=30)
    took = time.monotonic() - t0

    from sentinel_runtime import db
    s = db.get_session(job_id)
    with db.SessionLocal() as ses:
        from sqlalchemy import func, select
        rows = ses.scalar(select(func.count()).select_from(db.Detection).where(db.Detection.session_id == s.id))
    passed = not thread.is_alive() and took <= 6 and s.status == "done" and rows > 0
    print(f"[{'PASS' if passed else 'FAIL'}] shutdown with a live viewer: "
          f"{{'stopped': {not thread.is_alive()}, 'seconds': {took:.1f}, 'live_session_status': '{s.status}', "
          f"'frames_saved': {(s.summary or {}).get('frames_read')}, 'detection_rows': {rows}}}")
    print(f"\n{int(passed)}/1 tests passed  (temp folder {TMP})")


if __name__ == "__main__":
    main()
