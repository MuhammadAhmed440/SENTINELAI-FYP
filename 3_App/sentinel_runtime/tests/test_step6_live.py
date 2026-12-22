"""
Step 6 test: live mode on its own (no server), on a throw-away database.
A video file stands in for a camera: it is played at its real speed (29.97
fps) and frames are dropped when processing can't keep up, like a real
camera. Run from the FYP folder:
    .venv\\Scripts\\python.exe sentinel_runtime\\tests\\test_step6_live.py

Expectations, fixed before the first run:
  speed      : with 2 people in view (clip J), at least one setting that keeps
               tracking AND body points processes >= 15 frames per second
               (proposal success criterion); every setting is measured and
               reported so the trade-off is visible
  saving     : after stop(), the session is "done", the database holds every
               processed frame's people, and load_result() rebuilds exactly
               what the session processed
  picture    : the shared JPEG decodes and is 960 px wide
  file end   : with loop=False the source reports "ended"
  two cameras: two sessions at once both keep processing frames
"""
import os
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = tempfile.mkdtemp(prefix="sentinel_live_test_")
os.environ["DATABASE_URL"] = os.environ.get("SENTINEL_TEST_DATABASE_URL") or "sqlite:///" + os.path.join(TMP, "live_test.db").replace("\\", "/")
os.environ["SENTINEL_UPLOAD_DIR"] = os.path.join(TMP, "uploads")  # never write into the real uploads folder
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from sentinel_runtime import db  # noqa: E402
from sentinel_runtime.live import LiveSession  # noqa: E402
from sentinel_runtime.video_pipeline import load_detector  # noqa: E402
from test_step1_api import DATA  # noqa: E402
from test_step5_storage import first_difference  # noqa: E402

CLIP = os.path.join(DATA, "J_2_003_0_two_people_h264.mp4")
results = []


def record(name, passed, **details):
    results.append(passed)
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: {details}")


def run_session(det, seconds, **opts):
    job_id = f"live-test-{len(results)}-{opts.get('pose_every', 0)}-{int(time.monotonic())}"
    db.create_session(job_id, "J clip", None, opts, kind="live")
    s = LiveSession(job_id, CLIP, det, **opts)
    s.start()
    time.sleep(3)  # warm-up: tracker/pose models load, first frames
    n0, t0 = len(s.frame_times), time.monotonic()
    time.sleep(seconds)
    n1, t1 = len(s.frame_times), time.monotonic()
    st = s.status()
    s.stop()
    st["slowest_second"] = slowest_second(s.frame_times[n0:n1])
    return job_id, s, st, (n1 - n0) / (t1 - t0)


def slowest_second(times):
    """Frames finished in the slowest whole second (an average can hide slow moments)."""
    if len(times) < 2:
        return 0
    first, last = int(times[0]) + 1, int(times[-1])  # whole seconds only, not the cut-off ends
    counts = [sum(1 for t in times if sec <= t < sec + 1) for sec in range(first, last)]
    return min(counts) if counts else 0


def main():
    db.init_db()
    det = load_detector()

    print("Speed with 2 people in view (clip J, 1920x1080 @ 29.97 fps), 15 s per setting:")
    speeds = {}
    for label, opts in [("detection only", dict(track=False, pose=False)),
                        ("detection + tracking", dict(track=True, pose=False)),
                        ("+ body points every frame", dict(track=True, pose=True, pose_every=1)),
                        ("+ body points every 2nd frame", dict(track=True, pose=True, pose_every=2)),
                        ("+ body points every 3rd frame", dict(track=True, pose=True, pose_every=3))]:
        job_id, s, st, fps = run_session(det, 15, **opts)
        speeds[label] = (fps, st)
        print(f"   {label:32s}: {fps:5.1f} frames/s processed (slowest second: {st['slowest_second']}) | "
              f"delay camera->picture {st['latency_ms']} ms | "
              f"{st['frames_skipped']} of {st['frames_captured']} camera frames skipped | people now {st['people_now']}")
    ok_settings = [k for k, (f, _) in speeds.items() if "body points" in k and f >= 15]
    record("speed target (>= 15 fps with tracking + body points, 2 people)", bool(ok_settings),
           settings_meeting_target=ok_settings,
           fps={k: round(f, 1) for k, (f, _) in speeds.items()})
    # The proposal's 15 fps is a floor, so also check every single second at the
    # live default (body points every 2nd frame), not only the average.
    slow = speeds["+ body points every 2nd frame"][1]["slowest_second"]
    record("no second below 15 frames at the live default (body points every 2nd frame)", slow >= 15,
           slowest_second=slow,
           slowest_by_setting={k: st["slowest_second"] for k, (_, st) in speeds.items()})

    # saving: the last session above (pose every 3rd frame)
    res = db.load_result(job_id)
    sess = db.get_session(job_id)
    with s.lock:
        processed = len(s.frame_times)
    saved_people = sum(len(f["people"]) for f in res["frames"]) if res else -1
    record("live session saved and reloadable", sess.status == "done" and res is not None
           and len(res["frames"]) == processed and saved_people == s.stats["detections"]
           and res["summary"]["frames_read"] == processed and len(res["tracks"]) >= 1,
           status=sess.status, frames=processed, people_saved=saved_people, detections=s.stats["detections"],
           people_ids=[t["id"] for t in res["tracks"]] if res else None)

    # picture + exact reload of what was processed: run a short session and keep its frames
    db.create_session("live-exact", "J clip", None, {}, kind="live")
    s2 = LiveSession("live-exact", CLIP, det, track=True, pose=True, pose_every=2)
    kept = []
    orig_flush = s2._flush

    def keep_flush(hold):  # copy frames as they are written, to compare with the reload
        with s2.lock:
            cut = max(0, len(s2.pending) - hold)
            kept.extend(s2.pending[:cut])
        orig_flush(hold)
    s2._flush = keep_flush
    s2.start()
    time.sleep(8)
    _, jpeg = s2.hub.latest()
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR) if jpeg else None
    record("shared live picture", img is not None and img.shape[1] == 960, size=None if img is None else img.shape[:2][::-1])
    s2.stop()
    back = db.load_result("live-exact")
    for f in back["frames"]:  # "motion" is not stored: it is worked out from the saved positions on loading
        for p in f["people"]:
            p.pop("motion", None)
    diff = first_difference(kept, back["frames"], "frames")
    record("reload equals what was processed", diff is None and len(kept) > 0, frames=len(kept), first_difference=diff)

    # end of file without looping
    db.create_session("live-once", "J clip", None, {}, kind="live")
    s3 = LiveSession("live-once", CLIP, det, track=False, pose=False, loop_file=False)
    s3.start()
    deadline = time.monotonic() + 30
    while s3.health() != "ended" and time.monotonic() < deadline:
        time.sleep(0.5)
    record("file source ends without looping", s3.health() == "ended", health=s3.health(),
           frames=len(s3.frame_times), source_fps=s3.status()["source_fps"])
    s3.stop()

    # two cameras at once
    for jid in ("live-a", "live-b"):
        db.create_session(jid, "J clip", None, {}, kind="live")
    a = LiveSession("live-a", CLIP, det, track=True, pose=True, pose_every=3)
    b = LiveSession("live-b", os.path.join(DATA, "I_2_002_0_h264.mp4"), det, track=True, pose=True, pose_every=3)
    a.start(); b.start()
    time.sleep(3)
    na, nb, t0 = len(a.frame_times), len(b.frame_times), time.monotonic()
    time.sleep(12)
    dt = time.monotonic() - t0
    fa, fb = (len(a.frame_times) - na) / dt, (len(b.frame_times) - nb) / dt
    a.stop(); b.stop()
    record("two live sources at once", fa > 3 and fb > 3, fps_a=round(fa, 1), fps_b=round(fb, 1),
           combined=round(fa + fb, 1), errors=[a.error, b.error])

    print(f"\n{sum(results)}/{len(results)} tests passed  (temp folder {TMP})")


if __name__ == "__main__":
    main()
