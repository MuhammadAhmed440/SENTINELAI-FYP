"""
Step 8 test: movement tracking (Module 3 trajectories: trail, speed,
direction, distance) -- on synthetic people whose true movement is known,
then on real video and a live session. Run from 2_My_Module_M1-M4_M12:
    ..\\1_SENTINELAI_Full_Project\\3_App\\.venv\\Scripts\\python.exe sentinel_runtime\\tests\\test_step8_movement.py

Pass bars, fixed BEFORE the first run:
  synthetic (box 340 px tall = 1.70 m, so 200 px per metre; every box edge
  shakes by +-3 px each frame, like real detector jitter; 30 fps):
    walker 1.4 m/s to the right for 6 s : speed within 10% of 1.4 from 1.5 s on,
                                          distance within 10% of 8.4 m, state walking, arrow "→"
    standing person, 10 s               : distance < 0.3 m, state standing all the time after 1 s
    seated, partly hidden person, 60 s  : distance < 0.5 m (80 px box, edges jump up to 8 px; added later)
    runner 3.5 m/s                       : state running
    walker moving down the picture       : direction "towards camera"
    hidden 3 s, comes back 5 m away      : the jump adds no distance (total within 10% of the walked part)
    same ID jumps 6 m back instantly     : no distance for the jump (total within 15% of 8.4 m; added later)
    ID passed 6.6 m away after 1.5 s     : < 0.5 m (added later)
    walker hidden 1.5 s, same speed      : within 10% of 8.4 m: the hidden part counts (added later)
    walker leaving through bottom edge   : top speed <= 1.5 m/s while the box is clipped (added 20 Oct)
    farther person (box 170 px), 1.4 m/s : speed within 10% (metres don't depend on distance)
  real video (clip J, 2 people, CHAD):
    every person with an ID gets "motion"; the movement summary lists every ID
    in the tracks table; saved and reloaded from the database, the movement is identical
  live (clip J played as a camera, 8 s):
    status() reports movement with a path for at least 1 person; the stream picture is produced
"""
import json
import os
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = tempfile.mkdtemp(prefix="sentinel_move_test_")
os.environ["DATABASE_URL"] = os.environ.get("SENTINEL_TEST_DATABASE_URL") or "sqlite:///" + os.path.join(TMP, "move_test.db").replace("\\", "/")
os.environ["SENTINEL_UPLOAD_DIR"] = os.path.join(TMP, "uploads")
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)

from sentinel_runtime.movement import MovementTracker  # noqa: E402

DATA = os.path.join(HERE, "data")
FPS = 30.0
# the synthetic "picture": wide enough that no synthetic walker leaves it (movement.py ignores
# boxes cut off by the picture's edge; before 20 Oct some walkers here walked out of a 1920 px frame)
SIZE = (4000, 1200)
RESULTS = []


def record(name, passed, **details):
    RESULTS.append(passed)
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: {json.dumps(details)}")


def simulate(path_fn, seconds, box_h=340, jitter=3.0, hidden=None, seed=1):
    """Feeds one synthetic person to a MovementTracker. path_fn(t) -> feet (x, y)
    in pixels; `hidden` = (t0, t1) when they are out of view. Returns per-frame motion."""
    rng = np.random.default_rng(seed)
    mt = MovementTracker()
    out = []
    for k in range(int(seconds * FPS)):
        t = k / FPS
        if hidden and hidden[0] <= t < hidden[1]:
            mt.update(t, [], SIZE)
            continue
        x, y = path_fn(t)
        w = box_h * 0.4
        box = [x - w / 2, y - box_h, x + w / 2, y] + rng.uniform(-jitter, jitter, 4)
        p = {"id": "P001", "box": [float(v) for v in box], "conf": 0.9}
        mt.update(t, [p], SIZE)
        out.append((t, p["motion"]))
    return mt, out


def synthetic():
    ppm = 340 / 1.70   # pixels per metre at box height 340 px
    mt, out = simulate(lambda t: (200 + 1.4 * ppm * t, 800), 6)
    speeds = [m["speed"] for t, m in out if t >= 1.5]
    worst = max(abs(s - 1.4) / 1.4 for s in speeds)
    dist = mt.people["P001"].distance_m
    last = out[-1][1]
    record("walker 1.4 m/s: speed, distance, state, arrow",
           worst <= 0.10 and abs(dist - 8.4) / 8.4 <= 0.10 and last["state"] == "walking" and last["arrow"] == "→",
           worst_speed_error=round(worst, 3), distance_m=round(dist, 2), state=last["state"], arrow=last["arrow"])

    mt, out = simulate(lambda t: (900, 800), 10)
    dist = mt.people["P001"].distance_m
    states = {m["state"] for t, m in out if t >= 1.0}
    record("standing person: jitter adds no distance", dist < 0.3 and states == {"standing"},
           distance_m=round(dist, 3), states=sorted(states))

    # added after demo video 2 showed people sitting at tables gaining ~7 m in 2 minutes:
    # a small (80 px), partly hidden seated person whose box edges jump by up to 8 px
    mt, out = simulate(lambda t: (900, 500), 60, box_h=80, jitter=8.0, seed=7)
    dist = mt.people["P001"].distance_m
    record("seated, partly hidden person (80 px box, 8 px jumps), 60 s: < 0.5 m", dist < 0.5,
           distance_m=round(dist, 3), walking_frames=sum(m["state"] != "standing" for _, m in out))

    _, out = simulate(lambda t: (100 + 3.5 * ppm * t, 800), 4)
    record("runner 3.5 m/s -> running", out[-1][1]["state"] == "running", speed=out[-1][1]["speed"])

    _, out = simulate(lambda t: (900, 400 + 1.2 * ppm * t), 3)
    record("walking down the picture -> towards camera", out[-1][1]["dir"] == "towards camera",
           dir=out[-1][1]["dir"], arrow=out[-1][1]["arrow"])

    # walks 2 s, hidden 3 s while (unseen) moving 5 m, walks 2 s more: only the 2 x 2.8 m seen count
    def path(t):
        x = 200 + 1.4 * ppm * min(t, 2.0)
        if t >= 5.0:
            x = 200 + 1.4 * ppm * 2.0 + 5.0 * ppm + 1.4 * ppm * (t - 5.0)
        return x, 800
    mt, _ = simulate(path, 7, hidden=(2.0, 5.0))
    dist = mt.people["P001"].distance_m
    record("hidden 3 s and back 5 m away: the jump adds no distance", abs(dist - 5.6) / 5.6 <= 0.10,
           distance_m=round(dist, 2), expected=5.6)

    # added after the looping demo video counted its jump back to the start as walking:
    # walks 3 s, then the box is suddenly 6 m back (same ID), walks 3 s more
    def teleport(t):
        x = 1500 + 1.4 * ppm * t
        return (x - 6.0 * ppm if t >= 3.0 else x), 800
    mt, _ = simulate(teleport, 6)
    dist = mt.people["P001"].distance_m
    record("sudden 6 m jump with the same ID (video loop / ID swap) adds no distance",
           abs(dist - 8.4) / 8.4 <= 0.15, distance_m=round(dist, 2), expected=8.4)

    # added after demo video 2: an ID passed between two people 6.6 m apart after 1.5 s unseen
    def handover(t):
        return (300 if t < 2.0 else 300 + 6.6 * ppm), 800
    mt, _ = simulate(handover, 6, hidden=(2.0, 3.5))
    dist = mt.people["P001"].distance_m
    record("ID passed to someone 6.6 m away after 1.5 s unseen adds no distance", dist < 0.5,
           distance_m=round(dist, 2))
    # ... while a real walker hidden 1.5 s behind a car still counts (1.4 m/s all the time)
    mt, _ = simulate(lambda t: (200 + 1.4 * ppm * t, 800), 6, hidden=(2.0, 3.5))
    dist = mt.people["P001"].distance_m
    record("walker hidden 1.5 s behind something: the hidden part still counts", abs(dist - 8.4) / 8.4 <= 0.10,
           distance_m=round(dist, 2), expected=8.4)

    # added 20 Oct after a walker cut off by the picture's bottom edge was labelled 3.5 m/s:
    # someone walks towards the camera at 1.0 m/s until their feet leave the bottom of the picture;
    # the clipped boxes (feet outside, height shrinking) must not produce a fake high speed
    mt = MovementTracker()
    Wd, Hd = SIZE
    top_speed = 0.0
    for k in range(int(8 * FPS)):
        t = k / FPS
        h_box = 300 + 40 * t                       # nearer the camera = taller
        feet = 900 + 1.0 * (h_box / 1.70) * t      # 1.0 m/s down the picture
        box = [1000.0, feet - h_box, 1000.0 + 0.4 * h_box, min(feet, float(Hd))]   # clipped at the bottom
        p = {"id": "P001", "box": box, "conf": 0.9}
        mt.update(t, [p], SIZE)
        top_speed = max(top_speed, p["motion"]["speed"] if p.get("motion") else 0.0)
    record("walker leaving through the bottom edge: no fake speed", top_speed <= 1.5, top_speed=round(top_speed, 2))

    ppm_far = 170 / 1.70
    _, out = simulate(lambda t: (300 + 1.4 * ppm_far * t, 500), 6, box_h=170)
    speeds = [m["speed"] for t, m in out if t >= 1.5]
    worst = max(abs(s - 1.4) / 1.4 for s in speeds)
    record("farther person (half the size): same speed in m/s", worst <= 0.10, worst_speed_error=round(worst, 3))


def real_video_and_live():
    from sentinel_runtime import db
    from sentinel_runtime.live import LiveSession
    from sentinel_runtime.video_pipeline import load_detector, process_video
    db.init_db()
    detector = load_detector()

    clip = os.path.join(DATA, "J_2_003_0_two_people_h264.mp4")
    res = process_video(clip, detector, track=True, pose=False)
    tracked = [p for f in res["frames"] for p in f["people"] if p.get("id")]
    ids_tracks = {t["id"] for t in res["tracks"]}
    ids_move = {r["id"] for r in res["movement"]["people"]}
    record("video: every tracked person has movement",
           all("motion" in p for p in tracked) and ids_tracks == ids_move and len(ids_move) >= 2,
           tracked_boxes=len(tracked), ids=sorted(ids_move),
           people=[{k: r[k] for k in ("id", "distance_m", "avg_speed", "max_speed", "seconds")}
                   for r in res["movement"]["people"]])

    job = "move-test-1"
    db.create_session(job, os.path.basename(clip), res["video"], res["settings"])
    db.save_result(job, res)
    back = db.load_result(job)
    same = json.dumps(back["movement"], sort_keys=True) == json.dumps(res["movement"], sort_keys=True)
    record("video: movement identical after saving and reloading", same,
           saved_people=len(back["movement"]["people"]))

    job = "live-move-test"
    db.create_session(job, "J as camera", None, {}, kind="live")
    s = LiveSession(job, clip, detector, track=True, pose=False)
    s.start()
    time.sleep(8)
    st = s.status()
    s.stop()
    mv = st.get("movement") or {}
    with_path = [pid for pid, m in mv.items() if len(m.get("path", [])) >= 5]
    seq, jpeg = s.hub.latest()
    record("live: status reports movement with a path; picture produced",
           len(with_path) >= 1 and jpeg is not None,
           people=sorted(mv), with_path=with_path, fps=st["fps"],
           sample={pid: {k: m[k] for k in ("speed", "state", "dir", "distance_m")} for pid, m in mv.items()})


def main():
    synthetic()
    real_video_and_live()
    print(f"\n{sum(RESULTS)}/{len(RESULTS)} tests passed")


if __name__ == "__main__":
    main()
