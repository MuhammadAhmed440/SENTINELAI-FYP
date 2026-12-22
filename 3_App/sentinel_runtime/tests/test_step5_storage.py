"""
Step 5 test: Module 12 storage on its own (no server). Uses a throw-away
SQLite database in a temp folder, never the real one. Run from FYP:
    .venv\\Scripts\\python.exe sentinel_runtime\\tests\\test_step5_storage.py

Expectations, fixed before the first run:
  round trip     : a result saved and loaded back is IDENTICAL to the original
                   (every frame, box, ID, pose point and summary) for
                   (a) tracking + pose, (b) pre-filter on with tracking and
                   pose off, (c) pose every 3rd frame
  time window    : detections_between returns exactly the detections whose t
                   is inside the window; a person filter returns only them
  absolute time  : history() over a clock-time window finds the people seen
                   in it, with correct first/last times; a later window, none
  restart        : sessions left queued/running are marked as interrupted
  retention      : purge removes old sessions and their files, keeps new ones
  backup         : produces a readable copy with the same row counts
  PostgreSQL     : the schema compiles for PostgreSQL, and postgresql:// URLs
                   are rewritten to the installed psycopg2 driver
"""
import os
import sqlite3
import sys
import tempfile
from datetime import datetime, timedelta, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = tempfile.mkdtemp(prefix="sentinel_db_test_")
os.environ["DATABASE_URL"] = os.environ.get("SENTINEL_TEST_DATABASE_URL") or "sqlite:///" + os.path.join(TMP, "test.db").replace("\\", "/")
os.environ["SENTINEL_UPLOAD_DIR"] = os.path.join(TMP, "uploads")  # never write into the real uploads folder
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)

from sqlalchemy import func, select, update  # noqa: E402
from sqlalchemy.engine import make_url  # noqa: E402
from sqlalchemy.schema import CreateTable  # noqa: E402
from sqlalchemy.dialects import postgresql  # noqa: E402

from sentinel_runtime import db  # noqa: E402
from sentinel_runtime.video_pipeline import load_detector, process_video  # noqa: E402
from test_step1_api import DATA  # noqa: E402

results = []


def record(name, passed, **details):
    results.append(passed)
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: {details}")


def first_difference(a, b, path="result"):
    if type(a) is not type(b) and not (isinstance(a, (int, float)) and isinstance(b, (int, float))):
        return f"{path}: type {type(a).__name__} vs {type(b).__name__}"
    if isinstance(a, dict):
        if set(a) != set(b):
            return f"{path}: keys {sorted(set(a) ^ set(b))}"
        for k in a:
            d = first_difference(a[k], b[k], f"{path}.{k}")
            if d:
                return d
    elif isinstance(a, list):
        if len(a) != len(b):
            return f"{path}: length {len(a)} vs {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            d = first_difference(x, y, f"{path}[{i}]")
            if d:
                return d
    elif a != b:
        return f"{path}: {a!r} vs {b!r}"
    return None


def store(job_id, name, result, started_at=None):
    db.create_session(job_id, name, result["video"], result["settings"], video_path=os.path.join(TMP, job_id + ".mp4"),
                      started_at=started_at)
    open(os.path.join(TMP, job_id + ".mp4"), "wb").close()  # stand-in for the uploaded video file
    return db.save_result(job_id, result)


def main():
    db.init_db()
    print("test database:", db.engine.url)
    det = load_detector()
    t_start = datetime(2026, 10, 1, 14, 0, 0, tzinfo=timezone.utc)

    cases = {
        "a_track_pose": ("A_2_002_0_multi_person.mp4", dict(max_frames=120)),
        "b_prefilter": ("H_4_scene_h264.mp4", dict(use_predetector=True, track=False, pose=False)),
        "c_pose_every3": ("B_3_scene_people.mp4", dict(max_frames=90, pose_every=3)),
    }
    originals = {}
    for job_id, (name, opts) in cases.items():
        res = process_video(os.path.join(DATA, name), det, **opts)
        n = store(job_id, name, res, started_at=t_start if job_id == "a_track_pose" else None)
        back = db.load_result(job_id)
        diff = first_difference(res, back)
        originals[job_id] = res
        record(f"round trip {job_id}", diff is None, detections_saved=n, frames=len(res["frames"]),
               skipped_frames=sum(not f["analyzed"] for f in res["frames"]), first_difference=diff)

    res = originals["a_track_pose"]
    sess, rows = db.detections_between("a_track_pose", 1.0, 2.0)
    want = sum(len(f["people"]) for f in res["frames"] if 1.0 <= f["t"] < 2.0)
    ok_window = len(rows) == want and all(1.0 <= r.t < 2.0 for r in rows)
    pid = res["tracks"][0]["id"]
    _, rows_p = db.detections_between("a_track_pose", person_id=pid)
    want_p = sum(1 for f in res["frames"] for p in f["people"] if p.get("id") == pid)
    record("time window and person filter", ok_window and len(rows_p) == want_p and all(r.person_id == pid for r in rows_p),
           window_rows=len(rows), expected=want, person=pid, person_rows=len(rows_p), person_expected=want_p)

    h = db.history(t_start + timedelta(seconds=1), t_start + timedelta(seconds=2))
    h_people = {r["person_id"] for r in h if r["job_id"] == "a_track_pose"}
    want_people = {p.get("id") for f in res["frames"] if 1.0 <= f["t"] < 2.0 for p in f["people"]}
    times_ok = all(t_start + timedelta(seconds=1) <= datetime.fromisoformat(r["first_seen"]) <= datetime.fromisoformat(r["last_seen"])
                   < t_start + timedelta(seconds=2) for r in h if r["job_id"] == "a_track_pose")
    later = [r for r in db.history(t_start + timedelta(hours=1), t_start + timedelta(hours=2)) if r["job_id"] == "a_track_pose"]
    record("history by clock time", h_people == want_people and times_ok and not later,
           window="14:00:01-14:00:02 UTC", people_found=sorted(map(str, h_people)), expected=sorted(map(str, want_people)),
           times_inside_window=times_ok, later_window_rows=len(later))

    db.create_session("d_stuck_running", "x.mp4", res["video"], res["settings"])
    db.set_status("d_stuck_running", "running")
    n_marked = db.mark_interrupted()
    s = db.get_session("d_stuck_running")
    record("restart marks unfinished jobs", n_marked == 1 and s.status == "error" and "stopped" in s.error,
           marked=n_marked, status=s.status, error=s.error)

    with db.SessionLocal.begin() as ses:  # make one session 40 days old
        ses.execute(update(db.VideoSession).where(db.VideoSession.job_id == "c_pose_every3")
                    .values(created_at=db.utcnow() - timedelta(days=40)))
    removed = db.purge_older_than(30)
    with db.SessionLocal() as ses:
        left = set(ses.scalars(select(db.VideoSession.job_id)).all())
        orphan_dets = ses.scalar(select(func.count()).select_from(db.Detection)
                                 .where(~db.Detection.session_id.in_(select(db.VideoSession.id))))
    record("retention purge", removed == ["c_pose_every3"] and "c_pose_every3" not in left and "a_track_pose" in left
           and orphan_dets == 0 and not os.path.exists(os.path.join(TMP, "c_pose_every3.mp4"))
           and os.path.exists(os.path.join(TMP, "a_track_pose.mp4")),
           removed=removed, sessions_left=sorted(left), orphan_detections=orphan_dets)

    dest = db.backup(os.path.join(TMP, "backups"))
    with db.SessionLocal() as ses:
        counts_live = {t: ses.scalar(select(func.count()).select_from(m))
                       for t, m in (("video_sessions", db.VideoSession), ("detections", db.Detection), ("persons", db.Person))}
    if db.backend_name() == "sqlite":
        con = sqlite3.connect(dest)
        counts_backup = {t: con.execute(f"select count(*) from {t}").fetchone()[0] for t in ("video_sessions", "detections", "persons")}
        con.close()
        ok = counts_backup == counts_live
    else:  # PostgreSQL: the dump must list every table's data (pg_restore --list reads it back)
        import subprocess
        listing = subprocess.run([db._pg_tool("pg_restore"), "--list", str(dest)], capture_output=True, text=True).stdout
        counts_backup = {t: f"TABLE DATA public {t}" in listing for t in ("video_sessions", "detections", "persons")}
        ok = all(counts_backup.values()) and os.path.getsize(dest) > 0
    record("backup", ok, backend=db.backend_name(), backup_file=os.path.basename(str(dest)), backup=counts_backup,
           live=counts_live)

    ddl = "\n".join(str(CreateTable(t.__table__).compile(dialect=postgresql.dialect()))
                    for t in (db.VideoSession, db.Detection, db.Person, db.ActivityEvent, db.Alert, db.SystemConfig))
    os.environ["DATABASE_URL"] = "postgresql://user:pw@localhost:5432/sentinelai"
    url = db.database_url()
    record("PostgreSQL schema and driver", "BYTEA" in ddl and "JSONB" in ddl and "TIMESTAMP WITH TIME ZONE" in ddl
           and url.drivername == "postgresql+psycopg2",
           driver=url.drivername, bytea="BYTEA" in ddl, jsonb="JSONB" in ddl, bigserial="BIGSERIAL" in ddl)

    print(f"\n{sum(results)}/{len(results)} tests passed  (temp folder {TMP})")


if __name__ == "__main__":
    main()
