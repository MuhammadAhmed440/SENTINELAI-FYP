"""
SENTINELAI runtime - Module 12: Data Storage & Retrieval
=========================================================
Saves every analysed video's results so they survive a restart and can be
searched by time.

Database: SQLite file sentinel_runtime/data/sentinel.db by default (no setup
needed). Set the environment variable DATABASE_URL to use PostgreSQL instead,
e.g. postgresql://user:password@localhost:5432/sentinelai -- the same code
runs on both (SQLAlchemy 2.1).

Proposal requirements and how they are met:
  - relational schema for activity events, person identity logs, alert
    history and system configuration:
        video_sessions   one row per analysed video / live session
        detections       one row per person per analysed frame (box,
                         confidence, ID, 33 body points + smoothed copy)
        persons          person identity log: each P-ID per session with
                         first/last seen times
        activity_events, alerts, system_config
                         PROVISIONAL tables for Modules 7-10 (teammates);
                         the fields are a first guess pending their input
  - time-series indexing for fast range queries: every detection carries
    an absolute UTC time `ts` (session start + offset), indexed, so
    "everyone between 14:00 and 15:00" is one index range scan; plus
    (session, t) and (session, person, t) indexes inside a video
  - retention policy: purge_older_than() deletes sessions older than
    RETENTION_DAYS (default 30) together with their uploaded video files
  - anonymisation (partly): people are stored only as P001-style IDs and
    numbers -- no names or face images. NOT anonymised: the uploaded video
    itself (kept until retention or a delete removes it) and the original
    file name, which the user chose. IP-camera passwords are removed from
    stream addresses before anything is stored (live.redact_url)
  - backup: backup() makes a time-stamped snapshot while the app runs:
    a SQLite copy, or pg_dump's custom format on PostgreSQL

Design choices (measured, see docs/RESEARCH_NOTES.md):
  - body points are stored as packed float32 (396 bytes per person), about
    2.5x faster to save and 10x faster to search than JSON text
  - results are written by the single pipeline worker thread after a video
    finishes, so the tracker's back-filled IDs are final when saved
  - SQLAlchemy 2.1 maps "postgresql://" to the psycopg 3 driver, which is
    not installed; URLs are rewritten to use the installed psycopg2
"""
import math
import os
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from sqlalchemy import (URL, BigInteger, Boolean, DateTime, Float, ForeignKey, Index, Integer,
                        JSON, LargeBinary, String, Text, TypeDecorator, UniqueConstraint,
                        create_engine, delete, event, func, insert, select, update)
from sqlalchemy.dialects import postgresql
from sqlalchemy.engine import make_url
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

DATA_DIR = Path(__file__).resolve().parent / "data"
RETENTION_DAYS = float(os.environ.get("SENTINEL_RETENTION_DAYS", "30"))

PK = BigInteger().with_variant(Integer, "sqlite")  # INTEGER on SQLite (autoincrements), BIGSERIAL on PostgreSQL
JSONDoc = JSON(none_as_null=True).with_variant(postgresql.JSONB(none_as_null=True), "postgresql")


def utcnow():
    return datetime.now(timezone.utc)


def as_utc(dt):
    """SQLite gives back naive datetimes; everything stored is UTC."""
    if dt is None:
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


class Points(TypeDecorator):
    """N x `cols` floats <-> packed little-endian float32 bytes (BLOB / BYTEA)."""
    impl = LargeBinary
    cache_ok = True

    def __init__(self, cols, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.cols = cols

    def process_bind_param(self, value, dialect):
        return None if value is None else np.asarray(value, dtype="<f4").reshape(-1, self.cols).tobytes()

    def process_result_value(self, value, dialect):
        return None if value is None else np.frombuffer(value, dtype="<f4").reshape(-1, self.cols)


class Base(DeclarativeBase):
    pass


class VideoSession(Base):
    __tablename__ = "video_sessions"
    id: Mapped[int] = mapped_column(PK, primary_key=True)
    job_id: Mapped[str] = mapped_column(String(32), unique=True)
    kind: Mapped[str] = mapped_column(String(16), default="upload")       # upload | live
    source_name: Mapped[str] = mapped_column(String(255))
    video_path: Mapped[str | None] = mapped_column(String(1024))          # uploaded file, until retention deletes it
    status: Mapped[str] = mapped_column(String(16), default="queued")     # queued | running | done | error
    error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)  # time of frame 0
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    video: Mapped[dict | None] = mapped_column(JSONDoc)                   # width, height, fps, frame_count ...
    settings: Mapped[dict | None] = mapped_column(JSONDoc)
    summary: Mapped[dict | None] = mapped_column(JSONDoc)
    skipped_frames: Mapped[list | None] = mapped_column(JSONDoc)          # frames the Block 1 pre-filter skipped
    frame_times: Mapped[list | None] = mapped_column(JSONDoc)             # live only: t of each processed frame


class Detection(Base):
    __tablename__ = "detections"
    id: Mapped[int] = mapped_column(PK, primary_key=True)
    session_id: Mapped[int] = mapped_column(ForeignKey("video_sessions.id", ondelete="CASCADE"))
    frame_idx: Mapped[int] = mapped_column(Integer)
    t: Mapped[float] = mapped_column(Float)                               # seconds from the session start
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True))        # absolute UTC time
    person_id: Mapped[str | None] = mapped_column(String(8))
    x1: Mapped[float] = mapped_column(Float)
    y1: Mapped[float] = mapped_column(Float)
    x2: Mapped[float] = mapped_column(Float)
    y2: Mapped[float] = mapped_column(Float)
    conf: Mapped[float] = mapped_column(Float)
    pose_tried: Mapped[bool] = mapped_column(Boolean, default=False)      # pose ran on this frame
    keypoints: Mapped[np.ndarray | None] = mapped_column(Points(3))       # 33 x [x, y, visibility]
    keypoints_smooth: Mapped[np.ndarray | None] = mapped_column(Points(2))  # 33 x [x, y]
    __table_args__ = (Index("ix_det_session_t", "session_id", "t"),
                      Index("ix_det_session_person_t", "session_id", "person_id", "t"),
                      Index("ix_det_ts", "ts"))


class Person(Base):
    """Person identity log: one row per P-ID per session."""
    __tablename__ = "persons"
    id: Mapped[int] = mapped_column(PK, primary_key=True)
    session_id: Mapped[int] = mapped_column(ForeignKey("video_sessions.id", ondelete="CASCADE"))
    person_id: Mapped[str] = mapped_column(String(8))
    first_frame: Mapped[int] = mapped_column(Integer)
    last_frame: Mapped[int] = mapped_column(Integer)
    first_ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    last_ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    frames_seen: Mapped[int] = mapped_column(Integer)
    avg_conf: Mapped[float] = mapped_column(Float)
    __table_args__ = (UniqueConstraint("session_id", "person_id"),)


class SensorRecording(Base):
    """One uploaded phone-sensor recording (Module 1 sensor input)."""
    __tablename__ = "sensor_recordings"
    id: Mapped[int] = mapped_column(PK, primary_key=True)
    rec_id: Mapped[str] = mapped_column(String(32), unique=True)
    source_name: Mapped[str] = mapped_column(String(255))      # uploaded file name
    name: Mapped[str] = mapped_column(String(255))             # e.g. "user 33" (WISDM) or the file name
    format: Mapped[str] = mapped_column(String(32))            # AndroSensor, Sensor Logger, ...
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)  # time of t = 0
    start_known: Mapped[bool] = mapped_column(Boolean)         # False: started_at is the upload time
    rate_hz: Mapped[float] = mapped_column(Float)
    samples: Mapped[int] = mapped_column(Integer)
    duration_s: Mapped[float] = mapped_column(Float)
    info: Mapped[dict | None] = mapped_column(JSONDoc)         # channels, segments, labels, warnings
    raw_path: Mapped[str | None] = mapped_column(String(1024)) # the original file, kept until retention


SENSOR_COLUMNS = [f"{ch}_{a}" for ch in ("acc", "lin", "grav", "gyro", "mag") for a in "xyz"]


class SensorSample(Base):
    """Standardised, resampled sensor readings: one row per time step."""
    __tablename__ = "sensor_samples"
    id: Mapped[int] = mapped_column(PK, primary_key=True)
    recording_id: Mapped[int] = mapped_column(ForeignKey("sensor_recordings.id", ondelete="CASCADE"))
    t: Mapped[float] = mapped_column(Float)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    label: Mapped[str | None] = mapped_column(String(32))
    acc_x: Mapped[float | None] = mapped_column(Float)
    acc_y: Mapped[float | None] = mapped_column(Float)
    acc_z: Mapped[float | None] = mapped_column(Float)
    lin_x: Mapped[float | None] = mapped_column(Float)
    lin_y: Mapped[float | None] = mapped_column(Float)
    lin_z: Mapped[float | None] = mapped_column(Float)
    grav_x: Mapped[float | None] = mapped_column(Float)
    grav_y: Mapped[float | None] = mapped_column(Float)
    grav_z: Mapped[float | None] = mapped_column(Float)
    gyro_x: Mapped[float | None] = mapped_column(Float)
    gyro_y: Mapped[float | None] = mapped_column(Float)
    gyro_z: Mapped[float | None] = mapped_column(Float)
    mag_x: Mapped[float | None] = mapped_column(Float)
    mag_y: Mapped[float | None] = mapped_column(Float)
    mag_z: Mapped[float | None] = mapped_column(Float)
    __table_args__ = (Index("ix_sensor_rec_t", "recording_id", "t"), Index("ix_sensor_ts", "ts"))


# --- PROVISIONAL tables for teammates' modules (7 activity, 9 anomaly, 10 alerts, 13 config).
# Created empty so Modules 7-13 have somewhere to write; fields to be agreed with the group.
class ActivityEvent(Base):
    __tablename__ = "activity_events"
    id: Mapped[int] = mapped_column(PK, primary_key=True)
    session_id: Mapped[int | None] = mapped_column(ForeignKey("video_sessions.id", ondelete="CASCADE"))
    person_id: Mapped[str | None] = mapped_column(String(8))
    label: Mapped[str] = mapped_column(String(64))                        # e.g. Walking, Sitting, Falling
    confidence: Mapped[float | None] = mapped_column(Float)
    start_ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    end_ts: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    source: Mapped[str | None] = mapped_column(String(64))                # which module wrote it
    details: Mapped[dict | None] = mapped_column(JSONDoc)


class Alert(Base):
    __tablename__ = "alerts"
    id: Mapped[int] = mapped_column(PK, primary_key=True)
    session_id: Mapped[int | None] = mapped_column(ForeignKey("video_sessions.id", ondelete="CASCADE"))
    person_id: Mapped[str | None] = mapped_column(String(8))
    severity: Mapped[str] = mapped_column(String(16))                     # informational | warning | high | critical
    message: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    acknowledged: Mapped[bool] = mapped_column(Boolean, default=False)
    details: Mapped[dict | None] = mapped_column(JSONDoc)


class SystemConfig(Base):
    __tablename__ = "system_config"
    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    value: Mapped[dict | list | str | float | None] = mapped_column(JSONDoc)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


# --- engine ---------------------------------------------------------------
def database_url():
    raw = os.environ.get("DATABASE_URL")
    if not raw:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        return URL.create("sqlite", database=str(DATA_DIR / "sentinel.db"))
    url = make_url(raw)
    if url.drivername in ("postgresql", "postgres"):  # SQLAlchemy 2.1 would pick psycopg 3 (not installed)
        url = url.set(drivername="postgresql+psycopg2")
    return url


def make_engine(url=None):
    url = url or database_url()
    if url.get_backend_name() == "sqlite":
        engine = create_engine(url, connect_args={"timeout": 30})  # = busy_timeout 30 s

        @event.listens_for(engine, "connect")
        def _sqlite_pragmas(dbapi_con, _record):  # WAL: API reads never block the writer
            cur = dbapi_con.cursor()
            cur.execute("PRAGMA journal_mode=WAL")
            cur.execute("PRAGMA synchronous=NORMAL")
            cur.execute("PRAGMA foreign_keys=ON")
            cur.close()
    else:
        engine = create_engine(url, pool_pre_ping=True)
    return engine


engine = make_engine()
SessionLocal = sessionmaker(engine, expire_on_commit=False)


def init_db():
    Base.metadata.create_all(engine)
    _add_missing_columns()


def _add_missing_columns():
    """Tiny migration: create_all() makes missing TABLES but never adds new
    COLUMNS to existing ones, so an older database gets them added here
    (all added columns are nullable, so existing rows stay valid)."""
    from sqlalchemy import inspect, text
    insp = inspect(engine)
    with engine.begin() as con:
        for table in Base.metadata.sorted_tables:
            if not insp.has_table(table.name):
                continue
            have = {c["name"] for c in insp.get_columns(table.name)}
            for col in table.columns:
                if col.name not in have and col.nullable:
                    col_type = col.type.compile(dialect=engine.dialect)
                    con.execute(text(f'ALTER TABLE {table.name} ADD COLUMN "{col.name}" {col_type}'))


def backend_name():
    return engine.url.get_backend_name()


# --- writing ----------------------------------------------------------------
def create_session(job_id, source_name, video, settings, kind="upload", video_path=None, started_at=None):
    now = utcnow()
    if started_at is not None:  # always UTC: SQLite drops offsets, which would shift every time search
        started_at = as_utc(started_at)
    with SessionLocal.begin() as s:
        row = VideoSession(job_id=job_id, kind=kind, source_name=source_name, video_path=video_path,
                           status="queued", created_at=now, started_at=started_at or now,
                           video=video, settings=settings)
        s.add(row)
    return row.id


def set_status(job_id, status, error=None):
    with SessionLocal.begin() as s:
        values = {"status": status, "error": error}
        if status in ("done", "error"):
            values["finished_at"] = utcnow()
        s.execute(update(VideoSession).where(VideoSession.job_id == job_id).values(**values))


def save_frames(session_id, started_at, frames, batch=5000):
    """Write every person in `frames` (process_video's format) as detection rows."""
    started_at = as_utc(started_at)
    rows = []
    for f in frames:
        ts = started_at + timedelta(seconds=f["t"])
        for p in f["people"]:
            rows.append(dict(session_id=session_id, frame_idx=f["i"], t=f["t"], ts=ts,
                             person_id=p.get("id"), x1=p["box"][0], y1=p["box"][1], x2=p["box"][2],
                             y2=p["box"][3], conf=p["conf"], pose_tried="pose" in p,
                             keypoints=p.get("pose"), keypoints_smooth=p.get("pose_smooth")))
    stmt = insert(Detection).execution_options(render_nulls=True)  # one batch even with NULLs
    for i in range(0, len(rows), batch):
        with SessionLocal.begin() as s:
            s.execute(stmt, rows[i:i + batch])
    return len(rows)


def _person_rows(session_id, started_at, tracks):
    return [dict(session_id=session_id, person_id=t["id"], first_frame=t["first_frame"],
                 last_frame=t["last_frame"], first_ts=started_at + timedelta(seconds=t["first_t"]),
                 last_ts=started_at + timedelta(seconds=t["last_t"]), frames_seen=t["frames_seen"],
                 avg_conf=t["avg_conf"]) for t in tracks]


def save_result(job_id, result):
    """Store a finished process_video() result and mark the session done."""
    with SessionLocal() as s:
        sess = s.scalar(select(VideoSession).where(VideoSession.job_id == job_id))
    started_at = as_utc(sess.started_at)
    n = save_frames(sess.id, started_at, result["frames"])
    persons = _person_rows(sess.id, started_at, result.get("tracks", []))
    with SessionLocal.begin() as s:
        if persons:
            s.execute(insert(Person), persons)
        s.execute(update(VideoSession).where(VideoSession.id == sess.id).values(
            status="done", finished_at=utcnow(), video=result["video"], settings=result["settings"],
            summary=result["summary"], skipped_frames=[f["i"] for f in result["frames"] if not f["analyzed"]]))
    return n


def session_ids(job_id):
    """(database id, start time) of a session -- what live sessions need to write rows."""
    with SessionLocal() as s:
        sess = s.scalar(select(VideoSession).where(VideoSession.job_id == job_id))
        return sess.id, as_utc(sess.started_at)


def finish_live(job_id, video, settings, summary, frame_times, tracks, error=None):
    """Close a live session: its detections were already written while it ran;
    add the people log and the summary, and mark it done. `error` keeps the
    reason if processing hit a problem, so the saved session doesn't look
    complete when it isn't."""
    sid, started_at = session_ids(job_id)
    with SessionLocal.begin() as s:
        persons = _person_rows(sid, started_at, tracks)
        if persons:
            s.execute(insert(Person), persons)
        s.execute(update(VideoSession).where(VideoSession.id == sid).values(
            status="done", finished_at=utcnow(), video=video, settings=settings, summary=summary,
            frame_times=frame_times, skipped_frames=[], error=error))


def set_started(job_id, started_at):
    """A live session's real start (its first frame), set once the camera thread starts."""
    with SessionLocal.begin() as s:
        s.execute(update(VideoSession).where(VideoSession.job_id == job_id).values(started_at=as_utc(started_at)))


def discard_detections(job_id):
    """Remove half-written results of a video that failed, so they don't show up in searches."""
    with SessionLocal.begin() as s:
        sid = s.scalar(select(VideoSession.id).where(VideoSession.job_id == job_id))
        if sid is not None:
            s.execute(delete(Detection).where(Detection.session_id == sid))
            s.execute(delete(Person).where(Person.session_id == sid))


def referenced_files():
    """Every upload file some database row still points to (normalised paths)."""
    with SessionLocal() as s:
        paths = list(s.scalars(select(VideoSession.video_path).where(VideoSession.video_path.is_not(None))))
        paths += list(s.scalars(select(SensorRecording.raw_path).where(SensorRecording.raw_path.is_not(None))))
    return {os.path.normcase(os.path.abspath(p)) for p in paths}


def add_alert(session_id, severity, message, details=None):
    """Record an event for the alert module (Module 10) to deliver, e.g. a camera
    that stopped sending frames (Module 1: source health monitoring)."""
    with SessionLocal.begin() as s:
        s.add(Alert(session_id=session_id, severity=severity, message=message,
                    created_at=utcnow(), details=details))


def alerts_for(session_id):
    with SessionLocal() as s:
        return s.scalars(select(Alert).where(Alert.session_id == session_id).order_by(Alert.id)).all()


# --- reading ----------------------------------------------------------------
def _round_points(arr, decimals):
    return [[round(float(v), d) for v, d in zip(row, decimals)] for row in arr]


def detection_to_person(d, tracking_on):
    """A detections row back into process_video's per-person dict."""
    p = {"box": [d.x1, d.y1, d.x2, d.y2], "conf": d.conf}
    if tracking_on:
        p["id"] = d.person_id
    if d.pose_tried:
        p["pose"] = None if d.keypoints is None else _round_points(d.keypoints, (1, 1, 2))
        if d.keypoints_smooth is not None:
            p["pose_smooth"] = _round_points(d.keypoints_smooth, (1, 1))
    return p


def get_session(job_id):
    with SessionLocal() as s:
        return s.scalar(select(VideoSession).where(VideoSession.job_id == job_id))


def list_sessions(limit=50):
    with SessionLocal() as s:
        return s.scalars(select(VideoSession).order_by(VideoSession.created_at.desc()).limit(limit)).all()


def load_result(job_id):
    """Rebuild the full process_video() result for a finished session from the database."""
    with SessionLocal() as s:
        sess = s.scalar(select(VideoSession).where(VideoSession.job_id == job_id))
        if sess is None or sess.status != "done":
            return None
        dets = s.scalars(select(Detection).where(Detection.session_id == sess.id)
                         .order_by(Detection.frame_idx, Detection.id)).all()
        persons = s.scalars(select(Person).where(Person.session_id == sess.id)).all()
    fps, n = sess.video["fps"], sess.summary["frames_read"]
    skipped = set(sess.skipped_frames or [])
    # a video file has a fixed frame rate; a live session stores each frame's own time
    times = sess.frame_times or [round(i / fps, 3) for i in range(n)]
    frames = [{"i": i, "t": times[i], "analyzed": i not in skipped, "people": []} for i in range(n)]
    tracking_on = sess.settings.get("tracking") is not None
    for d in dets:
        frames[d.frame_idx]["people"].append(detection_to_person(d, tracking_on))
    # same rounding as video_pipeline.summarize_people (uploads) / live.LiveSession (live)
    t_of = (lambda i: times[i]) if sess.frame_times else (lambda i: i / fps)
    tracks = [{"id": p.person_id, "first_frame": p.first_frame, "last_frame": p.last_frame,
               "frames_seen": p.frames_seen, "avg_conf": p.avg_conf,
               "first_t": round(t_of(p.first_frame), 2), "last_t": round(t_of(p.last_frame), 2),
               "seconds_seen": round(p.frames_seen / fps, 2)}
              for p in sorted(persons, key=lambda p: int(p.person_id[1:]))]
    movement = None
    if tracking_on:  # Module 3 trajectories: worked out again from the stored positions
        from .movement import movement_from_frames
        size = (sess.video["width"], sess.video["height"]) if sess.video.get("width") else None
        movement = movement_from_frames(frames, size)
    return {"video": sess.video, "settings": sess.settings, "summary": sess.summary,
            "frames": frames, "tracks": tracks, "movement": movement}


def detections_between(job_id, t0=None, t1=None, person_id=None):
    """Detections inside one session, optionally limited to a time window (seconds) or a person."""
    with SessionLocal() as s:
        sess = s.scalar(select(VideoSession).where(VideoSession.job_id == job_id))
        if sess is None:
            return None
        q = select(Detection).where(Detection.session_id == sess.id)
        if t0 is not None:
            q = q.where(Detection.t >= t0)
        if t1 is not None:
            q = q.where(Detection.t < t1)
        if person_id is not None:
            q = q.where(Detection.person_id == person_id)
        return sess, s.scalars(q.order_by(Detection.t, Detection.id)).all()


def history(start, end):
    """Everyone seen between two absolute UTC times, across all sessions:
    one row per (session, person) with their first/last time in the window."""
    start, end = as_utc(start), as_utc(end)  # compare in UTC (SQLite drops offsets)
    q = (select(VideoSession.job_id, VideoSession.source_name, VideoSession.status, Detection.person_id,
                func.min(Detection.ts), func.max(Detection.ts), func.count())
         .join(VideoSession, VideoSession.id == Detection.session_id)
         .where(Detection.ts >= start, Detection.ts < end)
         .group_by(VideoSession.job_id, VideoSession.source_name, VideoSession.status, Detection.person_id)
         .order_by(func.min(Detection.ts)))
    # status: a live camera that is still running already has rows here, but
    # can only be opened once it is stopped and saved
    with SessionLocal() as s:
        return [{"job_id": j, "source_name": src, "status": st, "person_id": pid,
                 "first_seen": as_utc(a).isoformat(), "last_seen": as_utc(b).isoformat(), "detections": c}
                for j, src, st, pid, a, b, c in s.execute(q)]


# --- sensor recordings ------------------------------------------------------
def save_sensor_recording(rec_id, source_name, recording, raw_path=None, batch=20000):
    """Store one sensors.Recording (its details and every resampled sample)."""
    now = utcnow()
    started = recording.start_utc or now
    summary = recording.summary()
    with SessionLocal.begin() as s:
        row = SensorRecording(rec_id=rec_id, source_name=source_name, name=recording.name,
                              format=recording.format, created_at=now, started_at=started,
                              start_known=recording.start_utc is not None, rate_hz=recording.rate_hz,
                              samples=summary["samples"], duration_s=summary["duration_s"],
                              info={k: summary[k] for k in ("channels", "segments", "labels", "warnings",
                                                            "data_seconds")},
                              raw_path=raw_path)
        s.add(row)
        s.flush()
        sid = row.id
    rows = []
    for i, t in enumerate(recording.t):
        r = {"recording_id": sid, "t": round(float(t), 4), "ts": started + timedelta(seconds=float(t)),
             "label": recording.labels[i] if recording.labels else None}
        for col in SENSOR_COLUMNS:
            ch, axis = col.split("_")
            v = recording.data[ch][i, "xyz".index(axis)] if ch in recording.data else math.nan
            r[col] = None if math.isnan(v) else round(float(v), 5)
        rows.append(r)
    stmt = insert(SensorSample).execution_options(render_nulls=True)
    for i in range(0, len(rows), batch):
        with SessionLocal.begin() as s:
            s.execute(stmt, rows[i:i + batch])
    return sid


def sensor_view(r):
    return {"rec_id": r.rec_id, "source_name": r.source_name, "name": r.name, "format": r.format,
            "created_at": as_utc(r.created_at).isoformat(), "started_at": as_utc(r.started_at).isoformat(),
            "start_known": r.start_known, "rate_hz": r.rate_hz, "samples": r.samples,
            "duration_s": r.duration_s, **(r.info or {})}


def list_sensor_recordings(limit=50):
    with SessionLocal() as s:
        return s.scalars(select(SensorRecording).order_by(SensorRecording.created_at.desc(),
                                                          SensorRecording.id).limit(limit)).all()


def get_sensor_recording(rec_id):
    with SessionLocal() as s:
        return s.scalar(select(SensorRecording).where(SensorRecording.rec_id == rec_id))


def sensor_samples(rec_id, t0=None, t1=None, max_points=None):
    """Samples of one recording, optionally a time window, optionally thinned for a chart."""
    with SessionLocal() as s:
        rec = s.scalar(select(SensorRecording).where(SensorRecording.rec_id == rec_id))
        if rec is None:
            return None, []
        q = select(SensorSample).where(SensorSample.recording_id == rec.id)
        if t0 is not None:
            q = q.where(SensorSample.t >= t0)
        if t1 is not None:
            q = q.where(SensorSample.t < t1)
        rows = s.scalars(q.order_by(SensorSample.t)).all()
    if max_points and len(rows) > max_points:
        step = math.ceil(len(rows) / max_points)
        rows = rows[::step]
    return rec, rows


def delete_sensor_recording(rec_id):
    with SessionLocal.begin() as s:
        rec = s.scalar(select(SensorRecording).where(SensorRecording.rec_id == rec_id))
        if rec is None:
            return None
        s.execute(delete(SensorSample).where(SensorSample.recording_id == rec.id))
        s.execute(delete(SensorRecording).where(SensorRecording.id == rec.id))
        return rec.raw_path or ""


# --- housekeeping ---------------------------------------------------------
def delete_session(job_id):
    """Remove one session's rows (and return its video path so the caller can delete the file)."""
    with SessionLocal.begin() as s:
        sess = s.scalar(select(VideoSession).where(VideoSession.job_id == job_id))
        if sess is None:
            return None
        for model in (Detection, Person, ActivityEvent, Alert):
            s.execute(delete(model).where(model.session_id == sess.id))
        s.execute(delete(VideoSession).where(VideoSession.id == sess.id))
        return sess.video_path or ""


def purge_older_than(days=RETENTION_DAYS):
    """Retention policy: delete sessions (rows first, then their video files) older than `days`."""
    cutoff = utcnow() - timedelta(days=days)
    with SessionLocal() as s:
        # finished sessions only: a live camera running longer than the retention
        # period must not be deleted from under itself
        old = s.scalars(select(VideoSession.job_id).where(VideoSession.created_at < cutoff,
                                                          VideoSession.status.in_(("done", "error")))).all()
        old_sensors = s.scalars(select(SensorRecording.rec_id).where(SensorRecording.created_at < cutoff)).all()
    removed = []
    for rec_id in old_sensors:  # sensor recordings follow the same policy
        path = delete_sensor_recording(rec_id)
        if path:
            try:
                os.remove(path)
            except (FileNotFoundError, PermissionError):
                pass
        removed.append(rec_id)
    for job_id in old:
        path = delete_session(job_id)
        if path:
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
            except PermissionError:  # open elsewhere on Windows; it stays an orphan file for now
                pass
        removed.append(job_id)
    return removed


def mark_interrupted():
    """At start-up: sessions left queued/running by a previous run can never finish."""
    with SessionLocal.begin() as s:
        r = s.execute(update(VideoSession).where(VideoSession.status.in_(("queued", "running")))
                      .values(status="error", error="The server stopped before this video finished.",
                              finished_at=utcnow()))
        return r.rowcount


def _pg_tool(name):
    """Full path of a PostgreSQL program (pg_dump / pg_restore), or None."""
    import glob
    import shutil
    found = shutil.which(name)
    if found:
        return found
    hits = sorted(glob.glob(rf"C:\Program Files\PostgreSQL\*\bin\{name}.exe"),
                  key=lambda p: int(p.split("\\")[-3]) if p.split("\\")[-3].isdigit() else 0)
    return hits[-1] if hits else None


def backup(dest_dir=None):
    """A time-stamped snapshot of the database (proposal: "backup and recovery
    procedures with versioned snapshots"). SQLite: a consistent copy of the
    file. PostgreSQL: pg_dump in its custom format (restore with pg_restore).
    The password, if any, goes to pg_dump through its environment, never on
    the command line or in a log."""
    if backend_name() == "sqlite":
        return backup_sqlite(dest_dir)
    import subprocess
    tool = _pg_tool("pg_dump")
    if tool is None:
        raise RuntimeError("pg_dump was not found; install the PostgreSQL command-line tools.")
    url = engine.url
    dest_dir = Path(dest_dir or DATA_DIR / "backups")
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"sentinel_{url.database}_{utcnow().strftime('%Y%m%d_%H%M%S')}.dump"
    env = dict(os.environ)
    if url.password:
        env["PGPASSWORD"] = url.password
    args = [tool, "-Fc", "-f", str(dest), "-h", url.host or "localhost", "-p", str(url.port or 5432),
            "-U", url.username or "postgres", url.database]
    p = subprocess.run(args, env=env, capture_output=True, text=True, timeout=600)
    if p.returncode != 0:
        raise RuntimeError(f"pg_dump failed: {p.stderr.strip()[:300]}")
    return dest


def backup_sqlite(dest_dir=None):
    """Consistent copy of the SQLite database, safe while the app is running."""
    if backend_name() != "sqlite":
        raise RuntimeError("backup_sqlite only works for SQLite; use pg_dump for PostgreSQL.")
    # next to the database actually in use (a test database's backups stay with it)
    dest_dir = Path(dest_dir or Path(engine.url.database).parent / "backups")
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"sentinel_{utcnow().strftime('%Y%m%d_%H%M%S')}.db"
    raw = engine.raw_connection()
    try:
        target = sqlite3.connect(dest)
        with target:
            raw.driver_connection.backup(target)
        target.close()
    finally:
        raw.close()
    return dest
