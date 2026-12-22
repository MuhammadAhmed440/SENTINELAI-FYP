"""
SENTINELAI runtime - backend API server
========================================
Start it by double-clicking "Start SENTINELAI.bat", or (from the FYP folder):
    .venv\\Scripts\\python.exe -m sentinel_runtime.launch
The launcher closes open live views when you press Ctrl+C. Plain uvicorn
also works, but give it a shutdown time limit so an open live view can't
hold it up:
    .venv\\Scripts\\python.exe -m uvicorn sentinel_runtime.server:app --port 8000 --timeout-graceful-shutdown 3

How a video flows through it:
  1. The frontend sends a video      -> POST /api/videos?filename=clip.mp4
     (the request body is the raw file bytes)
  2. The backend saves it, checks it really is a video, records a session
     in the database (Module 12), puts a job in the queue and answers
     straight away with a job_id. A long video can take minutes, so the
     page never sits waiting on one request.
  3. One worker thread runs Modules 2-4 on the video (video_pipeline.py)
     and, when it finishes, saves every detection to the database.
  4. The frontend polls GET /api/jobs/{job_id} for progress, then fetches
     GET /api/jobs/{job_id}/results for the per-frame results.
  5. The web page (GET /) plays the user's own video and draws the results
     on top. If the browser can't play the file's format, the page shows
     GET /api/jobs/{job_id}/frames/{i}.jpg instead -- frames the backend
     reads from the uploaded file and draws on itself.

Everything finished is stored in the database, so results, the list of
past videos and time searches (GET /api/history) survive a restart.
"""
import asyncio
import json
import math
import os
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone

import cv2
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import db
from .live import LiveSession, redact_url, source_kind, validate_source
from .video_pipeline import (ALLOWED_EXTENSIONS, FrameReader, InvalidVideo, device_label,
                             draw_people, load_detector, probe_video,
                             process_video)

HERE = os.path.dirname(os.path.abspath(__file__))
# SENTINEL_UPLOAD_DIR lets tests use a throw-away folder instead of the real one
UPLOAD_DIR = os.environ.get("SENTINEL_UPLOAD_DIR") or os.path.join(HERE, "uploads")
MAX_UPLOAD_BYTES = 2 * 1024 ** 3  # 2 GB; the largest CHAD clip is ~0.5 GB
ORPHAN_AGE_S = 3600               # unreferenced upload files older than this are removed by the clean-up

STATE = {"detector": None}
# Progress of videos that are queued or being processed right now. Finished
# videos live in the database; JOBS only adds the live frame counter.
JOBS = {}
JOBS_LOCK = threading.Lock()
# The last few finished results, so the page doesn't wait for a database
# rebuild every time it asks again.
RESULTS = OrderedDict()
RESULTS_LOCK = threading.Lock()
MAX_CACHED_RESULTS = 3
# Open video readers for the frame viewer, newest last.
READERS = OrderedDict()
READERS_LOCK = threading.Lock()
MAX_OPEN_READERS = 4
# A single worker: the GPU model processes one uploaded video at a time, the
# rest wait in line instead of fighting over the 6 GB of GPU memory.
EXECUTOR = ThreadPoolExecutor(max_workers=1)
# Live cameras/streams (Module 1 live mode), by job id. Each has its own
# threads; they share the YOLO model through video_pipeline.GPU_LOCK.
LIVE = {}
LIVE_LOCK = threading.Lock()
MAX_LIVE = 4                 # the earlier Block 2 capacity plan assumed 4 camera streams (not the proposal)
MAX_VIEWERS = 3              # browsers allow only 6 connections per site; leave room for the page
STREAMS_STOP = threading.Event()  # set at shutdown so open MJPEG streams end and the server can exit
SHUTDOWN = threading.Event()      # set at shutdown so a video being processed stops early


def _close_readers(job_id=None):
    with READERS_LOCK:
        for jid in [job_id] if job_id else list(READERS):
            reader = READERS.pop(jid, None)
            if reader:
                reader.close()


def _sweep_orphans():
    """Remove upload files nothing refers to any more (a cancelled upload, or a
    file Windows wouldn't let go of when it was deleted). Only files older
    than ORPHAN_AGE_S, so an upload in progress is never touched."""
    used = db.referenced_files()
    removed = 0
    for folder in (UPLOAD_DIR, os.path.join(UPLOAD_DIR, "sensors")):
        if not os.path.isdir(folder):
            continue
        for name in os.listdir(folder):
            p = os.path.join(folder, name)
            if (os.path.isfile(p) and os.path.normcase(os.path.abspath(p)) not in used
                    and time.time() - os.path.getmtime(p) > ORPHAN_AGE_S):
                try:
                    os.remove(p)
                    removed += 1
                except OSError:
                    pass  # still in use: try again next time
    return removed


def _purge():
    _close_readers()  # Windows can't delete a video file that a reader still has open
    removed = db.purge_older_than()
    _sweep_orphans()
    return removed


async def _daily_purge():
    while True:
        await asyncio.sleep(24 * 3600)
        try:
            await asyncio.to_thread(_purge)
        except Exception as e:  # a failed clean-up must not stop all future ones
            print(f"Daily clean-up failed (will retry tomorrow): {type(e).__name__}: {e}")


@asynccontextmanager
async def lifespan(app):
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    db.init_db()
    db.mark_interrupted()                  # sessions a previous run left unfinished
    await asyncio.to_thread(_purge)        # retention policy, at start-up and then daily
    purge_task = asyncio.create_task(_daily_purge())
    STATE["detector"] = load_detector()    # loaded once, reused for every video
    yield
    purge_task.cancel()
    SHUTDOWN.set()       # a video being processed stops at its next frame
    STREAMS_STOP.set()
    with LIVE_LOCK:
        sessions = list(LIVE.values())
    for s in sessions:                     # save what the live cameras recorded
        await asyncio.to_thread(s.stop)
    EXECUTOR.shutdown(wait=False, cancel_futures=True)
    _close_readers()


app = FastAPI(title="SENTINELAI runtime", lifespan=lifespan)

LOCAL_NAMES = {"127.0.0.1", "localhost", "::1"}


def _local_only_problem(headers, method):
    """Why a request must be refused, or None. Any website the user has open
    could otherwise send requests to this app (uploads, deletes, live cameras),
    and a "DNS rebinding" site could even read the answers."""
    from urllib.parse import urlsplit
    host = urlsplit("//" + headers.get("host", "")).hostname or ""
    if host.lower() not in LOCAL_NAMES:
        return "Requests must be addressed to this computer (127.0.0.1 or localhost)."
    origin = headers.get("origin")
    if origin is not None:
        if origin == "null" or (urlsplit(origin).hostname or "").lower() not in LOCAL_NAMES:
            if method not in ("GET", "HEAD", "OPTIONS"):
                return "Requests from other websites are not allowed."
    return None


class LocalOnly:
    """Plain ASGI middleware (Starlette's BaseHTTPMiddleware would break the
    disconnect detection the live MJPEG streams rely on)."""

    def __init__(self, inner):
        self.inner = inner

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
            problem = _local_only_problem(headers, scope["method"])
            if problem:
                from fastapi.responses import JSONResponse
                await JSONResponse({"detail": problem}, status_code=403)(scope, receive, send)
                return
        await self.inner(scope, receive, send)


app.add_middleware(LocalOnly)


def _iso(dt):
    dt = db.as_utc(dt)
    return dt.isoformat() if dt else None


def _update(job_id, **fields):
    with JOBS_LOCK:
        JOBS[job_id].update(fields)


def _session_view(s):
    """A database session row as the frontend sees a job."""
    summary = s.summary or {}
    return {"job_id": s.job_id, "kind": s.kind, "status": s.status, "filename": s.source_name,
            "video": s.video, "frames_total": (s.video or {}).get("frame_count"),
            "frames_done": summary.get("frames_read", 0), "created_at": _iso(s.created_at),
            "started_at": _iso(s.started_at), "finished_at": _iso(s.finished_at), "error": s.error,
            "settings": s.settings if s.status == "done" else None,
            "summary": s.summary if s.status == "done" else None,
            "video_available": bool(s.video_path) and os.path.exists(s.video_path)}


def _public(job_id):
    """The job as the frontend sees it: live progress while it runs, the
    database record once it has finished. None if there is no such job."""
    with JOBS_LOCK:
        live = dict(JOBS[job_id]) if job_id in JOBS else None
    if live and live["status"] in ("queued", "running"):
        live.pop("path", None)
        return live
    s = db.get_session(job_id)
    if s is None:
        return None
    view = _session_view(s)
    with LIVE_LOCK:
        session = LIVE.get(job_id)
    if session is not None and not session.finished:  # a live camera that is still running
        view["live"] = session.status()
        view["frames_done"] = view["live"]["frames_processed"]
    return view


def _get_job_or_404(job_id):
    job = _public(job_id)
    if job is None:
        raise HTTPException(404, f"No job with id '{job_id}'.")
    return job


def _result(job_id):
    """A finished result from the cache or rebuilt from the database."""
    with RESULTS_LOCK:
        if job_id in RESULTS:
            RESULTS.move_to_end(job_id)
            return RESULTS[job_id]
    result = db.load_result(job_id)
    if result is not None:
        _cache_result(job_id, result)
    return result


def _cache_result(job_id, result):
    with RESULTS_LOCK:
        RESULTS[job_id] = result
        RESULTS.move_to_end(job_id)
        while len(RESULTS) > MAX_CACHED_RESULTS:
            RESULTS.popitem(last=False)


def _run_job(job_id, path, use_predetector, max_frames, track, pose, pose_every):
    _update(job_id, status="running")
    try:
        db.set_status(job_id, "running")
        result = process_video(
            path, STATE["detector"], use_predetector=use_predetector,
            max_frames=max_frames, track=track, pose=pose, pose_every=pose_every,
            progress_cb=lambda n: _update(job_id, frames_done=n), cancel_event=SHUTDOWN)
        db.save_result(job_id, result)  # Module 12: every detection, the people log, the summary
        _cache_result(job_id, result)
        _update(job_id, status="done", frames_done=result["summary"]["frames_read"])
    except Exception as e:  # report it to the user instead of dying silently
        if isinstance(e, InvalidVideo):
            msg = str(e)
        elif SHUTDOWN.is_set():
            msg = "The server stopped before this video finished."
        else:
            msg = f"Processing failed: {type(e).__name__}: {e}"
        _update(job_id, status="error", error=msg)
        try:
            db.discard_detections(job_id)  # half-saved rows must not show up in time searches
            db.set_status(job_id, "error", msg)
        except Exception:
            pass  # the database itself is failing; mark_interrupted() fixes the row at next start


def _reader_for(job_id, path):
    with READERS_LOCK:
        if job_id in READERS:
            READERS.move_to_end(job_id)
            return READERS[job_id]
        reader = FrameReader(path)
        READERS[job_id] = reader
        while len(READERS) > MAX_OPEN_READERS:
            _, oldest = READERS.popitem(last=False)
            oldest.close()
        return reader


# This same file runs both apps. The full project (1_SENTINELAI_Full_Project) also
# has the sensor-HAR pages (M Sudais's modules, folder har/); the module-only
# copy (2_My_Module_M1-M4_M12) has just the video page and the live camera page.
STATIC = os.path.join(HERE, "static")
if os.path.isdir(os.path.join(HERE, "har")):
    from .har.routes import router as har_router
    PAGES = {"/": "home.html", "/video": "index.html", "/camera": "camera.html", "/har": "har.html",
             "/live-sensor": "live.html", "/model": "model.html", "/report": "report.html"}
    app.include_router(har_router)
else:
    PAGES = {"/": "index.html", "/camera": "camera.html"}
if os.path.isdir(os.path.join(STATIC, "assets")):
    app.mount("/assets", StaticFiles(directory=os.path.join(STATIC, "assets")), name="assets")


def _page_route(path, file):
    def page():
        return FileResponse(os.path.join(STATIC, file), headers={"Cache-Control": "no-store"})
    app.add_api_route(path, page, methods=["GET"], include_in_schema=False)


for _path, _file in PAGES.items():
    _page_route(_path, _file)


@app.get("/api/health")
def health():
    det = STATE["detector"]
    device_name = device_label(det) if det is not None else None
    return {"status": "ok" if det else "loading",
            "model": getattr(det, "weights_name", None),
            "device": str(det.device) if det else None,
            "device_name": device_name,
            "database": db.backend_name()}


@app.post("/api/videos", status_code=202)
async def upload_video(request: Request,
                       filename: str = Query(..., description="Original file name, used for its extension"),
                       use_predetector: bool = False,
                       max_frames: int | None = Query(None, ge=1),
                       max_seconds: float | None = Query(None, gt=0, le=7 * 24 * 3600,
                                                         description="Analyse only the first N seconds"),
                       track: bool = Query(True, description="Give each person a P001-style ID (Module 3)"),
                       pose: bool = Query(True, description="Find 33 body points per person (Module 4)"),
                       pose_every: int = Query(1, ge=1, le=30, description="Run pose on every Nth analysed frame"),
                       recorded_at: datetime | None = Query(
                           None, description="When the video's first frame was recorded (ISO 8601; "
                                             "no offset = UTC). Defaults to the upload time.")):
    ext = os.path.splitext(filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, f"Unsupported file type '{ext or '(none)'}'. "
                                 f"Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}.")

    job_id = uuid.uuid4().hex[:12]
    path = os.path.join(UPLOAD_DIR, job_id + ext)  # never trust the user's name as a path
    size, kept = 0, False
    try:
        with open(path, "wb") as f:
            async for chunk in request.stream():
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(413, "The file is larger than 2 GB.")
                f.write(chunk)
        if size == 0:
            raise HTTPException(400, "The uploaded file is empty.")
        try:
            video = await asyncio.to_thread(probe_video, path)  # OpenCV work: off the event loop
        except InvalidVideo as e:
            raise HTTPException(400, str(e))

        if max_seconds:  # turn "first N seconds" into a frame count using this video's own frame rate
            limit = math.ceil(max_seconds * video["fps"])
            max_frames = min(max_frames, limit) if max_frames else limit
        if recorded_at is not None:  # store UTC: SQLite would silently drop any other offset
            recorded_at = (recorded_at.replace(tzinfo=timezone.utc) if recorded_at.tzinfo is None
                           else recorded_at.astimezone(timezone.utc))
        frames_total = video["frame_count"] or None
        if max_frames and frames_total:
            frames_total = min(frames_total, max_frames)
        requested = {"use_predetector": use_predetector, "max_frames": max_frames, "track": track,
                     "pose": pose, "pose_every": pose_every}
        await asyncio.to_thread(db.create_session, job_id, os.path.basename(filename), video, requested,
                                video_path=path, started_at=recorded_at)
        kept = True
    finally:  # any failure -- bad file, closed tab, full disk -- leaves no file behind
        if not kept and os.path.exists(path):
            os.remove(path)
    with JOBS_LOCK:
        JOBS[job_id] = {
            "job_id": job_id, "kind": "upload", "status": "queued",
            "filename": os.path.basename(filename), "size_bytes": size,
            "video": video, "frames_total": frames_total, "frames_done": 0,
            "created_at": datetime.now(timezone.utc).isoformat(), "error": None, "path": path,
        }
    EXECUTOR.submit(_run_job, job_id, path, use_predetector, max_frames, track, pose, pose_every)
    return _public(job_id)


@app.get("/api/jobs")
def list_jobs(limit: int = Query(50, ge=1, le=500)):
    """Newest first: videos being processed now, then everything in the database."""
    return [_public(s.job_id) for s in db.list_sessions(limit)]


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    return _get_job_or_404(job_id)


@app.get("/api/jobs/{job_id}/results")
def get_results(job_id: str):
    job = _get_job_or_404(job_id)
    if job["status"] == "error":
        raise HTTPException(422, job["error"])
    if job["status"] != "done":
        raise HTTPException(409, f"Job is still '{job['status']}'; results are not ready yet.")
    result = _result(job_id)
    if result is None:
        raise HTTPException(500, "The results could not be loaded from the database.")
    # Encoded HERE (this sync endpoint runs in a worker thread). Returning the
    # dict would make FastAPI encode tens of MB on the event loop and freeze
    # every other request, including the live streams, while it does.
    return Response(json.dumps(result), media_type="application/json")


@app.get("/api/jobs/{job_id}/detections")
def get_detections(job_id: str,
                   t0: float | None = Query(None, ge=0, description="From this many seconds into the video"),
                   t1: float | None = Query(None, gt=0, description="Up to (not including) this many seconds"),
                   person: str | None = Query(None, description="Only this person, e.g. P003")):
    """Detections of one video straight from the database, filtered by time and/or person."""
    _get_job_or_404(job_id)
    sess, rows = db.detections_between(job_id, t0, t1, person)
    st = sess.settings or {}
    # a finished session stores the pipeline settings ("tracking"); a running live
    # session still holds the request's settings ("track")
    tracking_on = st.get("tracking") is not None or bool(st.get("track"))
    body = {"job_id": job_id, "count": len(rows),
            "detections": [{"frame": d.frame_idx, "t": d.t, "time": _iso(d.ts),
                            **db.detection_to_person(d, tracking_on)} for d in rows]}
    return Response(json.dumps(body), media_type="application/json")  # encoded in this worker thread


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str):
    """Delete a video's results and its uploaded file (e.g. for privacy)."""
    job = _get_job_or_404(job_id)
    if job["status"] in ("queued", "running"):
        raise HTTPException(409, "This video is still being processed; delete it once it has finished.")
    _close_readers(job_id)
    s = db.get_session(job_id)
    if s.video_path and os.path.exists(s.video_path):
        try:  # the file FIRST: if Windows won't release it, nothing is deleted and the user can retry
            os.remove(s.video_path)
        except PermissionError:
            raise HTTPException(409, "The video file is still in use (is it playing in another tab?). "
                                     "Close it and try again.")
    with RESULTS_LOCK:
        RESULTS.pop(job_id, None)
    with JOBS_LOCK:
        JOBS.pop(job_id, None)
    db.delete_session(job_id)
    return {"deleted": job_id}


NO_VIDEO_MESSAGE = ("This result has no video file any more (it was deleted or moved, or the session was a "
                    "live camera, which isn't recorded); only the results remain.")


@app.get("/api/jobs/{job_id}/video")
def get_video(job_id: str):
    """The uploaded video file itself, so a saved result can be replayed later
    (supports seeking: Starlette's FileResponse answers HTTP range requests)."""
    _get_job_or_404(job_id)
    s = db.get_session(job_id)
    if not s.video_path or not os.path.exists(s.video_path):
        raise HTTPException(410, NO_VIDEO_MESSAGE)
    return FileResponse(s.video_path, media_type="video/mp4" if s.video_path.endswith(".mp4") else None,
                        filename=s.source_name, content_disposition_type="inline")


@app.get("/api/jobs/{job_id}/frames/{index}.jpg")
def get_frame(job_id: str, index: int, boxes: bool = True, skeletons: bool = True, smooth: bool = True,
              trails: bool = True):
    """One frame of the uploaded video, read from the file on the backend,
    with the model's boxes, skeletons and movement trails for that frame drawn on it."""
    job = _get_job_or_404(job_id)
    if job["status"] != "done":
        raise HTTPException(409, f"Job is still '{job['status']}'; frames are not ready yet.")
    s = db.get_session(job_id)
    skeleton_only = s.kind == "skeleton"  # no video: draw the skeletons on a blank picture
    if not skeleton_only and (not s.video_path or not os.path.exists(s.video_path)):
        raise HTTPException(410, NO_VIDEO_MESSAGE)
    frames = _result(job_id)["frames"]
    if not 0 <= index < len(frames):
        raise HTTPException(404, f"Frame {index} is outside 0..{len(frames) - 1}.")
    if skeleton_only:
        import numpy as np
        frame = np.full((s.video["height"], s.video["width"], 3), 24, np.uint8)
    else:
        frame = _reader_for(job_id, s.video_path).read(index)
    if frame is None:
        raise HTTPException(500, f"Frame {index} could not be read from the video file.")
    paths = None
    if boxes and trails:
        from .movement import trails_at
        paths = trails_at(frames, index)
    img = draw_people(frame, frames[index]["people"] if boxes else [], skeletons=skeletons, smoothed=smooth,
                      trails=paths)
    ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return Response(jpg.tobytes(), media_type="image/jpeg",
                    headers={"Cache-Control": "max-age=3600"})


@app.get("/api/history")
def get_history(start: datetime = Query(..., description="From (ISO 8601; no offset = UTC)"),
                end: datetime = Query(..., description="Up to (ISO 8601; no offset = UTC)")):
    """Everyone seen between two clock times, across all saved videos."""
    # compare in UTC: SQLite would silently drop any other offset and shift the window
    start = start.astimezone(timezone.utc) if start.tzinfo else start.replace(tzinfo=timezone.utc)
    end = end.astimezone(timezone.utc) if end.tzinfo else end.replace(tzinfo=timezone.utc)
    if end <= start:
        raise HTTPException(400, "'end' must be after 'start'.")
    rows = db.history(start, end)
    return {"start": start.isoformat(), "end": end.isoformat(), "count": len(rows), "people": rows}


@app.get("/api/storage")
def storage_info():
    """Where results are kept and how much is stored."""
    from sqlalchemy import func, select
    with db.SessionLocal() as s:
        counts = {name: s.scalar(select(func.count()).select_from(model))
                  for name, model in (("sessions", db.VideoSession), ("detections", db.Detection),
                                      ("people", db.Person), ("sensor_recordings", db.SensorRecording))}
    info = {"backend": db.backend_name(), "retention_days": db.RETENTION_DAYS, **counts}
    if db.backend_name() == "sqlite":
        path = db.engine.url.database
        info["file"] = path
        # in WAL mode new data sits in the -wal file until a checkpoint, so count both
        size = sum(os.path.getsize(p) for p in (path, path + "-wal") if os.path.exists(p))
        info["size_mb"] = round(size / 1048576, 1)
    return info


@app.post("/api/admin/backup")
def backup():
    """A time-stamped snapshot of the database, safe while the app is running
    (SQLite: a copy of the file; PostgreSQL: pg_dump)."""
    try:
        dest = db.backup()
    except RuntimeError as e:
        raise HTTPException(500, str(e))
    return {"backup": str(dest), "size_mb": round(os.path.getsize(dest) / 1048576, 1)}


# --- live cameras and streams (Module 1 live mode) --------------------------
class LiveStart(BaseModel):
    source: str = Field(..., description='Camera number ("0"), rtsp:// or http:// address, or a video file path')
    track: bool = True
    pose: bool = True
    pose_every: int = Field(2, ge=1, le=30, description="Body points on every Nth processed frame")
    target_fps: float | None = Field(None, gt=0, le=60, description="Process at most this many frames a second")
    loop: bool = Field(True, description="For a video file: start again at the end")


def _live_or_404(job_id):
    with LIVE_LOCK:
        session = LIVE.get(job_id)
    if session is None:
        raise HTTPException(404, f"No live source with id '{job_id}' is running.")
    return session


@app.post("/api/live/start", status_code=201)
def live_start(body: LiveStart):
    problem = validate_source(body.source)
    if problem:
        raise HTTPException(400, problem)
    with LIVE_LOCK:
        running = [s for s in LIVE.values() if not s.finished]
        if len(running) >= MAX_LIVE:
            raise HTTPException(409, f"{MAX_LIVE} live sources are already running; stop one first.")
        job_id = "live-" + uuid.uuid4().hex[:8]
        source = body.source.strip()
        shown = redact_url(source)  # an IP camera's password is never stored or shown
        name = f"Camera {source}" if source_kind(source) == "camera" else (
            shown if source_kind(source) == "url" else os.path.basename(source))
        db.create_session(job_id, name, None, {**body.model_dump(), "source": shown}, kind="live")
        db.set_status(job_id, "running")
        try:  # building it loads models onto the GPU, which can fail (e.g. out of GPU memory)
            session = LiveSession(job_id, source, STATE["detector"], track=body.track, pose=body.pose,
                                  pose_every=body.pose_every, target_fps=body.target_fps, loop_file=body.loop)
        except Exception as e:
            db.set_status(job_id, "error", f"The live source could not be started: {type(e).__name__}: {e}")
            raise HTTPException(500, f"The live source could not be started: {type(e).__name__}: {e}")
        LIVE[job_id] = session
    session.start()  # opening the camera happens in its own thread, never here
    return session.status()


def _windows_camera_names():
    """Camera names Windows knows about (for the page; the numbers below are what to use)."""
    if os.name != "nt":
        return []
    import subprocess
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "Get-CimInstance Win32_PnPEntity | Where-Object { $_.PNPClass -in 'Camera','Image' -and "
             "$_.Status -eq 'OK' } | ForEach-Object { $_.Name }"],
            capture_output=True, text=True, timeout=8)
        return [n.strip() for n in out.stdout.splitlines() if n.strip()]
    except Exception:
        return []


DEMO_VIDEO_DIRS = [os.path.join(HERE, "..", "..", "2_Demo_Files", "Videos"),                  # full project
                   os.path.join(HERE, "..", "..", "1_SENTINELAI_Full_Project", "2_Demo_Files", "Videos")]  # module copy


@app.get("/api/demo-videos")
def demo_videos():
    """Recorded videos that can be played as if they were a live camera (no camera needed)."""
    seen, videos = set(), []
    for d in DEMO_VIDEO_DIRS:
        d = os.path.realpath(d)
        if d in seen or not os.path.isdir(d):
            continue
        seen.add(d)
        for name in sorted(os.listdir(d)):
            if os.path.splitext(name)[1].lower() in ALLOWED_EXTENSIONS:
                videos.append({"name": os.path.splitext(name)[0].replace("_", " "), "path": os.path.join(d, name)})
    return {"videos": videos}


@app.get("/api/cameras")
def list_cameras(max_index: int = Query(3, ge=0, le=9)):
    """Which camera numbers work on this computer: each one is opened for a
    moment and one picture read (the camera light blinks). A camera a running
    live session already uses is reported as "in use" and not opened."""
    with LIVE_LOCK:
        busy = {s.source for s in LIVE.values() if not s.finished and s.kind == "camera"}
    cameras = []
    for i in range(max_index + 1):
        if str(i) in busy:
            cameras.append({"index": i, "status": "in use"})
            continue
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        try:
            ok, frame = cap.read() if cap.isOpened() else (False, None)
        finally:
            cap.release()
        if ok and frame is not None:
            cameras.append({"index": i, "status": "ok", "width": frame.shape[1], "height": frame.shape[0]})
    return {"cameras": cameras, "windows_names": _windows_camera_names()}


@app.get("/api/live")
def live_list():
    with LIVE_LOCK:
        sessions = [s for s in LIVE.values() if not s.finished]
    return [s.status() for s in sessions]


@app.get("/api/live/{job_id}/status")
def live_status(job_id: str):
    return _live_or_404(job_id).status()


@app.post("/api/live/{job_id}/stop")
async def live_stop(job_id: str):
    """Stop a live source; everything it recorded is saved as a normal result."""
    session = _live_or_404(job_id)
    status = await asyncio.to_thread(session.stop)  # writes the last detections; may take a second
    with LIVE_LOCK:
        LIVE.pop(job_id, None)
    return {**status, "saved_job": _public(job_id)}


_PART = b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n"


async def _mjpeg(session):
    """One browser's MJPEG stream. Only reads already-encoded JPEGs (never
    blocks the event loop); the await is where a closed tab cancels it.
    Every picture is sent, evenly spaced at the average processing rate,
    and the stream never falls more than 2 pictures behind."""
    loop = asyncio.get_running_loop()
    new_picture = asyncio.Event()  # set by the processing thread when a picture is ready
    session.hub.add_waiter(loop, new_picture)
    session.viewers += 1
    try:
        last, next_send = -1, 0.0
        while not STREAMS_STOP.is_set() and not session.finished:
            pending, interval = session.hub.newer_than(last)
            if not pending:  # sleep until a picture is published (re-check every 0.5 s for stop/shutdown)
                new_picture.clear()
                pending, interval = session.hub.newer_than(last)
                if not pending:
                    try:
                        await asyncio.wait_for(new_picture.wait(), timeout=0.5)
                    except asyncio.TimeoutError:
                        pass
                    continue
            wait = next_send - loop.time()
            if wait > 0:  # keep pictures evenly spaced
                await asyncio.sleep(wait)
                continue
            seq, jpeg = pending[-2] if len(pending) > 2 else pending[0]
            last = seq
            next_send = loop.time() + 0.85 * interval
            yield (_PART % len(jpeg)) + jpeg + b"\r\n"
    finally:
        session.hub.remove_waiter(loop, new_picture)
        session.viewers -= 1


@app.get("/api/live/{job_id}/stream")
async def live_stream(job_id: str):
    """The annotated live picture as MJPEG: show it with <img src=...>."""
    session = _live_or_404(job_id)
    if session.viewers >= MAX_VIEWERS:
        raise HTTPException(429, f"This live view already has {MAX_VIEWERS} viewers.")
    return StreamingResponse(_mjpeg(session), media_type="multipart/x-mixed-replace; boundary=frame",
                             headers={"Cache-Control": "no-store, no-cache, must-revalidate", "Pragma": "no-cache"})


@app.get("/api/alerts")
def list_alerts(job_id: str | None = Query(None, description="Only this session's alerts"),
                limit: int = Query(100, ge=1, le=1000)):
    """Events recorded for the alert module (Module 10), e.g. a camera that
    stopped sending frames. Newest first."""
    from sqlalchemy import select
    with db.SessionLocal() as s:
        q = select(db.Alert, db.VideoSession.job_id).join(
            db.VideoSession, db.VideoSession.id == db.Alert.session_id, isouter=True)
        if job_id:
            q = q.where(db.VideoSession.job_id == job_id)
        rows = s.execute(q.order_by(db.Alert.id.desc()).limit(limit)).all()
    return [{"id": a.id, "job_id": jid, "severity": a.severity, "message": a.message,
             "created_at": _iso(a.created_at), "acknowledged": a.acknowledged, "details": a.details}
            for a, jid in rows]


# --- sensor and skeleton files (rest of Module 1) ---------------------------
SENSOR_DIR = os.path.join(UPLOAD_DIR, "sensors")
MAX_FILE_BYTES = 200 * 1024 ** 2  # sensor/skeleton files are small; 200 MB is generous


async def _read_body(request, limit):
    chunks, size = [], 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > limit:
            raise HTTPException(413, f"The file is larger than {limit // 1024 ** 2} MB.")
        chunks.append(chunk)
    return b"".join(chunks)


@app.post("/api/sensors", status_code=201)
async def upload_sensors(request: Request,
                         filename: str = Query(..., description="Original file name (.csv, .txt or .zip)"),
                         utc_offset_minutes: int = Query(0, ge=-14 * 60, le=14 * 60,
                                                         description="The phone's time zone, e.g. 300 for Pakistan"),
                         rate_hz: float = Query(20.0, ge=1, le=500, description="Resample to this many samples a second")):
    """A phone-sensor recording: recognised, standardised, resampled and saved."""
    from .sensors import SensorFileError, parse_sensor_file
    ext = os.path.splitext(filename)[1].lower()
    if ext not in (".csv", ".txt", ".zip"):
        raise HTTPException(400, "Sensor files must be .csv, .txt or .zip.")
    raw = await _read_body(request, MAX_FILE_BYTES)
    tz = timezone(timedelta(minutes=utc_offset_minutes))
    try:
        recs = await asyncio.to_thread(parse_sensor_file, raw, filename, tz, rate_hz)
    except SensorFileError as e:
        raise HTTPException(400, str(e))
    os.makedirs(SENSOR_DIR, exist_ok=True)
    raw_path = os.path.join(SENSOR_DIR, uuid.uuid4().hex[:12] + ext)  # never the user's name as a path
    with open(raw_path, "wb") as f:   # the original file, kept until the retention policy removes it
        f.write(raw)
    saved = []
    for rec in recs:
        rec_id = "sens-" + uuid.uuid4().hex[:8]
        await asyncio.to_thread(db.save_sensor_recording, rec_id, os.path.basename(filename), rec, raw_path)
        saved.append(db.sensor_view(db.get_sensor_recording(rec_id)))
    return {"recordings": saved}


@app.get("/api/sensors")
def list_sensors(limit: int = Query(50, ge=1, le=500)):
    return [db.sensor_view(r) for r in db.list_sensor_recordings(limit)]


@app.get("/api/sensors/{rec_id}")
def get_sensor(rec_id: str):
    r = db.get_sensor_recording(rec_id)
    if r is None:
        raise HTTPException(404, f"No sensor recording '{rec_id}'.")
    return db.sensor_view(r)


@app.get("/api/sensors/{rec_id}/samples")
def get_sensor_samples(rec_id: str, t0: float | None = Query(None, ge=0), t1: float | None = Query(None, gt=0),
                       max_points: int | None = Query(None, ge=10, le=200000,
                                                      description="Thin out evenly to about this many (for charts)")):
    rec, rows = db.sensor_samples(rec_id, t0, t1, max_points)
    if rec is None:
        raise HTTPException(404, f"No sensor recording '{rec_id}'.")
    def trio(r, ch):
        v = [getattr(r, f"{ch}_{a}") for a in "xyz"]
        return None if v[0] is None else v
    return {"rec_id": rec_id, "count": len(rows),
            "samples": [{"t": r.t, "time": _iso(r.ts), "label": r.label,
                         **{ch: trio(r, ch) for ch in ("acc", "lin", "grav", "gyro", "mag")}} for r in rows]}


@app.delete("/api/sensors/{rec_id}")
def delete_sensor(rec_id: str):
    path = db.delete_sensor_recording(rec_id)
    if path is None:
        raise HTTPException(404, f"No sensor recording '{rec_id}'.")
    still_used = any(r.raw_path == path for r in db.list_sensor_recordings(500))  # e.g. other WISDM users
    if path and not still_used and os.path.exists(path):
        os.remove(path)
    return {"deleted": rec_id}


@app.post("/api/skeletons", status_code=201)
async def upload_skeletons(request: Request, filename: str = Query(..., description="Original file name (.json)")):
    """Skeleton data recorded elsewhere (sentinel-skeleton-v1 JSON), stored and
    shown exactly like an analysed video."""
    from .skeletons import SkeletonFileError, parse_skeleton_file
    if os.path.splitext(filename)[1].lower() != ".json":
        raise HTTPException(400, "Skeleton files must be .json (sentinel-skeleton-v1). "
                                 "CHAD .pkl files can be converted with tools/chad_to_skeleton.py.")
    raw = await _read_body(request, MAX_FILE_BYTES)
    try:
        result = await asyncio.to_thread(parse_skeleton_file, raw, filename)
    except SkeletonFileError as e:
        raise HTTPException(400, str(e))
    job_id = "skel-" + uuid.uuid4().hex[:8]
    db.create_session(job_id, os.path.basename(filename), result["video"], result["settings"], kind="skeleton")
    await asyncio.to_thread(db.save_result, job_id, result)
    _cache_result(job_id, result)
    return _public(job_id)


# --- one entry point for every kind of file (Module 1) ------------------------
SENSOR_EXTENSIONS = (".csv", ".txt", ".zip")


@app.post("/api/ingest", status_code=202)
async def ingest_any(request: Request,
                     filename: str = Query(..., description="Original file name; its type decides the reader"),
                     utc_offset_minutes: int = Query(0, ge=-14 * 60, le=14 * 60,
                                                     description="For phone-sensor files: the phone's time zone")):
    """Proposal Module 1: "automatic input-type detection" through one unified
    entry point. Any supported file can be sent here; it is recognised by its
    type and handed to the right reader, which normalises it into timestamped
    records: a video -> analysed like /api/videos (default settings); a
    skeleton .json -> /api/skeletons; a phone-sensor .csv/.txt/.zip ->
    /api/sensors (whose reader then recognises AndroSensor, Sensor Logger,
    Physics Toolbox, WISDM or plain time,x,y,z by the file's contents)."""
    ext = os.path.splitext(filename)[1].lower()
    if ext in ALLOWED_EXTENSIONS:
        out = await upload_video(request, filename=filename, use_predetector=False, max_frames=None,
                                 max_seconds=None, track=True, pose=True, pose_every=1, recorded_at=None)
        return {**out, "input_type": "video"}
    if ext == ".json":
        return {**(await upload_skeletons(request, filename=filename)), "input_type": "skeleton"}
    if ext in SENSOR_EXTENSIONS:
        out = await upload_sensors(request, filename=filename, utc_offset_minutes=utc_offset_minutes, rate_hz=20.0)
        return {**out, "input_type": "sensor"}
    raise HTTPException(400, "Unsupported file type. Send a video (" + ", ".join(sorted(ALLOWED_EXTENSIONS)) +
                        "), a skeleton file (.json) or a phone-sensor recording (.csv, .txt, .zip).")
