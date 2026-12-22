"""
SENTINELAI runtime - Module 1 live mode: cameras and streams
=============================================================
Runs Modules 2-4 on a LIVE source and serves the annotated picture to the
browser as MJPEG (a stream of JPEG images an <img> tag can show).

Sources (Module 1: "USB cameras, IP cameras via RTSP ... pre-recorded video"):
  "0", "1" ...           a webcam / USB camera (DirectShow first, then Media Foundation)
  rtsp://... http://...  an IP camera or any stream OpenCV's FFmpeg can read
  a video file path      played AS IF it were a live camera: at its real
                         speed, looping, dropping frames when processing
                         falls behind (used to test without a camera)

Per source there are three threads:
  LiveSource   reads the camera and keeps ONLY the newest frame, so the
               picture never lags behind the real world; reconnects with a
               growing wait (1, 2, 4 ... 10 s) when the source fails
  stage A      takes the newest frame and runs detection + tracking (GPU),
               and writes the detections to the database every few seconds
  stage B      body points (CPU), drawing, ONE JPEG for all viewers. It works
               on frame N while stage A already runs on frame N+1, so GPU
               and CPU work overlap instead of adding up

Proposal Module 1 core functions covered here:
  - real-time buffering with a configurable sampling rate: `target_fps` caps
    how many frames per second are processed. NOTE the trade-off: to stay
    real-time the buffer keeps only the NEWEST frame, so frames arriving
    while processing is busy are skipped (never analysed or stored); the
    count is reported as frames_skipped. The proposal's "prevent data loss
    during processing bottlenecks" holds for uploaded videos (every frame is
    processed), not for live sources
  - live streaming mode, switchable without restart: start/stop at runtime
    next to the upload (batch) mode
  - source health monitoring: states connecting / live / stalled /
    reconnecting / ended; an outage -- or a source that never connects within
    NEVER_CONNECTED_S -- writes a warning to the alerts table (for Module 10)
  - IP-camera passwords are removed from the address (redact_url) before it
    is stored, logged or shown; only the capture thread uses the real one
Design notes come from tests run on this laptop (see docs/RESEARCH_NOTES.md):
CAP_PROP_BUFFERSIZE does nothing on Windows, so the newest-frame thread is
what prevents lag; FFmpeg read/open timeouts must be passed when opening.
"""
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import cv2

from . import db
from .video_pipeline import ALLOWED_EXTENSIONS, adaptive_settings, detect_people, device_label, draw_people

JPEG_QUALITY = 75
STREAM_WIDTH = 960          # every viewer gets the same size (Firefox keeps the first frame's size)
FLUSH_EVERY_S = 5.0         # write detections to the database this often
HOLD_BACK_FRAMES = 60       # newest frames kept in memory: the tracker can still give them IDs
STALLED_AFTER_S = 3.0       # no new frame for this long -> "stalled"
URL_TIMEOUT_MS = 5000       # FFmpeg open/read timeout for IP cameras (default would be 30 s)
NEVER_CONNECTED_S = 10.0    # still "connecting" after this long -> warning alert


def source_kind(source):
    s = str(source).strip()
    if s.isdigit():
        return "camera"
    if s.lower().startswith(("rtsp://", "rtsps://", "http://", "https://")):
        return "url"
    return "file"


def redact_url(source):
    """The source with any password removed, e.g. rtsp://admin:***@192.168.1.20/stream."""
    from urllib.parse import urlsplit, urlunsplit
    s = str(source).strip()
    if source_kind(s) != "url":
        return s
    parts = urlsplit(s)
    if parts.password is None:
        return s
    netloc = f"{parts.username}:***@{parts.hostname or ''}" + (f":{parts.port}" if parts.port else "")
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


def validate_source(source):
    """Plain-language reason if `source` can't be used, else None."""
    s = str(source).strip()
    if not s:
        return "Please give a source: a camera number (0), a stream address, or a video file path."
    kind = source_kind(s)
    if kind == "camera" and int(s) > 9:
        return "Camera numbers go from 0 to 9."
    if kind == "file" and s.replace("/", "\\").startswith("\\\\"):
        # a network share: just opening it would send this computer's Windows login to that server
        return r"Network-share paths (\\computer\share\...) are not allowed; copy the video to this computer first."
    if kind == "file":
        if not os.path.isfile(s):
            return f"No video file at '{s}'."
        if os.path.splitext(s)[1].lower() not in ALLOWED_EXTENSIONS:
            return f"Not a supported video file type: {', '.join(sorted(ALLOWED_EXTENSIONS))}."
    return None


class LiveSource(threading.Thread):
    """Owns one cv2.VideoCapture and keeps only the newest frame."""

    def __init__(self, source, loop_file=True):
        super().__init__(daemon=True, name="live-capture")
        self.source, self.kind, self.loop_file = str(source).strip(), source_kind(source), loop_file
        self._cond = threading.Condition()
        self._frame, self._seq, self._ts = None, 0, 0.0
        self._halt = threading.Event()
        self.state = "connecting"      # connecting | live | reconnecting | ended | stopped
        self.frames_captured = 0
        self.reconnects = 0
        self.size = None               # (width, height) of the frames
        self.native_fps = None

    def _open(self):
        if self.kind == "camera":
            for api in (cv2.CAP_DSHOW, cv2.CAP_MSMF):  # DSHOW opens faster on Windows
                cap = cv2.VideoCapture(int(self.source), api)
                if cap.isOpened():
                    return cap
                cap.release()
            return None
        if self.kind == "file":
            cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)
        else:  # open/read timeouts only work when given at open time
            cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG,
                                   [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, URL_TIMEOUT_MS,
                                    cv2.CAP_PROP_READ_TIMEOUT_MSEC, URL_TIMEOUT_MS])
        if cap.isOpened():
            return cap
        cap.release()
        return None

    def run(self):
        backoff, opened_once = 1.0, False
        while not self._halt.is_set():
            cap = self._open()
            if cap is None:
                self.state = "reconnecting" if opened_once else "connecting"
                self._halt.wait(backoff)
                backoff = min(backoff * 2, 10.0)
                continue
            if opened_once:
                self.reconnects += 1
            opened_once, backoff, self.state = True, 1.0, "live"
            fps = cap.get(cv2.CAP_PROP_FPS)
            self.native_fps = fps if 1.0 <= fps <= 120.0 else None
            try:
                (self._pump_file if self.kind == "file" else self._pump_live)(cap)
            finally:
                cap.release()
            if self.kind == "file" and not self.loop_file:
                self.state = "ended"
                return
            if not self._halt.is_set() and self.kind != "file":
                self.state = "reconnecting"
        self.state = "stopped"

    def _publish(self, frame):
        with self._cond:
            self._frame, self._seq, self._ts = frame, self._seq + 1, time.monotonic()
            self.frames_captured += 1
            if self.size is None:
                self.size = (frame.shape[1], frame.shape[0])
            self._cond.notify_all()

    def _pump_live(self, cap, max_fails=2):
        fails = 0
        while not self._halt.is_set():
            ok, frame = cap.read()  # DSHOW fails after 1 s, MSMF 10 s, FFmpeg after URL_TIMEOUT_MS
            if not ok:
                fails += 1
                if fails >= max_fails:
                    return  # release and reopen
                continue
            fails = 0
            self._publish(frame)

    def _pump_file(self, cap):
        """Play a file at its own speed; when late, skip frames like a real camera would."""
        period = 1.0 / (self.native_fps or 25.0)
        t0, i = time.monotonic(), 0
        while not self._halt.is_set():
            behind = int((time.monotonic() - t0) / period) - i
            for _ in range(behind - 1):
                if not cap.grab():  # ~2x cheaper than read()
                    return
                i += 1
            ok, frame = cap.read()
            if not ok:
                return  # end of file -> run() reopens it (loop) or ends
            i += 1
            self._publish(frame)
            wait = t0 + i * period - time.monotonic()
            if wait > 0:
                self._halt.wait(wait)

    def wait_newer(self, last_seq, timeout=0.5):
        """(seq, frame, capture_time) of a frame newer than last_seq, or the same seq on timeout."""
        with self._cond:
            self._cond.wait_for(lambda: self._seq != last_seq or self._halt.is_set(), timeout)
            return self._seq, self._frame, self._ts

    def frame_age(self):
        return time.monotonic() - self._ts if self._ts else None

    def stop(self):
        self._halt.set()
        with self._cond:
            self._cond.notify_all()
        self.join(timeout=8)


class FrameHub:
    """The newest annotated JPEGs, shared by every viewer of one live session.

    With body points on every Nth frame, frames finish unevenly (a slow frame
    with body points, then a fast one right after it). A viewer that only
    took "the newest" picture every ~16-30 ms then missed one of each pair:
    measured 11.7 delivered vs 22.4 processed per second. So the hub keeps the
    last few pictures and the average gap between them, and each viewer is
    sent every picture, spaced evenly (see server._mjpeg)."""

    KEEP = 4

    def __init__(self):
        self._lock, self._seq = threading.Lock(), 0
        self._recent = []          # [(seq, jpeg)], oldest first
        self._last_t = None
        self._interval = 0.05      # smoothed seconds between pictures
        self._waiters = set()      # (event loop, asyncio.Event) of viewers waiting for a picture

    def add_waiter(self, loop, event):
        with self._lock:
            self._waiters.add((loop, event))

    def remove_waiter(self, loop, event):
        with self._lock:
            self._waiters.discard((loop, event))

    def publish(self, jpeg):
        now = time.monotonic()
        with self._lock:
            self._seq += 1
            self._recent = (self._recent + [(self._seq, jpeg)])[-self.KEEP:]
            if self._last_t is not None:
                self._interval = 0.9 * self._interval + 0.1 * min(1.0, now - self._last_t)
            self._last_t = now
            waiters = list(self._waiters)
        # Wake viewers that are asleep waiting for a picture. (Viewers used to
        # check every 5 ms instead; with 2 viewers that constant checking kept
        # Python's interpreter lock so busy that YOLO slowed from 25 ms to
        # ~2 s a frame -- measured, see tests/test_step6_api.py.)
        for loop, event in waiters:
            try:
                loop.call_soon_threadsafe(event.set)
            except RuntimeError:  # that viewer's event loop has closed
                pass

    def latest(self):
        with self._lock:
            return (self._recent[-1] if self._recent else (self._seq, None))

    def newer_than(self, seq):
        """Pictures after `seq` (oldest first) and the average gap between pictures."""
        with self._lock:
            return [r for r in self._recent if r[0] > seq], self._interval


class LiveSession:
    """Modules 2-4 on one live source, until stop() is called."""

    def __init__(self, job_id, source, detector, track=True, pose=True, pose_every=2,
                 target_fps=None, loop_file=True):
        self.job_id, self.source, self.kind = job_id, str(source).strip(), source_kind(source)
        self.display_source = redact_url(self.source)  # what may be stored and shown (no password)
        self.detector = detector
        self.pose_every, self.target_fps = max(1, int(pose_every)), target_fps
        self.capture = LiveSource(source, loop_file)
        self.hub = FrameHub()
        self.tracker = self.estimator = self.movement = None
        self.movement_lock = threading.Lock()
        if track:
            from .movement import MovementTracker
            from .tracking import PersonTracker
            self.tracker = PersonTracker()
            self.movement = MovementTracker()  # trails, speed, direction, distance per person
        if pose:
            from .pose import PoseEstimator
            self.estimator = PoseEstimator(workers=4)  # one MediaPipe worker per person (up to 4 at once)
        self.settings = {
            "model": getattr(detector, "weights_name", "yolov8"), "device": str(detector.device),
            "device_name": device_label(detector),
            "conf_threshold": detector.conf_threshold, "adaptive_threshold": adaptive_settings(),
            "use_predetector": False, "max_frames": None,
            "tracking": self.tracker.params if self.tracker else None,
            "pose": {**self.estimator.params, "every_nth_frame": self.pose_every} if self.estimator else None,
            "live": {"source": self.display_source, "kind": self.kind, "target_fps": target_fps,
                     "loop_file": loop_file},
        }
        self.db_id, self.started_at = db.session_ids(job_id)
        self._stop = threading.Event()
        self.lock = threading.Lock()
        self.pending, self.frame_times = [], []
        self.persons = {}       # P-ID -> running totals from frames already written
        self.ids_seen = set()
        self.viewers = 0
        self.error = None
        self.finished = False
        self.t0 = None
        self.stats = {"frames_with_people": 0, "detections": 0, "max_people": 0, "pose_tried": 0,
                      "pose_found": 0, "pose_frames": 0, "fps": 0.0, "latency_ms": 0.0,
                      "people_now": 0, "ids_now": [], "busy_s": 0.0}
        self._outage = False
        self._never_warned = False
        self._stop_lock = threading.Lock()  # two stop() calls at once (two tabs, or Stop + Ctrl+C)
        self._next_i = 0
        self._finisher = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"live-finish-{job_id}")
        self._inflight = threading.BoundedSemaphore(2)
        self.thread = threading.Thread(target=self._run, name=f"live-{job_id}", daemon=True)

    # --- running ---------------------------------------------------------
    def start(self):
        self.t0 = time.monotonic()
        # frame times count from here, so the session's clock starts here too (not
        # when the request arrived, which was before the models were loaded)
        self.started_at = db.utcnow()
        db.set_started(self.job_id, self.started_at)
        self.capture.start()
        self.thread.start()

    def _run(self):
        seq, last_flush, last_proc = 0, time.monotonic(), 0.0
        try:
            while not self._stop.is_set():
                self._watch_health()
                new_seq, frame, cap_ts = self.capture.wait_newer(seq, timeout=0.5)
                if frame is None or new_seq == seq:
                    continue
                if self.target_fps:  # sampling rate: process at most target_fps frames a second
                    wait = last_proc + 1.0 / self.target_fps - time.monotonic()
                    if wait > 0:
                        if self._stop.wait(wait):
                            break
                        new_seq, frame, cap_ts = self.capture.wait_newer(-1, timeout=0)  # newest after waiting
                seq = new_seq
                last_proc = time.monotonic()
                self._process(frame, cap_ts)
                if time.monotonic() - last_flush >= FLUSH_EVERY_S:
                    self._flush(HOLD_BACK_FRAMES)
                    last_flush = time.monotonic()
        except Exception as e:  # keep the reason so the page can show it
            self.error = f"{type(e).__name__}: {e}"
        finally:
            self.capture.stop()

    def _process(self, frame, cap_ts):
        """Stage A (this thread, mostly GPU): detection and tracking. The rest
        -- body points (CPU), drawing and JPEG -- is handed to stage B, so the
        GPU can already start on the next frame while the CPU finds the body
        points of this one. At most 2 frames wait for stage B, which keeps
        the delay bounded; stage B is one thread, so frames finish in order."""
        started = time.monotonic()
        t = round(started - self.t0, 3)
        i, self._next_i = self._next_i, self._next_i + 1
        people = detect_people(self.detector, frame)
        if self.tracker is not None:
            self.tracker.update(frame, people)
        posed = bool(self.estimator is not None and people and i % self.pose_every == 0)
        self._inflight.acquire()
        try:
            self._finisher.submit(self._finish_frame, frame, people, i, t, cap_ts, posed, started)
        except RuntimeError:  # stage B already shut down (stopping)
            self._inflight.release()

    def _finish_frame(self, frame, people, i, t, cap_ts, posed, started):
        """Stage B: body points, drawing, the shared JPEG and the bookkeeping.
        The frame is recorded even if body points or drawing fail, so frame
        numbers stay in step with stage A (a gap would break the saved session)."""
        try:
            try:
                self._render(frame, people, t, posed)
            except Exception as e:
                self.error = f"{type(e).__name__}: {e}"
                posed = False
            self._record(people, i, t, cap_ts, posed, started)
        finally:
            self._inflight.release()

    def _render(self, frame, people, t, posed):
        if posed:
            self.estimator.estimate(frame, people, t)
        trails, shown = None, people
        if self.movement is not None:  # stage B is one thread, so frames arrive here in time order
            # movement labels go on copies: what is saved stays the plain detections, and a
            # saved session's movement is worked out again from them when it is opened
            shown = [dict(p) for p in people]
            with self.movement_lock:
                self.movement.update(t, shown, (frame.shape[1], frame.shape[0]))
                trails = self.movement.trails(now=t)
        img = draw_people(frame, shown, max_width=STREAM_WIDTH, trails=trails)
        if img.shape[1] != STREAM_WIDTH:  # small sources are scaled up so every frame has the same size
            img = cv2.resize(img, (STREAM_WIDTH, round(STREAM_WIDTH * img.shape[0] / img.shape[1])))
        ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if ok:
            self.hub.publish(jpg.tobytes())

    def _record(self, people, i, t, cap_ts, posed, started):
        done = time.monotonic()
        with self.lock:
            s = self.stats
            prev = self.frame_times[-1] if self.frame_times else None
            self.frame_times.append(t)
            self.pending.append({"i": i, "t": t, "analyzed": True, "people": people})
            if prev is not None and t > prev:  # smoothed frames-per-second actually processed
                s["fps"] = 1.0 / (t - prev) if s["fps"] == 0 else 0.9 * s["fps"] + 0.1 / (t - prev)
            lat = (done - cap_ts) * 1000
            s["latency_ms"] = lat if s["latency_ms"] == 0 else 0.9 * s["latency_ms"] + 0.1 * lat
            s["busy_s"] += done - started
            s["people_now"] = len(people)
            s["ids_now"] = sorted({p["id"] for p in people if p.get("id")}, key=lambda x: int(x[1:]))
            self.ids_seen.update(s["ids_now"])
            s["frames_with_people"] += bool(people)
            s["detections"] += len(people)
            s["max_people"] = max(s["max_people"], len(people))
            if posed:
                s["pose_frames"] += 1
                s["pose_tried"] += len(people)
                s["pose_found"] += sum(1 for p in people if p.get("pose"))

    def _watch_health(self):
        """Source health monitoring: record outages for the alert module."""
        state = self.health()
        src = self.display_source
        if (state == "connecting" and not self._never_warned and self.t0
                and time.monotonic() - self.t0 > NEVER_CONNECTED_S):
            self._never_warned = True
            db.add_alert(self.db_id, "warning", f"Live source has not sent any frames yet: {src}",
                         {"state": state, "source": src, "after_s": NEVER_CONNECTED_S})
        if state in ("reconnecting", "stalled") and not self._outage:
            self._outage = True
            db.add_alert(self.db_id, "warning", f"Live source stopped sending frames: {src}",
                         {"state": state, "source": src})
        elif state == "live" and self._outage:
            self._outage = False
            db.add_alert(self.db_id, "informational", f"Live source is sending frames again: {src}",
                         {"source": src})

    def _flush(self, hold_back):
        """Write processed frames to the database, keeping the newest few in
        memory because the tracker may still give their people an ID."""
        with self.lock:
            cut = max(0, len(self.pending) - hold_back)
            batch, self.pending = self.pending[:cut], self.pending[cut:]
        if not batch:
            return
        db.save_frames(self.db_id, self.started_at, batch)
        for f in batch:
            for p in f["people"]:
                pid = p.get("id")
                if not pid:
                    continue
                r = self.persons.setdefault(pid, {"id": pid, "first_frame": f["i"], "first_t": f["t"],
                                                  "frames_seen": 0, "_conf": 0.0})
                r["last_frame"], r["last_t"] = f["i"], f["t"]
                r["frames_seen"] += 1
                r["_conf"] += p["conf"]

    # --- status and stop ---------------------------------------------------
    def health(self):
        if self.finished:
            return "stopped"
        state = self.capture.state
        if state == "live":
            age = self.capture.frame_age()
            if age is not None and age > STALLED_AFTER_S:
                return "stalled"
        return state

    def status(self):
        with self.lock:
            s = dict(self.stats)
            n = len(self.frame_times)
            t_last = self.frame_times[-1] if self.frame_times else 0.0
        movement = None
        if self.movement is not None:
            with self.movement_lock:
                movement = self.movement.live_view(t_last)
        cap = self.capture
        return {
            "movement": movement, "frame_size": list(cap.size) if cap.size else None,
            "job_id": self.job_id, "source": self.display_source, "kind": self.kind, "health": self.health(),
            "uptime_s": round(time.monotonic() - self.t0, 1) if self.t0 else 0,
            "fps": round(s["fps"], 1), "latency_ms": round(s["latency_ms"]),
            "source_fps": round(cap.native_fps, 2) if cap.native_fps else None,
            "frames_processed": n, "frames_captured": cap.frames_captured,
            "frames_skipped": max(0, cap.frames_captured - n),
            "people_now": s["people_now"], "ids_now": s["ids_now"], "unique_people": len(self.ids_seen),
            "reconnects": cap.reconnects, "viewers": self.viewers, "error": self.error,
            "settings": {"track": self.tracker is not None, "pose": self.estimator is not None,
                         "pose_every": self.pose_every, "target_fps": self.target_fps},
        }

    def stop(self):
        """Stop, write everything still in memory, and close the session in the database.
        Safe to call twice at once: the second call waits and then just reports."""
        with self._stop_lock:
            if not self.finished:
                self._stop_inner()
        return self.status()

    def _stop_inner(self):
        self._stop.set()
        self.thread.join(timeout=20)
        self._finisher.shutdown(wait=True)  # let stage B finish the frames it already has
        self._flush(0)
        if self.estimator is not None:
            self.estimator.close()
        self.finished = True
        with self.lock:
            s, times = dict(self.stats), list(self.frame_times)
        n = len(times)
        wall = (times[-1] - times[0]) if n > 1 else 0.0
        avg_fps = round((n - 1) / wall, 2) if wall > 0 else 0.0
        w, h = self.capture.size or (None, None)
        video = {"width": w, "height": h, "fps": avg_fps or 1.0, "fps_assumed": False,
                 "frame_count": n, "duration_s": round(wall, 2), "live": True}
        tracks = []
        for r in sorted(self.persons.values(), key=lambda r: int(r["id"][1:])):
            tracks.append({"id": r["id"], "first_frame": r["first_frame"], "last_frame": r["last_frame"],
                           "frames_seen": r["frames_seen"], "avg_conf": round(r["_conf"] / r["frames_seen"], 3),
                           "first_t": round(r["first_t"], 2), "last_t": round(r["last_t"], 2),
                           "seconds_seen": round(r["frames_seen"] / (avg_fps or 1.0), 2)})
        summary = {
            "unique_people": len(tracks) if self.tracker else None,
            "returning_people_reidentified": self.tracker.reentries if self.tracker else None,
            "pose_frames": s["pose_frames"] if self.estimator else None,
            "people_with_pose": s["pose_found"] if self.estimator else None,
            "people_pose_tried": s["pose_tried"] if self.estimator else None,
            "frames_read": n, "frames_analyzed": n, "frames_with_people": s["frames_with_people"],
            "total_person_detections": s["detections"], "max_people_in_one_frame": s["max_people"],
            "avg_people_per_analyzed_frame": round(s["detections"] / n, 3) if n else 0.0,
            # elapsed time, not summed work: the two stages overlap, so their work adds up to more than the clock
            "processing_seconds": round(wall, 2), "processing_fps": avg_fps,
            "frames_captured": self.capture.frames_captured,
            "frames_skipped": max(0, self.capture.frames_captured - n),
            "reconnects": self.capture.reconnects, "avg_latency_ms": round(s["latency_ms"]),
        }
        db.finish_live(self.job_id, video, self.settings, summary, times, tracks, error=self.error)
        if n == 0:
            db.set_status(self.job_id, "error", self.error or "No frames were received from the source.")
