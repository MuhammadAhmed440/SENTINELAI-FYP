"""
SENTINELAI runtime - video pipeline (Modules 1-4)
==================================================
Takes ONE video file supplied by the user at runtime, reads it frame by
frame, and runs on every frame:
    Block 1 (optional) : predetection_framediff_final.PreDetector   (deliverables/)
    Module 2           : block2_persondetector.PersonDetector, YOLOv8 (deliverables/)
    Module 3           : tracking.PersonTracker, DeepSORT -> P001, P002 ... IDs
                         movement.MovementTracker -> trail, speed, direction, distance
    Module 4           : pose.PoseEstimator, MediaPipe -> 33 body points per person

Nothing here is precomputed or hardcoded -- every box in the result comes
from running the model on the pixels of the file that was given.

The PersonDetector is created ONCE by the caller (server.py) and passed in,
so the model is loaded into GPU memory a single time, not once per video.
"""
import os
import sys
import threading
import time

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
FYP_ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(FYP_ROOT, "deliverables"))

from predetection_framediff_final import PreDetector  # noqa: E402
from block2_persondetector import PersonDetector  # noqa: E402

ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}
DEFAULT_WEIGHTS = os.path.join(FYP_ROOT, "yolov8l.pt")
# One YOLO model is shared by the upload worker and every live camera.
# Ultralytics: sharing one model between threads causes race conditions, so
# every detect() call goes through this lock (one call at a time).
GPU_LOCK = threading.Lock()


# Proposal Module 2: "adaptive detection sensitivity based on scene density --
# crowded scenes trigger tighter thresholds to reduce false positives". When at
# least CROWD_MIN people are found at the normal threshold, only boxes with
# confidence >= CROWD_CONF are kept for that frame. Chosen on the 20 "dev" CHAD
# segments by tools/eval_detection_density.py and checked on 20 "test" ones
# (docs/detection_density_benchmark.json): in crowded frames F1 0.725 -> 0.796
# (precision 0.589 -> 0.707, recall 0.942 -> 0.909) on the test segments. The
# cost is ~3 in 100 real people missed in crowded frames.
# OFF by default since 20 Oct 2026: the before/after photo of a crowded CHAD
# frame (2_018_0, frame 1125) showed the boxes the rule removes were real people
# sitting at café tables, whom CHAD does not label. So most of the measured
# "precision gain" is the rule dropping real people CHAD doesn't count, and a
# monitoring system should see everyone. Switch it on with SENTINEL_ADAPTIVE_THRESHOLD=1
# where false boxes in crowds are the bigger problem.
ADAPTIVE = os.environ.get("SENTINEL_ADAPTIVE_THRESHOLD", "0") == "1"   # off by default; "1" switches it on
CROWD_MIN = 6
CROWD_CONF = 0.55


def adaptive_settings():
    return {"on": ADAPTIVE, "crowd_min_people": CROWD_MIN, "crowd_conf_threshold": CROWD_CONF} if ADAPTIVE else None


def detect_people(detector, frame):
    """Module 2 on one frame, safe to call from several threads."""
    with GPU_LOCK:
        dets = detector.detect(frame)
    people = [{"box": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)], "conf": round(conf, 3)}
              for x1, y1, x2, y2, conf in dets]
    if ADAPTIVE and len(people) >= CROWD_MIN:  # crowded: a tighter threshold for this frame
        people = [p for p in people if p["conf"] >= CROWD_CONF]
    return people
# One colour per person ID (P001 -> first colour ...). static/index.html has the
# same list in the same order so the page and the backend-drawn frames agree.
ID_COLORS_HEX = ["#ff4d4d", "#4dd2ff", "#ffd24d", "#7dff4d", "#ff4df0", "#ff9f40",
                 "#4d7dff", "#b84dff", "#4dffb8", "#ff7db8", "#c8ff4d", "#ffffff"]
NO_ID_COLOR_HEX = "#9aa4b2"   # a person the tracker isn't sure about yet
BOX_COLOR_HEX = "#ffb000"     # tracking switched off: every box amber

# Skeleton lines drawn between MediaPipe's 33 body points (its own connection
# list without the face). static/index.html draws the same lines.
BODY_EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
              (23, 25), (25, 27), (24, 26), (26, 28), (27, 29), (29, 31), (27, 31), (28, 30),
              (30, 32), (28, 32), (15, 17), (15, 19), (17, 19), (15, 21), (16, 18), (16, 20),
              (18, 20), (16, 22)]
MIN_VISIBILITY = 0.5  # points MediaPipe thinks are probably hidden are not drawn


def _bgr(hex_color):
    h = hex_color.lstrip("#")
    return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)


def color_for(person):
    if "id" not in person:
        return BOX_COLOR_HEX
    if person["id"] is None:
        return NO_ID_COLOR_HEX
    return ID_COLORS_HEX[(int(person["id"][1:]) - 1) % len(ID_COLORS_HEX)]


def device_label(detector):
    """A readable name for where the detector runs, e.g. "NVIDIA GeForce RTX 3060 Laptop GPU"."""
    dev = getattr(detector, "device", None)
    if isinstance(dev, int) or (isinstance(dev, str) and dev.startswith("cuda")):
        try:
            import torch
            return torch.cuda.get_device_name(dev)
        except Exception:
            return f"GPU ({dev})"
    return "CPU"


class Cancelled(RuntimeError):
    """Processing was stopped from outside (the server is shutting down)."""


class InvalidVideo(ValueError):
    """Raised when a supplied file cannot be used as a video."""


def load_detector(weights=DEFAULT_WEIGHTS, conf_threshold=0.4):
    """Load YOLOv8 once and run one dummy frame through it, so the first
    real video doesn't pay the CUDA start-up cost."""
    import numpy as np
    detector = PersonDetector(weights=weights, conf_threshold=conf_threshold)
    detector.weights_name = os.path.basename(weights)
    detector.detect(np.zeros((720, 1280, 3), dtype=np.uint8))
    return detector


def probe_video(path):
    """Check the file really is a readable video and return its basic facts.
    Raises InvalidVideo with a plain-language reason if it isn't."""
    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            raise InvalidVideo("The file could not be opened as a video.")
        ok, frame = cap.read()
        if not ok or frame is None:
            raise InvalidVideo("The file has no readable video frames.")
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        height, width = frame.shape[:2]
    finally:
        cap.release()

    # Some files carry no/garbage frame-rate info. Timestamps need one, so
    # fall back to 30 fps and record that it was assumed, not read.
    fps_assumed = not (0 < fps <= 240)
    if fps_assumed:
        fps = 30.0
    return {
        "width": width,
        "height": height,
        "fps": round(fps, 3),
        "fps_assumed": fps_assumed,
        "frame_count": frame_count,
        "duration_s": round(frame_count / fps, 2) if frame_count else None,
    }


def draw_people(frame, people, max_width=1280, skeletons=True, smoothed=True, trails=None):
    """Return a copy of `frame` (shrunk to max_width) with each person's box,
    label and (if available) skeleton drawn on it. `people` is a frame's list
    from process_video. smoothed=True draws the smoothed skeleton where one
    exists (same visibility values as the raw points). `trails` ({P-ID: [(x, y)
    ...]} in frame pixels, from movement.py) adds each person's recent path."""
    h, w = frame.shape[:2]
    scale = min(1.0, max_width / w)
    out = cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA) \
        if scale < 1 else frame.copy()
    if trails:
        from .movement import draw_trails
        draw_trails(out, trails, scale, lambda pid: _bgr(color_for({"id": pid})))
    for p in people:
        x1, y1, x2, y2 = (int(round(v * scale)) for v in p["box"])
        color = _bgr(color_for(p))
        if skeletons and p.get("pose"):
            xy = p["pose_smooth"] if smoothed and p.get("pose_smooth") else [q[:2] for q in p["pose"]]
            pts = [(int(round(x * scale)), int(round(y * scale)), q[2]) for (x, y), q in zip(xy, p["pose"])]
            for a, b in BODY_EDGES:
                if pts[a][2] >= MIN_VISIBILITY and pts[b][2] >= MIN_VISIBILITY:
                    cv2.line(out, pts[a][:2], pts[b][:2], color, 2, cv2.LINE_AA)
            for x, y, v in pts[11:]:
                if v >= MIN_VISIBILITY:
                    cv2.circle(out, (x, y), 3, color, -1, cv2.LINE_AA)
            if pts[0][2] >= MIN_VISIBILITY:  # nose, so the head shows too
                cv2.circle(out, pts[0][:2], 4, color, -1, cv2.LINE_AA)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = f"{p['id'] or 'new'} {p['conf']:.2f}" if "id" in p else f"{p['conf']:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        top = max(y1, th + 6)
        cv2.rectangle(out, (x1, top - th - 6), (x1 + tw + 6, top), color, -1)
        cv2.putText(out, label, (x1 + 3, top - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        mo = p.get("motion")
        if mo and mo["state"] != "new":  # movement under the feet (OpenCV can't draw arrow characters)
            txt = "standing" if mo["state"] == "standing" else f"{mo['speed']:.1f} m/s {mo['dir']}"
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            by = min(out.shape[0] - 2, y2 + th + 6)
            cv2.rectangle(out, (x1, by - th - 5), (x1 + tw + 6, by + 1), (20, 20, 20), -1)
            cv2.putText(out, txt, (x1 + 3, by - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return out


def summarize_people(frames, fps):
    """One row per tracked person: when they were first/last seen and for how long."""
    rows = {}
    for f in frames:
        for p in f["people"]:
            pid = p.get("id")
            if not pid:
                continue
            r = rows.setdefault(pid, {"id": pid, "first_frame": f["i"], "last_frame": f["i"],
                                      "frames_seen": 0, "_conf": 0.0})
            r["last_frame"] = f["i"]
            r["frames_seen"] += 1
            r["_conf"] += p["conf"]
    out = []
    for r in sorted(rows.values(), key=lambda r: int(r["id"][1:])):
        r["avg_conf"] = round(r.pop("_conf") / r["frames_seen"], 3)
        r["first_t"] = round(r["first_frame"] / fps, 2)
        r["last_t"] = round(r["last_frame"] / fps, 2)
        r["seconds_seen"] = round(r["frames_seen"] / fps, 2)
        out.append(r)
    return out


class FrameReader:
    """Reads single frames from a video file by index. Asking for frames in
    order (0, 1, 2 ...) is fast because it just keeps reading; jumping to
    another frame seeks first."""

    def __init__(self, path):
        self.cap = cv2.VideoCapture(path)
        self.next_index = 0
        self.lock = threading.Lock()

    def read(self, index):
        with self.lock:
            if index != self.next_index:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = self.cap.read()
            self.next_index = index + 1 if ok else -1
            return frame if ok else None

    def close(self):
        with self.lock:
            self.cap.release()


def process_video(path, detector, use_predetector=False, max_frames=None,
                  progress_cb=None, track=True, pose=True, pose_every=1, pose_options=None,
                  cancel_event=None):
    """Run detection, tracking and pose on every frame of `path`.

    use_predetector : if True, Block 1 decides which frames reach YOLOv8
                      (faster, but skipped frames get no boxes). Default off
                      so every frame is analysed.
    max_frames      : optional cap, e.g. to analyse only the first N frames.
    progress_cb     : called as progress_cb(frames_done) every 10 frames.
    track           : if True, Module 3 gives each person a P001-style ID.
    pose            : if True, Module 4 adds 33 body points to each person.
    pose_every      : run pose on every Nth analysed frame only (1 = all);
                      pose is the slowest stage, as it runs on the CPU.
    cancel_event    : a threading.Event; when it is set, processing stops
                      and Cancelled is raised (used when the server shuts down).

    Returns {"video", "settings", "summary", "frames", "tracks"} where each
    frame is {"i", "t", "analyzed", "people": [{"box", "conf", "id", "pose"}]},
    boxes are (x1, y1, x2, y2) in the video's own pixel coordinates, "pose"
    is 33 [x, y, visibility] points (or None), and "tracks" has one row per
    person ID (empty when track=False).
    """
    info = probe_video(path)
    fps = info["fps"]
    predetector = PreDetector(safety_net_k=30) if use_predetector else None
    tracker = None
    if track:
        from .tracking import PersonTracker
        tracker = PersonTracker()
    estimator = None
    if pose:
        from .pose import PoseEstimator
        estimator = PoseEstimator(**(pose_options or {}))
    n_pose_frames = 0

    cap = cv2.VideoCapture(path)
    frames = []
    n_analyzed = 0
    t0 = time.perf_counter()
    try:
        while max_frames is None or len(frames) < max_frames:
            if cancel_event is not None and cancel_event.is_set():
                raise Cancelled("Processing was stopped before the video finished.")
            ok, frame = cap.read()
            if not ok:
                break
            idx = len(frames)

            analyzed = True
            if predetector is not None:
                _, has_motion = predetector.process(frame)
                analyzed = bool(has_motion)  # PreDetector can return a numpy bool

            people = []
            if analyzed:
                n_analyzed += 1
                people = detect_people(detector, frame)
                if tracker is not None:
                    tracker.update(frame, people)
                if estimator is not None and people and (n_analyzed - 1) % pose_every == 0:
                    estimator.estimate(frame, people, idx / fps)
                    n_pose_frames += 1

            frames.append({"i": idx, "t": round(idx / fps, 3),
                           "analyzed": analyzed, "people": people})
            if progress_cb and (idx + 1) % 10 == 0:
                progress_cb(idx + 1)
    finally:
        cap.release()
        if estimator is not None:
            estimator.close()
    elapsed = time.perf_counter() - t0

    if not frames:
        raise InvalidVideo("No frames could be read from the video.")

    counts = [len(f["people"]) for f in frames if f["analyzed"]]
    tracks = summarize_people(frames, fps) if tracker is not None else []
    movement = None
    if tracker is not None:  # after tracking: the tracker has back-filled its IDs by now
        from .movement import movement_from_frames
        movement = movement_from_frames(frames, (info["width"], info["height"]))
    pose_tried = [p for f in frames for p in f["people"] if "pose" in p]
    summary = {
        "unique_people": len(tracks) if tracker is not None else None,
        "returning_people_reidentified": tracker.reentries if tracker is not None else None,
        "pose_frames": n_pose_frames if estimator is not None else None,
        "people_with_pose": sum(1 for p in pose_tried if p["pose"]) if estimator is not None else None,
        "people_pose_tried": len(pose_tried) if estimator is not None else None,
        "frames_read": len(frames),
        "frames_analyzed": n_analyzed,
        "frames_with_people": sum(1 for c in counts if c > 0),
        "total_person_detections": sum(counts),
        "max_people_in_one_frame": max(counts) if counts else 0,
        "avg_people_per_analyzed_frame": round(sum(counts) / len(counts), 3) if counts else 0.0,
        "processing_seconds": round(elapsed, 2),
        "processing_fps": round(len(frames) / elapsed, 1) if elapsed > 0 else None,
    }
    settings = {
        "model": getattr(detector, "weights_name", "yolov8"),
        "device": str(detector.device),
        "device_name": device_label(detector),
        "conf_threshold": detector.conf_threshold,
        "adaptive_threshold": adaptive_settings(),
        "use_predetector": use_predetector,
        "max_frames": max_frames,
        "tracking": tracker.params if tracker is not None else None,
        "pose": {**estimator.params, "every_nth_frame": pose_every} if estimator is not None else None,
    }
    return {"video": info, "settings": settings, "summary": summary, "frames": frames,
            "tracks": tracks, "movement": movement}
