"""
SENTINELAI runtime - Module 1: skeleton file input
===================================================
Reads skeleton (pose) data that was recorded elsewhere -- e.g. by another
pose system or a dataset such as CHAD -- and turns it into exactly the same
result as a video analysed here, so it is stored, searched and shown in
the same way (Module 1: "skeletal tracking data"; deliverable: "ingestion
pipeline (camera + sensor + skeleton)").

File format "sentinel-skeleton-v1" (JSON):
    {
      "format": "sentinel-skeleton-v1",
      "fps": 29.97,                    frames per second of the recording
      "width": 1920, "height": 1080,   image size the coordinates refer to (optional)
      "layout": "coco17",              "coco17" (17 COCO points) or "mediapipe33"
                                       (optional: guessed from the point count)
      "frames": [
        {"i": 0, "people": [{"id": "1", "keypoints": [[x, y, confidence], ...]}]},
        ...
      ]
    }
Pixel coordinates; confidence 0-1 (0 = missing point). Frames that are not
listed have nobody in them. Person IDs from the file are kept (as P001, P002
... in order of first appearance), so the file's own tracking is respected.

Normalisation ("format normalization"): COCO-17 points are placed into the
MediaPipe 33-point layout used everywhere else (the other 16 points are
marked missing), and each person gets a box around their visible points.

Not accepted on purpose: Python pickle files (CHAD's own format) -- opening a
pickle can run arbitrary code. tools/chad_to_skeleton.py converts trusted
local CHAD files to this JSON format instead.
"""
import json
import time

import numpy as np

from .video_pipeline import summarize_people

FORMAT = "sentinel-skeleton-v1"
COCO_TO_MP = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]  # COCO index -> MediaPipe index
LAYOUTS = {"coco17": 17, "mediapipe33": 33}
MAX_FRAMES = 200_000
MAX_PEOPLE_PER_FRAME = 100
MIN_POINT_CONF = 0.05     # points below this don't count when drawing a box around the person


class SkeletonFileError(ValueError):
    """The file can't be used; the message says why in plain words."""


def _to_mediapipe33(points, layout):
    pts = np.zeros((33, 3))
    if layout == "mediapipe33":
        pts[:] = points
    else:
        pts[COCO_TO_MP] = points
    return pts


def parse_skeleton_file(raw, filename):
    """Read a sentinel-skeleton-v1 JSON file. Returns a result in the same form
    as video_pipeline.process_video(), ready for db.save_result()."""
    t0 = time.perf_counter()
    if not raw:
        raise SkeletonFileError("The file is empty.")
    if raw[:2] == b"\x80\x04" or raw[:1] == b"\x80":
        raise SkeletonFileError("This looks like a Python pickle file, which can't be opened safely here. "
                                "Convert it first with tools/chad_to_skeleton.py.")
    try:
        doc = json.loads(raw.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise SkeletonFileError(f"Not a valid JSON file ({e}).")
    if not isinstance(doc, dict) or doc.get("format") != FORMAT:
        raise SkeletonFileError(f'Not a skeleton file: expected "format": "{FORMAT}".')
    fps = doc.get("fps")
    if not isinstance(fps, (int, float)) or not 1 <= fps <= 240:
        raise SkeletonFileError('"fps" must be a number between 1 and 240.')
    frames_in = doc.get("frames")
    if not isinstance(frames_in, list) or not frames_in:
        raise SkeletonFileError('"frames" must be a non-empty list.')
    if len(frames_in) > MAX_FRAMES:
        raise SkeletonFileError(f"Too many frames (max {MAX_FRAMES}).")

    layout = doc.get("layout")
    if layout is not None and layout not in LAYOUTS:
        raise SkeletonFileError(f'"layout" must be one of {", ".join(LAYOUTS)}.')
    by_index, ids, max_xy, skipped_no_points = {}, {}, np.zeros(2), 0
    for n, fr in enumerate(frames_in):
        if not isinstance(fr, dict) or not isinstance(fr.get("people", []), list):
            raise SkeletonFileError(f"Frame {n}: expected {{\"i\": ..., \"people\": [...]}}.")
        i = fr.get("i", n)
        if not isinstance(i, int) or i < 0 or i >= MAX_FRAMES:
            raise SkeletonFileError(f"Frame {n}: \"i\" must be a whole number from 0.")
        if len(fr.get("people", [])) > MAX_PEOPLE_PER_FRAME:
            raise SkeletonFileError(f"Frame {i}: more than {MAX_PEOPLE_PER_FRAME} people.")
        people = []
        for p in fr.get("people", []):
            kp = np.asarray(p.get("keypoints") if isinstance(p, dict) else None, dtype=float) \
                if isinstance(p, dict) and isinstance(p.get("keypoints"), list) else None
            if kp is None or kp.ndim != 2 or kp.shape[1] not in (2, 3) or kp.shape[0] not in (17, 33):
                raise SkeletonFileError(f"Frame {i}: each person needs \"keypoints\": 17 or 33 points of [x, y] "
                                        "or [x, y, confidence].")
            if kp.shape[1] == 2:
                kp = np.hstack([kp, np.ones((kp.shape[0], 1))])
            # NaN/inf (e.g. CHAD's unknown confidences): treat that point as missing, don't reject the file
            bad = ~np.isfinite(kp).all(axis=1)
            kp[bad] = 0.0
            this_layout = "coco17" if kp.shape[0] == 17 else "mediapipe33"
            if layout is None:
                layout = this_layout
            elif layout != this_layout:
                raise SkeletonFileError(f"Frame {i}: {kp.shape[0]} points, but the file is {layout}.")
            pts = _to_mediapipe33(kp, layout)
            seen = pts[pts[:, 2] >= MIN_POINT_CONF]
            if not len(seen):  # no visible point: nothing to draw and nowhere to place a box
                skipped_no_points += 1
                continue
            max_xy = np.maximum(max_xy, seen[:, :2].max(axis=0))
            x1, y1 = seen[:, :2].min(axis=0)
            x2, y2 = seen[:, :2].max(axis=0)
            pad_x, pad_y = 0.1 * max(x2 - x1, 1), 0.1 * max(y2 - y1, 1)
            raw_id = str(p.get("id", f"auto-{i}-{len(people)}"))
            pid = ids.setdefault(raw_id, f"P{len(ids) + 1:03d}")
            conf = float(np.clip(seen[:, 2].mean(), 0, 1))
            people.append({"box": [round(float(x1 - pad_x), 1), round(float(y1 - pad_y), 1),
                                   round(float(x2 + pad_x), 1), round(float(y2 + pad_y), 1)],
                           "conf": round(conf, 3), "id": pid,
                           "pose": [[round(float(x), 1), round(float(y), 1), round(float(v), 2)] for x, y, v in pts]})
        by_index.setdefault(i, []).extend(people)

    n = max(by_index) + 1
    frames = [{"i": i, "t": round(i / fps, 3), "analyzed": True, "people": by_index.get(i, [])} for i in range(n)]
    width = int(doc.get("width") or int(max_xy[0]) + 1)
    height = int(doc.get("height") or int(max_xy[1]) + 1)
    if not (0 < width <= 10000 and 0 < height <= 10000):
        raise SkeletonFileError('"width" and "height" must be between 1 and 10000.')
    tracks = summarize_people(frames, fps)
    counts = [len(f["people"]) for f in frames]
    n_people = sum(counts)
    elapsed = time.perf_counter() - t0
    summary = {
        "unique_people": len(tracks), "pose_frames": sum(1 for c in counts if c),
        "people_with_pose": n_people, "people_pose_tried": n_people,
        "frames_read": n, "frames_analyzed": n, "frames_with_people": sum(1 for c in counts if c),
        "total_person_detections": n_people, "max_people_in_one_frame": max(counts),
        "avg_people_per_analyzed_frame": round(n_people / n, 3),
        "processing_seconds": round(elapsed, 2), "processing_fps": round(n / elapsed, 1) if elapsed > 0 else None,
        "skeletons_skipped_no_visible_points": skipped_no_points,
    }
    settings = {"model": f"skeleton file ({layout})", "device": "-", "conf_threshold": None,
                "use_predetector": False, "max_frames": None,
                "tracking": {"source": "person IDs from the file"},
                "pose": {"model": f"from the file ({layout})", "smooth": False, "every_nth_frame": 1},
                "skeleton": {"layout": layout, "source": filename, "original_ids": {v: k for k, v in ids.items()}}}
    video = {"width": width, "height": height, "fps": round(float(fps), 3), "fps_assumed": False,
             "frame_count": n, "duration_s": round(n / fps, 2)}
    return {"video": video, "settings": settings, "summary": summary, "frames": frames, "tracks": tracks}
