"""
SENTINELAI runtime - Module 4: Pose Estimation (MediaPipe Pose Landmarker)
==========================================================================
Finds 33 body points (nose, shoulders, elbows, wrists, hips, knees, ankles,
feet ...) for every detected person.

Proposal requirements and how they are met:
  - 33-landmark pose per person    : MediaPipe Pose Landmarker ("full" model,
                                     models/pose_landmarker_full.task)
  - per-person skeleton isolation  : each person is cut out of the frame using
                                     their box from Modules 2-3, and each cut-out
                                     gives one skeleton. This keeps people apart
                                     when they stand apart. It is NOT a guarantee
                                     when two people overlap: their boxes then
                                     share pixels, and MediaPipe may follow the
                                     other person or mix the two. Poses with
                                     too many joints outside the cut-out are
                                     dropped (see the check in _one), which
                                     catches some of these cases, not all.
  - joint confidence scoring       : every point carries MediaPipe's
                                     "visibility" (0-1); low values = likely hidden
  - 3D where depth exists, else 2D : the cameras are ordinary (monocular)
                                     cameras, so points are 2D image coordinates
  - smoothed joints over time      : a One Euro filter per tracked person
                                     (Casiez et al., CHI 2012), output ALONGSIDE
                                     the raw points (see "Raw and smoothed" below)

MediaPipe's Windows build runs on the CPU only (its GPU support is disabled
in the build), so people in the same frame are processed in parallel
threads, one MediaPipe instance per thread.

Output per person: p["pose"] = [[x, y, visibility] * 33] in the frame's own
pixel coordinates, or None if no body was found inside their box. For
tracked people (with an ID) there is also p["pose_smooth"] = [[x, y] * 33].

Raw and smoothed (measured on test clips A and B, tests/test_step4_pose.py):
smoothing cuts frame-to-frame shakiness by about half, but every setting
tried also lags a little behind fast movement, lowering strict accuracy
against CHAD (PCK@0.1, B: 0.818 -> 0.778 at the chosen setting; PCK@0.2
unchanged). So the raw points stay the main output -- best for WHERE a
joint is -- and the smoothed copy is for HOW joints move (speeds and
accelerations for feature extraction, and a steadier skeleton on screen).
The chosen filter (min_cutoff=5 Hz, beta=0) is a plain 5 Hz low-pass: walking
limb motion is slower than ~3 Hz, so jitter goes and real motion stays.
"""
import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "pose_landmarker_full.task")
NUM_LANDMARKS = 33
MAIN_JOINTS = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]  # shoulders .. ankles
MAX_JOINTS_OUTSIDE = 3   # more main joints than this outside the cut-out -> pose is rejected
EDGE_MARGIN = 0.05       # a point may sit up to 5% beyond the cut-out's edge
# Lines of the skeleton, as pairs of point numbers (MediaPipe's own list).
CONNECTIONS = [(c.start, c.end) for c in vision.PoseLandmarksConnections.POSE_LANDMARKS]


class OneEuroFilter:
    """Smooths a stream of values: strong smoothing when a point is still,
    little smoothing (so little lag) when it moves fast.

    min_cutoff is in Hz (lower = smoother at rest). beta sets how quickly
    smoothing relaxes as speed rises; speed is divided by `speed_scale`
    (the person's height in pixels), so beta means the same for near and far
    people while the values themselves stay in plain pixels."""

    def __init__(self, min_cutoff, beta, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x_prev = self.dx_prev = self.t_prev = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t, speed_scale=1.0):
        if self.t_prev is None or t <= self.t_prev:
            self.x_prev, self.dx_prev, self.t_prev = x, np.zeros_like(x), t
            return x
        dt = t - self.t_prev
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat) / speed_scale
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1 - a) * self.x_prev
        self.x_prev, self.dx_prev, self.t_prev = x_hat, dx_hat, t
        return x_hat


class PoseEstimator:
    """One per video. Call estimate(frame, people, t) once per analysed frame."""

    def __init__(self, workers=4, smooth=True, min_cutoff=5.0, beta=0.0, min_confidence=0.3):
        # Smoothing settings were picked from a sweep over min_cutoff 0.5-8 Hz
        # and beta 0-10 on test clips A and B (see module docstring). An earlier
        # version divided absolute pixel coordinates by the jittery box height,
        # which turned box-size jitter into fake motion; now the points stay in
        # pixels and only the speed term is divided by the person's height.
        # min_confidence: MediaPipe's default 0.5 found no pose for 23% of
        # people >= 100 px tall in test clip B (mostly side-on walkers and two
        # people overlapping in one box); 0.3 recovered 109 of those 159.
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Pose model missing: {MODEL_PATH}")
        self.params = {"model": os.path.basename(MODEL_PATH), "workers": workers, "smooth": smooth,
                       "min_cutoff": min_cutoff, "beta": beta, "min_confidence": min_confidence}
        self._local = threading.local()
        self._landmarkers = []
        self._lock = threading.Lock()
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.filters = {}  # person ID -> OneEuroFilter for their 33 x 2 coordinates

    def _landmarker(self):
        lm = getattr(self._local, "lm", None)
        if lm is None:  # MediaPipe instances aren't thread-safe: one per worker thread
            options = vision.PoseLandmarkerOptions(
                base_options=mp_tasks.BaseOptions(model_asset_path=MODEL_PATH),
                running_mode=vision.RunningMode.IMAGE, num_poses=1,
                min_pose_detection_confidence=self.params["min_confidence"],
                min_pose_presence_confidence=self.params["min_confidence"])
            lm = self._local.lm = vision.PoseLandmarker.create_from_options(options)
            with self._lock:
                self._landmarkers.append(lm)
        return lm

    def _one(self, frame, box):
        """Pose for one person: cut out their box (plus a margin, since MediaPipe
        needs to see the whole body) and map the points back to the frame."""
        h_img, w_img = frame.shape[:2]
        x1, y1, x2, y2 = box
        bw, bh = x2 - x1, y2 - y1
        cx1, cy1 = max(0, int(x1 - 0.25 * bw)), max(0, int(y1 - 0.1 * bh))
        cx2, cy2 = min(w_img, int(x2 + 0.25 * bw)), min(h_img, int(y2 + 0.1 * bh))
        if cx2 - cx1 < 8 or cy2 - cy1 < 8:
            return None
        crop = cv2.cvtColor(frame[cy1:cy2, cx1:cx2], cv2.COLOR_BGR2RGB)
        result = self._landmarker().detect(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(crop)))
        if not result.pose_landmarks:
            return None
        lms = result.pose_landmarks[0]
        # Skeleton isolation check: a point outside this person's cut-out can't
        # be one of their joints (seen when a box holds two people and MediaPipe
        # returns a broken pose -- e.g. hips placed on the wall above them).
        outside = np.array([not (-EDGE_MARGIN <= lm.x <= 1 + EDGE_MARGIN and -EDGE_MARGIN <= lm.y <= 1 + EDGE_MARGIN)
                            for lm in lms])
        if outside[MAIN_JOINTS].sum() > MAX_JOINTS_OUTSIDE:
            return None
        cw, ch = cx2 - cx1, cy2 - cy1
        return np.array([[cx1 + lm.x * cw, cy1 + lm.y * ch, 0.0 if out else lm.visibility]
                         for lm, out in zip(lms, outside)], dtype=np.float64)

    def estimate(self, frame, people, t):
        """Adds p["pose"] to every person in this frame. `t` is the frame time in seconds."""
        points = list(self.pool.map(lambda p: self._one(frame, p["box"]), people))
        for p, pts in zip(people, points):
            p["pose"] = None if pts is None else [
                [round(float(x), 1), round(float(y), 1), round(float(v), 2)] for x, y, v in pts]
            if pts is not None and self.params["smooth"] and p.get("id"):
                f = self.filters.get(p["id"])
                if f is None:
                    f = self.filters[p["id"]] = OneEuroFilter(self.params["min_cutoff"], self.params["beta"])
                xy = f(pts[:, :2], t, speed_scale=max(1.0, p["box"][3] - p["box"][1]))
                p["pose_smooth"] = [[round(float(x), 1), round(float(y), 1)] for x, y in xy]
        return people

    def close(self):
        """Stops the workers at once; the MediaPipe instances are closed on a
        background thread. Their close() took 0.2-6.6 s EACH, at random
        (measured 15 Oct), and every result is already computed by then, so
        nothing needs to wait: a video's end, Stop and server shutdown (the
        6 s shutdown test failed at 10-13 s) no longer pause for it."""
        self.pool.shutdown(wait=True)
        with self._lock:
            landmarkers, self._landmarkers = list(self._landmarkers), []
        if landmarkers:
            threading.Thread(target=_close_all, args=(landmarkers,), daemon=True, name="pose-close").start()


def _close_all(landmarkers):
    for lm in landmarkers:
        try:
            lm.close()
        except Exception:  # closing is best effort; the process may be exiting
            pass
