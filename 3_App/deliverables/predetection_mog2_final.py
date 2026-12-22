"""
SENTINELAI - Block 1 (Pre-Detection) - MOG2 implementation (kept as fallback)
====================================================================
Algorithm: MOG2 adaptive Gaussian-mixture background subtraction,
           shadow pixels discarded, followed by morphological
           open -> close cleanup, now with a periodic safety-net
           override (see "SAFETY-NET FIX" below).

Why this one (see /FYP/deliverables/block1_predetection_report.md for
the full comparison and reasoning against KNN, Frame Differencing, and
Farneback Optical Flow):
  - Adaptive background model -> can flag actors that pause/move slowly
    (loitering, pickpocketing, littering), unlike simple frame differencing
    which only fires on frame-to-frame motion.
  - After open->close morphological cleanup, its frame-to-frame noise
    (std of foreground-pixel ratio) drops to ~0.001-0.005, on par with
    frame differencing's raw cleanliness.
  - Runs at ~70-78 fps at 640px width on a single CPU core in testing,
    comfortably real-time for CHAD's ~25-30fps source and scalable to
    SENTINELAI's 4 camera feeds with one worker per stream.
  - More stable than KNN, which kept a high noise std (~0.11-0.14) even
    after the same cleanup -- KNN appears sensitive to global illumination
    shifts (e.g. passing clouds) in a way MOG2's Gaussian mixture model is not.

FULL-DATASET UPDATE (see full_dataset_eval.py, all 412 clips): on the whole
CHAD dataset, MOG2 (+cleanup) actually beats Frame Differencing on recall --
72.05% vs 59.97% overall actor-recall, 83.09% vs 74.89% anomaly-frame-recall
-- reversing the original 4-clip pick. The tradeoff: MOG2 also flags nearly
2x the frames as motion (49.4% vs 28.6% dataset-wide), so more frames get
forwarded to the expensive YOLOv8 stage.

Even so, MOG2's adaptive background model is not immune to the same failure
mode Frame Differencing has: on the worst clip found (4_070_0, an outdoor
cafe scene with mostly-seated people), a continuously-present actor still
went undetected for 318 CONSECUTIVE frames (10.6s @30fps) -- past what a
downstream tracker (DeepSORT's max_age is typically 30-70 frames) can
bridge. MOG2's own background model eventually absorbs a long-stationary
person into the "background" it's adapting to, same underlying problem as
Frame Differencing, just slower to trigger.

SAFETY-NET FIX (new): a periodic override -- force has_motion=True at least
once every `safety_net_k` frames, regardless of the mask. Bounds the
worst-case detection gap to exactly `safety_net_k` frames by construction.
On 4_070_0: no safety net = 318-frame blackout (10.6s); k=30 = 29-frame
blackout (0.97s), for +2.3 percentage points more frames forwarded. A
force-flagged frame still goes to Block 2 (YOLOv8) as a normal full frame --
YOLOv8 doesn't need motion to find a seated person in a still image,
so this only had to guarantee the frame gets *sent*. Set safety_net_k=None
to disable and restore the original pure-motion behavior.

MULTI-CAMERA PHASE STAGGER (new, opt-in via `safety_net_offset`): with 4
camera streams each running their own PreDetector at k=30, all 4 safety-net
triggers land on the same global frame index by default (frame 0, 30, 60, ...
for every camera) -- one of several predictable sources of simultaneous
worst-case load on Block 2 (person detection), since all 4 streams force a
frame through at the same instant every second. `safety_net_offset` shifts
where in the k-frame cycle a given camera's forced frames fall, so four
cameras with offsets spread across [0, k/4, k/2, 3k/4] force their frames at
different instants instead of together. This only changes *when* forced
frames happen, not *how many* -- the per-camera flagged-frame rate and
blackout bound are unaffected, and `safety_net_offset=0` (the default)
reproduces the exact original behavior used in the validated 412-clip run,
so nothing about those already-reported numbers changes unless a
non-zero offset is explicitly passed.

Usage:
    from predetection_mog2_final import PreDetector
    pd = PreDetector(safety_net_k=30)   # or safety_net_k=None for old behavior
    for frame in frames:
        motion_mask, has_motion = pd.process(frame)
        if has_motion:
            # forward frame / ROI crop to Block 2 (YOLOv8 person detection)
            ...

    # 4 camera streams, staggered so their safety-net frames don't all
    # land on the same instant:
    k = 30
    detectors = [PreDetector(safety_net_k=k, safety_net_offset=i * k // 4)
                 for i in range(4)]
"""
import cv2
import numpy as np

KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


class PreDetector:
    def __init__(self, history=120, var_threshold=25, min_motion_ratio=0.001,
                 resize_width=640, safety_net_k=30, safety_net_offset=0):
        self.sub = cv2.createBackgroundSubtractorMOG2(
            history=history, varThreshold=var_threshold, detectShadows=True)
        self.min_motion_ratio = min_motion_ratio
        self.resize_width = resize_width
        self.safety_net_k = safety_net_k
        self.safety_net_offset = (safety_net_offset % safety_net_k) if safety_net_k else 0
        self.frame_idx = 0

    def _resize(self, frame):
        h, w = frame.shape[:2]
        scale = self.resize_width / w
        return cv2.resize(frame, (self.resize_width, int(h * scale)))

    def process(self, frame_bgr):
        """Returns (cleaned_binary_mask, has_motion: bool)."""
        frame = self._resize(frame_bgr)
        raw_mask = self.sub.apply(frame)
        fg_only = (raw_mask == 255).astype(np.uint8) * 255  # drop shadow (127) pixels
        clean = cv2.morphologyEx(fg_only, cv2.MORPH_OPEN, KERNEL, iterations=1)
        clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, KERNEL, iterations=2)
        motion_ratio = clean.mean() / 255.0

        is_safety_net_frame = bool(
            self.safety_net_k
            and (self.frame_idx + self.safety_net_offset) % self.safety_net_k == 0)
        self.frame_idx += 1

        has_motion = (motion_ratio > self.min_motion_ratio) or is_safety_net_frame
        return clean, has_motion

    def bounding_boxes(self, clean_mask, min_area=80):
        """Optional helper: connected-component boxes to pass as ROI crops to Block 2."""
        contours, _ = cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for c in contours:
            if cv2.contourArea(c) >= min_area:
                x, y, w, h = cv2.boundingRect(c)
                boxes.append((x, y, w, h))
        return boxes


if __name__ == "__main__":
    import sys
    cap = cv2.VideoCapture(sys.argv[1] if len(sys.argv) > 1 else 0)
    pd = PreDetector()
    n, flagged = 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        _, has_motion = pd.process(frame)
        n += 1
        flagged += int(has_motion)
    print(f"{flagged}/{n} frames flagged for downstream detection ({100*flagged/max(n,1):.1f}%)")
