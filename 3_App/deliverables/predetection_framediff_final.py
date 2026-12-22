"""
SENTINELAI - Block 1 (Pre-Detection) - REVISED final choice after ground-truth testing
=========================================================================================
Algorithm: Frame Differencing (thresholded absolute difference between
           consecutive grayscale frames, Gaussian-blurred), now with a
           periodic safety-net override (see "SAFETY-NET FIX" below).

Why this REPLACES the earlier MOG2 recommendation:
  The first comparison pass (compare_predetection.py) picked MOG2+cleanup over
  Frame Differencing on THEORETICAL grounds -- the concern that a simple
  frame-to-frame diff would miss a paused/slow-moving actor, which an adaptive
  background model wouldn't. That reasoning was never actually tested against
  ground truth.

  ground_truth_eval.py fixed that: it checks, frame by frame, whether each
  algorithm's motion mask actually overlaps CHAD's own annotated actor
  bounding boxes (not a proxy metric -- the real ground truth). Result, across
  all 4 sample clips (1650 annotated actor-frames total, including 762 labeled
  anomalous):

      Frame Differencing : 100.0% actor-recall, 100.0% anomaly-frame-recall  (3084/3084, 762/762)
      MOG2 (+cleanup)     :  99.4% actor-recall,  99.9% anomaly-frame-recall  (3064/3084, 761/762)
      Optical Flow        :  29.4% actor-recall,  31.5% anomaly-frame-recall  (907/3084, 240/762) (!)

FULL-DATASET UPDATE (see full_dataset_eval.py, all 412 clips): the 4-clip
result above badly overestimated real-world recall. At full scale, Frame
Differencing recalls only 59.97% of actor-frames overall (72.05% for MOG2),
and the single-vs-multi-person gap suggested by a small sample doesn't
actually hold up dataset-wide (both land within ~1 point of each other).

The real problem the full-dataset run exposed isn't the multi-person case --
it's that a continuously-present but near-stationary actor (e.g. someone
seated) can go undetected for the ENTIRE time they're in frame. On the worst
clip found (4_070_0, an outdoor cafe scene), a seated person went undetected
for 1,672 CONSECUTIVE frames (55.7s @30fps) with pure Frame Differencing --
far beyond what any downstream tracker (DeepSORT's max_age is typically
30-70 frames) can bridge. MOG2 alone did better but still blacked out for
318 frames (10.6s) on the same clip -- also not safe.

SAFETY-NET FIX (new): rather than trying to tune the motion threshold lower
(unpredictable false-positive cost, scene-dependent, and still doesn't
guarantee a bound) or switching wholesale to MOG2 (still not safe, and
~2x the frames forwarded downstream), this adds a periodic override: force
has_motion=True at least once every `safety_net_k` frames, regardless of
what the motion mask says. This bounds the worst-case detection gap to
exactly `safety_net_k` frames by construction -- validated on 4_070_0:
    no safety net : 1,672-frame blackout (55.7s)
    k=30          :    29-frame blackout (0.97s)  |  +3.2 percentage points frames forwarded
A force-flagged frame still goes through to Block 2 (YOLOv8) as a normal
full frame -- YOLOv8 doesn't need motion to find a seated person in a still
image, so this only had to guarantee the frame gets *sent*, not that the
motion mask itself localizes them. Set safety_net_k=None to disable and
restore the original pure-motion behavior.

CAVEAT (still real, not resolved by the safety net): the safety net bounds
*how long* an actor can go undetected -- it does not improve per-frame ROI
precision (PreDetector.bounding_boxes() on a force-flagged frame is still
whatever the motion mask computed, which may be empty). That's fine as long
as Block 2 consumes full frames rather than motion-cropped ROIs, which is
the current pipeline design.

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
    from predetection_framediff_final import PreDetector
    pd = PreDetector(safety_net_k=30)   # or safety_net_k=None for old behavior
    for frame in frames:
        motion_mask, has_motion = pd.process(frame)

    # 4 camera streams, staggered so their safety-net frames don't all
    # land on the same instant:
    k = 30
    detectors = [PreDetector(safety_net_k=k, safety_net_offset=i * k // 4)
                 for i in range(4)]
"""
import cv2
import numpy as np


class PreDetector:
    def __init__(self, thresh=25, min_motion_ratio=0.001, resize_width=640,
                 safety_net_k=30, safety_net_offset=0):
        self.thresh = thresh
        self.min_motion_ratio = min_motion_ratio
        self.resize_width = resize_width
        self.safety_net_k = safety_net_k
        self.safety_net_offset = (safety_net_offset % safety_net_k) if safety_net_k else 0
        self.prev_gray = None
        self.frame_idx = 0

    def _resize(self, frame):
        h, w = frame.shape[:2]
        scale = self.resize_width / w
        return cv2.resize(frame, (self.resize_width, int(h * scale)))

    def process(self, frame_bgr):
        """Returns (binary_motion_mask, has_motion: bool). First call always returns no-motion
        (unless frame 0 itself is a safety-net frame, e.g. safety_net_k=1 or
        safety_net_offset=0 with k=1)."""
        frame = self._resize(frame_bgr)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        is_safety_net_frame = bool(
            self.safety_net_k
            and (self.frame_idx + self.safety_net_offset) % self.safety_net_k == 0)
        self.frame_idx += 1

        if self.prev_gray is None:
            self.prev_gray = gray
            return np.zeros_like(gray), is_safety_net_frame

        diff = cv2.absdiff(gray, self.prev_gray)
        _, mask = cv2.threshold(diff, self.thresh, 255, cv2.THRESH_BINARY)
        self.prev_gray = gray
        motion_ratio = mask.mean() / 255.0
        has_motion = (motion_ratio > self.min_motion_ratio) or is_safety_net_frame
        return mask, has_motion

    def bounding_boxes(self, mask, min_area=80):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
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
