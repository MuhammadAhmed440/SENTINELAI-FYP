"""
SENTINELAI - Block 2 (Person Detection) - FINAL chosen implementation
=========================================================================
Model: YOLOv8l (COCO-pretrained), filtered to the "person" class (COCO
       class 0), consuming the full frame Block 1 forwards.

Why yolov8l (see block2_persondetector_report.md for the full comparison
against YOLO11/YOLO26 and the n/s/m/l/x variant tradeoffs -- this section
records the FINAL decision after real hardware numbers came in):
  - Benchmarked on the actual deployment GPU (RTX 3060 Laptop), not
    literature numbers -- block2_yolo_benchmark.py, 150 real CHAD frames,
    both one-frame-at-a-time (sequential) and batched(x4):
        yolov8n: 69.2 fps seq / 170.1 fps batched
        yolov8s: 68.4 fps seq / 146.4 fps batched
        yolov8m: 60.2 fps seq / 83.5 fps batched
        yolov8l: 49.0 fps seq /  58.1 fps batched
        yolov8x: 33.4 fps seq /  37.5 fps batched
  - Demand model: 4 camera streams x 30fps source x 30.96% Block-1-flagged
    fraction (Frame Differencing, k=30 safety net, full-412-clip result)
    = ~37.2 fps average load on a single shared Block 2 worker.
  - yolov8l clears that bar with 1.32x margin even WITHOUT batching (49.0
    vs 37.2 fps) -- so Block 2 does NOT need a multi-stream batching/
    queueing architecture: process frames one at a time, in whatever order
    they arrive from the 4 streams. yolov8x is the only variant that's
    actually disqualified -- it can't sustain the average load at all
    (0.9x margin on the RTX 3060 Laptop), not just bursts.
  - Given l clears comfortably on the simple architecture, it's picked
    over s/m/n for the extra accuracy (52.9 vs 44.9/50.2/37.3 mAP50-95)
    since that accuracy is "free" once the throughput bar is cleared.
  - Bursts (several cameras flagged at once) can still briefly exceed
    49fps -- expected and acceptable for a surveillance pipeline as long
    as frames queue rather than drop during them (same "bound it, don't
    chase eliminating it" logic as Block 1's safety net). This module
    does not implement that queue itself -- it's a scheduling concern for
    whatever wraps multiple camera streams around PersonDetector, not
    something PersonDetector needs to know about.

Model family (YOLOv8 vs YOLO11/YOLO26): staying on YOLOv8 rather than a
newer generation, because it's the model SENTINELAI's supervisor-accepted
architecture names specifically, and it's the most mature/best-documented
option for an FYP timeline -- see block2_persondetector_report.md.

Class handling: COCO's "person" class (id 0) is used directly from stock
COCO-pretrained weights -- no fine-tuning. CHAD's ground-truth boxes are
person boxes, so a stock person detector is the right tool without extra
training data or GPU time.

Frame handling: consumes FULL FRAMES, not motion-cropped ROIs -- this
matches Block 1's own documented caveat (predetection_framediff_final.py)
that the safety net guarantees a frame gets *sent*, not that the motion
mask localizes the person within it. A force-flagged frame from Block 1
may have an empty motion mask but still contain a real, stationary
person -- YOLOv8 finds them from the full image regardless of what the
motion mask says.

Usage:
    from predetection_framediff_final import PreDetector
    from block2_persondetector import PersonDetector

    predetector = PreDetector(safety_net_k=30)
    person_detector = PersonDetector()
    for frame in frames:
        _, has_motion = predetector.process(frame)
        if has_motion:
            detections = person_detector.detect(frame)
            # each detection: (x1, y1, x2, y2, confidence), in the ORIGINAL
            # frame's pixel coordinates -- forward to Block 3 (DeepSORT)
"""
import cv2
import numpy as np

PERSON_CLASS = 0  # COCO class 0 = "person"


class PersonDetector:
    def __init__(self, weights="yolov8l.pt", conf_threshold=0.4, device=None):
        from ultralytics import YOLO
        import torch
        self.model = YOLO(weights)
        self.conf_threshold = conf_threshold
        self.device = device if device is not None else (0 if torch.cuda.is_available() else "cpu")

    def predict_arrays(self, frames_bgr):
        """Core call shared by detect()/detect_batch(): runs the model once on
        a list of frames (one batched GPU call) and returns, per frame, a pair
        (boxes float32 [k,4] as x1,y1,x2,y2 in ORIGINAL frame pixels,
        confidences float32 [k]), already filtered to the person class and
        to conf >= self.conf_threshold."""
        if len(frames_bgr) == 0:
            return []
        results = self.model.predict(
            list(frames_bgr), classes=[PERSON_CLASS], conf=self.conf_threshold,
            device=self.device, verbose=False)
        out = []
        for r in results:
            out.append((r.boxes.xyxy.cpu().numpy().astype(np.float32).reshape(-1, 4),
                        r.boxes.conf.cpu().numpy().astype(np.float32).reshape(-1)))
        return out

    def detect(self, frame_bgr):
        """Returns a list of (x1, y1, x2, y2, confidence) tuples in the
        ORIGINAL frame's pixel coordinates -- one per detected person,
        already filtered to the person class and confidence threshold."""
        return self.detect_batch([frame_bgr])[0]

    def detect_batch(self, frames_bgr):
        """Batched detect(): one GPU call for several frames -- e.g. one
        flagged frame from each camera stream. Batching across streams is how
        the deployed pipeline should call Block 2: on the RTX 3060 Laptop GPU
        it roughly doubles throughput for the small variants (per-call
        overhead, not compute, dominates one-frame-at-a-time calls).
        Returns one detection list per input frame, same format as detect()."""
        return [[(float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(c))
                 for b, c in zip(boxes, confs)]
                for boxes, confs in self.predict_arrays(frames_bgr)]


if __name__ == "__main__":
    import sys
    import time
    cap = cv2.VideoCapture(sys.argv[1] if len(sys.argv) > 1 else 0)
    pd = PersonDetector()
    n, n_det = 0, 0
    t0 = time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        dets = pd.detect(frame)
        n += 1
        n_det += len(dets)
    elapsed = time.perf_counter() - t0
    print(f"{n} frames, {n_det} person detections ({n_det/max(n,1):.2f}/frame), "
          f"{n/max(elapsed,1e-9):.1f} fps")
