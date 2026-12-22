"""
Convert CHAD's own skeleton annotations (a trusted LOCAL .pkl file) into the
sentinel-skeleton-v1 JSON format that the app accepts as an upload.

    .venv\\Scripts\\python.exe -m sentinel_runtime.tools.chad_to_skeleton --clip 2_002_0 --start 0 --frames 300 --out skel.json

CHAD stores, per frame, {person_id: (box (x, y, w, h), keypoints)} with 17
COCO keypoints written as (y, x, confidence) -- checked against the boxes:
100% of points fall inside their person's box read as (y, x), 4.9% as (x, y).
This tool swaps them to the usual (x, y, confidence).

Pickle files can run code when opened, so only use this on CHAD files you
trust (the app itself never opens uploaded pickles).
"""
import argparse
import json
import math
import os
import pickle

import cv2

FYP = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def convert(clip, start=0, frames=None):
    ann_path = os.path.join(FYP, "CHAD_Meta", "annotations", f"{clip}.pkl")
    with open(ann_path, "rb") as f:
        ann = pickle.load(f)
    cap = cv2.VideoCapture(os.path.join(FYP, "CHAD_Videos", f"{clip}.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if clip == "4_008_0":  # its video is 1920x1080 but its annotations are in 1280x720 space (audit finding)
        width, height = 1280, 720
    last = max(ann) if ann else 0
    end = last + 1 if frames is None else min(last + 1, start + frames)
    out = []
    for idx in range(start, end):
        # CHAD: (y, x, c) -> (x, y, c). 5.7% of CHAD points (clip 2_002_0) have NaN confidence;
        # NaN isn't valid JSON, and the format says confidence 0 = missing, so they become 0.
        people = [{"id": str(pid), "keypoints": [[round(float(x), 1), round(float(y), 1),
                                                   round(float(c), 3) if math.isfinite(c) else 0.0]
                                                  for y, x, c in kp]}
                  for pid, (_box, kp) in ann.get(idx, {}).items()]
        out.append({"i": idx - start, "people": people})
    return {"format": "sentinel-skeleton-v1", "fps": round(fps, 3), "width": width, "height": height,
            "layout": "coco17", "source": f"CHAD {clip}, frames {start}-{end - 1}", "frames": out}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--clip", required=True, help="CHAD clip name, e.g. 2_002_0")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--frames", type=int, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    doc = convert(a.clip, a.start, a.frames)
    with open(a.out, "w") as f:
        json.dump(doc, f)
    n = sum(len(fr["people"]) for fr in doc["frames"])
    print(f"wrote {a.out}: {len(doc['frames'])} frames, {n} skeletons, {doc['width']}x{doc['height']} @ {doc['fps']} fps")
