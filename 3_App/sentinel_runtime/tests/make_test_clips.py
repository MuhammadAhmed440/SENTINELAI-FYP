"""
Builds the input files used to test the runtime backend.

CHAD test clips are cut from videos the earlier evaluations never used
(block1_2_pipeline_eval.py ran 1_001_0 .. 1_004_0 only). Next to each clip we
save CHAD's own ground-truth person boxes, so the test can check the model's
answers against the correct ones instead of just "it returned something".

Run from the FYP folder:
    .venv\\Scripts\\python.exe sentinel_runtime\\tests\\make_test_clips.py
"""
import json
import os
import pickle

import cv2
import numpy as np

FYP = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(FYP, "sentinel_runtime", "tests", "data")
N = 300  # frames per CHAD test clip (~10 s)

CHAD_CLIPS = [
    # (output name, CHAD clip, first frame, what it is, codec)
    # A-C use OpenCV's default mp4v codec, which browsers can NOT play -- that
    # is deliberate: they exercise the page's backend-drawn frame viewer.
    # H is H.264, which browsers play, so it exercises the normal video player.
    ("A_2_002_0_multi_person.mp4", "2_002_0", 2, "camera 2, up to 5 people", "mp4v"),
    ("B_3_scene_people.mp4", None, None, "camera 3, people present (picked below)", "mp4v"),
    ("C_2_003_0_no_people.mp4", "2_003_0", 0, "camera 2, CHAD annotates nobody", "mp4v"),
    ("H_4_scene_h264.mp4", None, None, "camera 4, people present, H.264 (picked below)", "h264"),
    # same frames as A but H.264, so the browser's own player can show large
    # people (H's people are ~75 px tall -- too small for most skeletons)
    ("I_2_002_0_h264.mp4", "2_002_0", 2, "camera 2, up to 5 people, H.264", "h264"),
    # exactly 2 people in view: the proposal's speed target is ">= 15 fps with 2 users"
    ("J_2_003_0_two_people_h264.mp4", "2_003_0", 1329, "camera 2, 2 people throughout, H.264", "h264"),
]


def pick_clip(camera):
    """Clip from this camera + start frame with the most frames holding >= 2 people."""
    best = None
    for name in sorted(os.listdir(os.path.join(FYP, "CHAD_Meta", "annotations"))):
        # 4_008_0's video is 1920x1080 but its boxes are in 1280x720 space (see audit)
        if not name.startswith(f"{camera}_") or name.startswith("4_008_0"):
            continue
        ann = pickle.load(open(os.path.join(FYP, "CHAD_Meta", "annotations", name), "rb"))
        n = max(ann) + 1
        counts = np.array([len(ann.get(i, {})) for i in range(n)])
        score = np.convolve((counts >= 2).astype(int), np.ones(N, int), "valid")
        s = int(score.argmax())
        if best is None or score[s] > best[2]:
            best = (name[:-4], s, int(score[s]))
    return best[0], best[1]


def open_writer(path, codec, fps, size):
    if codec == "h264":  # Windows Media Foundation has an H.264 encoder built in
        writer = cv2.VideoWriter(path, cv2.CAP_MSMF, cv2.VideoWriter_fourcc(*"H264"), fps, size)
    else:
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"Could not open a {codec} video writer for {path}")
    return writer


def cut_clip(clip, start, out_name, codec="mp4v"):
    ann = pickle.load(open(os.path.join(FYP, "CHAD_Meta", "annotations", f"{clip}.pkl"), "rb"))
    cap = cv2.VideoCapture(os.path.join(FYP, "CHAD_Videos", f"{clip}.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = open_writer(os.path.join(OUT, out_name), codec, fps, (w, h))
    gt = {}
    idx = 0
    while idx < start + N:  # read sequentially; seeking is not frame-exact on all codecs
        ok, frame = cap.read()
        if not ok:
            break
        if idx >= start:
            writer.write(frame)
            local = idx - start
            gt[local] = [[b[0], b[1], b[0] + b[2], b[1] + b[3], pid]  # CHAD box is (x, y, w, h)
                         for pid, (b, _kp) in ann.get(idx, {}).items()]
        idx += 1
    cap.release()
    writer.release()
    with open(os.path.join(OUT, out_name.replace(".mp4", "_groundtruth.json")), "w") as f:
        json.dump({"source_clip": clip, "start_frame": start, "n_frames": len(gt),
                   "box_format": "x1,y1,x2,y2,person_id", "frames": gt}, f)
    n_people = sum(len(v) for v in gt.values())
    print(f"{out_name}: {clip} frames {start}-{start + len(gt) - 1}, {w}x{h} @ {fps:.2f} fps, "
          f"{codec}, {n_people} ground-truth person boxes")


def make_synthetic_no_people(out_name):
    """A made-up video (not CHAD at all): moving shapes, no people."""
    w, h, fps = 640, 360, 30
    writer = cv2.VideoWriter(os.path.join(OUT, out_name), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for i in range(150):
        frame = np.full((h, w, 3), 90, np.uint8)
        cv2.rectangle(frame, (20 + 3 * i, 60), (120 + 3 * i, 140), (40, 160, 220), -1)
        cv2.circle(frame, (600 - 3 * i, 250), 40, (60, 200, 90), -1)
        writer.write(frame)
    writer.release()
    print(f"{out_name}: synthetic, {w}x{h}, 150 frames, moving shapes, no people")


def main(only=None):
    os.makedirs(OUT, exist_ok=True)
    for out_name, clip, start, _desc, codec in CHAD_CLIPS:
        if only and not out_name.startswith(only):
            continue
        if clip is None:
            clip, start = pick_clip(out_name.split("_")[1])
        cut_clip(clip, start, out_name, codec)
    if only:
        return
    make_synthetic_no_people("D_synthetic_shapes.mp4")

    # Files the backend must REFUSE
    with open(os.path.join(OUT, "E_fake_video.mp4"), "w") as f:
        f.write("This is plain text pretending to be a video.\n" * 50)
    open(os.path.join(OUT, "F_empty.mp4"), "wb").close()
    with open(os.path.join(OUT, "G_notes.txt"), "w") as f:
        f.write("not a video\n")
    print("E_fake_video.mp4, F_empty.mp4, G_notes.txt: invalid inputs")


if __name__ == "__main__":
    import sys
    main(only=sys.argv[1] if len(sys.argv) > 1 else None)  # e.g. "H" to build just clip H
