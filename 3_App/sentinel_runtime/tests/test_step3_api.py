"""
Step 3 test, server side: tracking reaches the API and the page. Needs the
server running (see test_step1_api.py). Uses short 3-second runs to keep
GPU use low.

Expectations, fixed before the first run:
  tracking on (default) : every person has an "id" key, "tracks" lists each
                          ID once, unique_people == len(tracks), IDs are
                          P001, P002 ... with no gaps
  tracking off          : no "id" keys, no tracks, unique_people is null
  colours               : the page and the backend use the same ID colours
"""
import os
import re
import sys

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)
from sentinel_runtime.video_pipeline import ID_COLORS_HEX, NO_ID_COLOR_HEX  # noqa: E402
from test_step1_api import BASE, upload, wait_done  # noqa: E402

results = []


def record(name, passed, **details):
    results.append(passed)
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: {details}")


def main():
    job = wait_done(upload("H_4_scene_h264.mp4", max_seconds=3).json()["job_id"])
    res = requests.get(f"{BASE}/api/jobs/{job['job_id']}/results", timeout=30).json()
    people = [p for f in res["frames"] for p in f["people"]]
    ids = sorted({p["id"] for p in people if p.get("id")}, key=lambda s: int(s[1:]))
    expected_ids = [f"P{i:03d}" for i in range(1, len(ids) + 1)]
    record("tracking on by default",
           all("id" in p for p in people) and [t["id"] for t in res["tracks"]] == ids == expected_ids
           and res["summary"]["unique_people"] == len(ids) and res["settings"]["tracking"] is not None,
           unique_people=res["summary"]["unique_people"], ids=ids,
           untracked_boxes=sum(1 for p in people if p.get("id") is None),
           tracks=[(t["id"], t["first_t"], t["last_t"], t["frames_seen"]) for t in res["tracks"]])

    job = wait_done(upload("H_4_scene_h264.mp4", max_seconds=3, track="false").json()["job_id"])
    res = requests.get(f"{BASE}/api/jobs/{job['job_id']}/results", timeout=30).json()
    people = [p for f in res["frames"] for p in f["people"]]
    record("tracking off when asked",
           not any("id" in p for p in people) and res["tracks"] == []
           and res["summary"]["unique_people"] is None and res["settings"]["tracking"] is None,
           boxes=len(people), tracks=res["tracks"], unique_people=res["summary"]["unique_people"])

    page = requests.get(f"{BASE}/video", timeout=10).text
    js_colors = re.findall(r'"(#[0-9a-f]{6})"', re.search(r"const ID_COLORS = \[(.*?)\];", page, re.S).group(1))
    js_none = re.search(r'const NO_ID_COLOR = "(#[0-9a-f]{6})"', page).group(1)
    record("page and backend use the same ID colours",
           js_colors == ID_COLORS_HEX and js_none == NO_ID_COLOR_HEX,
           page=len(js_colors), backend=len(ID_COLORS_HEX))

    print(f"\n{sum(results)}/{len(results)} tests passed")


if __name__ == "__main__":
    main()
