"""
SENTINELAI runtime - Module 3: Person Re-Identification & Tracking (DeepSORT)
=============================================================================
Gives every detected person an ID (P001, P002, ...) that stays with them
from frame to frame.

How DeepSORT decides who is who (deep-sort-realtime library):
  - motion   : a Kalman filter predicts where each known person should be in
               the next frame, so a box close to that prediction is likely them;
  - looks    : a MobileNetV2 network turns each person's crop into an
               "appearance fingerprint", so someone hidden for a moment can be
               recognised again when they reappear (re-identification).
A new person must be seen `n_init` frames in a row before they get an ID;
someone missing for more than `max_age` frames is dropped.

Changes on top of the library's defaults:
  - IDs are numbered in the order people are CONFIRMED. The library also uses
    up numbers on short-lived "maybe" tracks, which would make IDs jump
    (P001, P004, P009 ...).
  - Once a person is confirmed, the frames where they were still a "maybe"
    get their ID too, so their box is labelled from the first frame they
    appeared, not from their third.
  - Re-entry (proposal: "individuals who leave the camera field of view and
    return are matched to their prior ID where appearance confidence
    permits"): DeepSORT forgets a person after `max_age` frames (about 1 s).
    Here every ID keeps an average appearance fingerprint for
    `reentry_window` frames after it was last seen. When DeepSORT confirms a
    "new" person, their fingerprint is compared with the people who have
    left -- or who have been missing for at least `n_init` frames, e.g.
    someone who reappears from behind a car far from where DeepSORT expected
    them (their old track is then closed, so one ID is never on two boxes);
    if one is close enough (cosine distance <= reentry_max_distance)
    AND clearly closer than the next-best (by reentry_margin, so two people
    who look alike are not guessed between), the old ID is given back.
    Settings were chosen on CHAD clips by tools/eval_tracking_chad.py
    (40 segments of 30 s; 20 "dev" to choose, 20 "test" to report;
    docs/tracking_benchmark.json). Looser matching (0.10-0.25) cut ID
    switches and split IDs a little but LOWERED IDF1 (0.620 -> 0.599 on dev):
    CHAD's people are small, so appearance fingerprints are weak and some
    "returning" people were really someone else. The strict 0.05 keeps IDF1
    (dev 0.6200 vs 0.6198 without re-entry, test 0.5948 both) while still
    giving back IDs when the match is very clear.
"""
import numpy as np
from deep_sort_realtime.deep_sort.track import TrackState
from deep_sort_realtime.deepsort_tracker import DeepSort

DEFAULT_PARAMS = {
    "max_age": 30,               # frames a lost person is remembered (~1 s at 30 fps)
    "n_init": 3,                 # frames in a row before a new person gets an ID
    "max_cosine_distance": 0.2,  # how alike two appearances must be to match
    "nn_budget": 100,            # appearance samples kept per person (unbounded slows long videos)
}
REENTRY_PARAMS = {
    "reentry": True,
    "reentry_window": 900,          # frames a departed person can come back in (~30 s at 30 fps)
    "reentry_max_distance": 0.05,   # fingerprint distance to accept a returning person (strict: see below)
    "reentry_margin": 0.03,         # best candidate must beat the runner-up by this much
}


def _unit(v):
    v = np.asarray(v, dtype=np.float64).ravel()
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


class PersonTracker:
    """One tracker per video: IDs start again at P001 for every video."""

    def __init__(self, **params):
        self.params = {**DEFAULT_PARAMS, **REENTRY_PARAMS, **params}
        self.ds = DeepSort(embedder="mobilenet", half=True, bgr=True, embedder_gpu=True,
                           **{k: self.params[k] for k in DEFAULT_PARAMS})
        self.display_ids = {}  # DeepSORT's own track id -> "P001"
        self.pending = {}      # track id -> [(people list, index)] seen while still a "maybe"
        self.next_number = 1
        self.frame_no = 0
        self.owner = {}        # "P001" -> DeepSORT track id currently carrying it
        self.gallery = {}      # "P001" -> {"sum": fingerprint sum, "n": count, "last": frame_no}
        self.tent_feats = {}   # track id -> fingerprints seen while still a "maybe"
        self.reentries = 0     # IDs given back to returning people

    @staticmethod
    def _raw(people):
        raw = [([p["box"][0], p["box"][1], p["box"][2] - p["box"][0], p["box"][3] - p["box"][1]],
                p["conf"], "person") for p in people]
        if any(w <= 0 or h <= 0 for (_, _, w, h), _, _ in raw):
            # the library silently drops zero-size boxes, which would misalign `others`
            raise ValueError("Detection with zero width or height reached the tracker.")
        return raw

    def embed(self, frame, people):
        """Appearance fingerprints for these boxes (what update() computes itself);
        used by tools/eval_tracking_chad.py to cache them once per clip."""
        return self.ds.generate_embeds(frame, self._raw(people)) if people else []

    def _remember(self, pid, feat):
        if feat is None:
            return
        g = self.gallery.get(pid)
        if g is None:
            g = self.gallery[pid] = {"sum": np.zeros_like(feat), "n": 0, "last": self.frame_no}
        g["sum"] += feat
        g["n"] += 1
        g["last"] = self.frame_no

    def _assign(self, tid, feat, tracks, used):
        """Display ID for a track DeepSORT has just confirmed: a returning
        person's old ID if the appearance match is clear, else the next number."""
        feats = self.tent_feats.pop(tid, []) + ([feat] if feat is not None else [])
        p = self.params
        if p["reentry"] and feats and self.gallery:
            by_id = {t.track_id: t for t in tracks}
            gone = lambda owner: owner not in by_id or by_id[owner].time_since_update >= p["n_init"]  # noqa: E731
            q = _unit(np.mean(feats, axis=0))
            cands = sorted((1.0 - float(q @ _unit(g["sum"])), pid) for pid, g in self.gallery.items()
                           if gone(self.owner.get(pid)) and pid not in used
                           and self.frame_no - g["last"] <= p["reentry_window"])
            if cands and cands[0][0] <= p["reentry_max_distance"] and (
                    len(cands) == 1 or cands[1][0] - cands[0][0] >= p["reentry_margin"]):
                pid = cands[0][1]
                old = by_id.get(self.owner.get(pid))
                if old is not None:  # still remembered by DeepSORT: close it, the ID moves on
                    old.state = TrackState.Deleted
                self.reentries += 1
                self.owner[pid] = tid
                return pid
        pid = f"P{self.next_number:03d}"
        self.next_number += 1
        self.owner[pid] = tid
        return pid

    def update(self, frame, people, embeds=None):
        """`people` is one frame's detections: [{"box": [x1, y1, x2, y2], "conf": c}, ...].
        Sets p["id"] on each to "P001"-style once that person is confirmed,
        or None while the tracker isn't sure yet. Returns the same list.
        `embeds` (optional) are precomputed fingerprints from embed()."""
        self.frame_no += 1
        for p in people:
            p["id"] = None
        raw = self._raw(people)
        # `others` carries each detection's index through the tracker, so every
        # track can be tied back to exactly the box it was matched with
        tracks = self.ds.update_tracks(raw, embeds=embeds, frame=frame if embeds is None else None,
                                       others=list(range(len(people))))

        alive = {t.track_id for t in tracks}
        # IDs on a box in this frame can't be given to anyone else
        used = {self.display_ids[t.track_id] for t in tracks
                if t.time_since_update == 0 and t.track_id in self.display_ids}
        for t in tracks:
            if t.time_since_update != 0:
                continue  # not matched to a box in this frame
            i = t.get_det_supplementary()
            if i is None:
                continue
            try:
                feat = _unit(t.get_feature())
            except (IndexError, TypeError):
                feat = None
            if t.is_confirmed():
                if t.track_id not in self.display_ids:
                    pid = self._assign(t.track_id, feat, tracks, used)
                    self.display_ids[t.track_id] = pid
                    used.add(pid)
                    for past_people, j in self.pending.pop(t.track_id, []):
                        past_people[j]["id"] = pid
                pid = self.display_ids[t.track_id]
                people[i]["id"] = pid
                self._remember(pid, feat)
            elif t.is_tentative():
                self.pending.setdefault(t.track_id, []).append((people, i))
                if feat is not None:
                    self.tent_feats.setdefault(t.track_id, []).append(feat)
        for tid in list(self.pending):  # "maybe" tracks the library has dropped
            if tid not in alive:
                del self.pending[tid]
        for tid in list(self.tent_feats):
            if tid not in alive:
                del self.tent_feats[tid]
        if len(self.gallery) > 500:  # long live sessions: forget people gone longer than the window
            for pid in [k for k, g in self.gallery.items()
                        if self.frame_no - g["last"] > self.params["reentry_window"]
                        and self.owner.get(k) not in alive]:
                del self.gallery[pid]
        return people
