"""
SENTINELAI runtime - Module 3: movement tracking (trajectories)
===============================================================
Proposal, Module 3: "Trajectory history logging per person -- position over
time enabling movement pattern analysis and spatial zone monitoring."

The tracker (tracking.py) says WHO each box is. This file follows each
person's position over time and turns it into movement:
  - trail      : where their feet have been (the bottom-centre of their box),
                 drawn on the picture as a fading line
  - speed      : metres per second over the last second
  - direction  : which way they are moving in the picture (an arrow), and
                 whether that is towards or away from the camera
  - state      : standing / walking / running
  - distance   : metres walked since they first appeared
  - path       : their whole path, for the movement map and the database;
                 it is cut into pieces where they were away or a jump was ignored

How pixels become metres (an ESTIMATE, no camera calibration needed): a
standing adult's box is about head-to-feet, so its height in pixels is
taken as PERSON_HEIGHT_M metres. That gives metres-per-pixel at the
person's own distance from the camera, so a far-away person's small steps
and a nearby person's big steps both come out in metres. It is least
accurate when someone walks straight towards or away from the camera
(their feet then move little in the picture) and when someone sits or bends
(their box gets shorter). The numbers are labelled "estimated" in the app.

Noise: box edges jitter by a few pixels every frame, which would add up to
fake distance for someone standing still. The feet position is smoothed with
a One Euro filter (Casiez et al., CHI 2012; the same filter pose.py uses for
body points): strong smoothing while a person stands still, almost none while
they move, so jitter is removed without the trail lagging behind a walker. A
plain moving average lagged ~0.35 m behind a walker and under-counted short
walks by up to 18% (tests/test_step8_movement.py). Movement slower than
STILL_MPS is counted as standing.
"""
import math
from collections import deque

import cv2

PERSON_HEIGHT_M = 1.70      # assumed head-to-feet height of an adult (box height)
MIN_CUTOFF_HZ = 1.0         # One Euro: smoothing of a still person's feet (lower = smoother)
BETA = 5.0                  # One Euro: how fast smoothing relaxes with speed (per body height / s)
D_CUTOFF_HZ = 1.0           # One Euro: smoothing of the speed estimate it uses
HEIGHT_SMOOTH_S = 0.5       # box height (only used as the metre ruler) is averaged over this
SPEED_WINDOW_S = 1.0        # speed = distance covered over the last this-many seconds
STEP_S = 0.25               # path and distance are sampled this often
STILL_MPS = 0.25            # slower than this = standing (box jitter stays below it)
RUN_MPS = 2.5               # faster than this = running
GAP_S = 2.0                 # longer gaps (hidden, out of view) add no distance
JUMP_M = 1.0                # a position jump of more than this ...
JUMP_MPS = 8.0              # ... faster than a person can move is not walking: an ID passed
                            # between two people, or a video file starting again from the top
UNSEEN_S = 0.5              # after being unseen this long, a jump must also be no faster than
                            # running (RUN_MPS) to count; seen in demo video 2: an ID passed
                            # between two people 6.6 m apart after 1.5 s unseen (4.4 m/s)
TRAIL_S = 5.0               # how much of the trail is drawn on the picture
EDGE_PX = 3                 # a box this close to the picture's edge is cut off: its "feet" and height
                            # are not the person's, so it gives no movement measurement (seen 20 Oct:
                            # a walker cut by the bottom edge was labelled 3.5 m/s)
MIN_HISTORY_S = 0.5         # until a person has been seen this long, their movement is "new" (unknown)
MAX_PATH_POINTS = 2000      # per person, for very long live sessions (oldest thinned out)

ARROWS = {0: "→", 45: "↘", 90: "↓", 135: "↙", 180: "←", -135: "↖", -90: "↑", -45: "↗"}


def arrow_for(angle_deg):
    """Nearest of 8 arrows for an angle in picture coordinates (0 = right, 90 = down)."""
    best = min(ARROWS, key=lambda a: abs((angle_deg - a + 180) % 360 - 180))
    return ARROWS[best]


def describe(angle_deg):
    """Plain words for the movement direction in the picture."""
    a = (angle_deg + 360) % 360
    if 45 <= a < 135:
        return "towards camera"
    if 225 <= a < 315:
        return "away from camera"
    return "right" if a < 45 or a >= 315 else "left"


def _alpha(cutoff_hz, dt):
    tau = 1.0 / (2 * math.pi * cutoff_hz)
    return 1.0 / (1.0 + tau / dt)


class _Person:
    def __init__(self, t, x, y, h):
        self.sx, self.sy, self.sh = x, y, h   # smoothed feet position and box height (pixels)
        self.dx = self.dy = 0.0               # One Euro's smoothed velocity (pixels / s)
        self.t_last = t
        self.first_t = t
        self.hist_t = t                       # start of the current unbroken stretch of measurements
        self.samples = deque()                # (t, x, y, metres per pixel) every STEP_S, for speed
        self.path = [(t, x, y, 1)]            # whole path (pixels) every STEP_S; 1 = a new piece starts
                                              # here (after a gap or an ignored jump), 0 = continues
        self.trail = deque()                  # (t, x, y) for drawing, last TRAIL_S seconds
        self.distance_m = 0.0
        self.moving_s = 0.0
        self.max_speed = 0.0
        self.speed = 0.0
        self.angle = None
        self.state = "new"
        self.samples.append((t, x, y, PERSON_HEIGHT_M / max(h, 1.0)))


class MovementTracker:
    """One per video / live session. Call update(t, people) for every
    processed frame, in time order, after the tracker has set the IDs."""

    def __init__(self, person_height_m=PERSON_HEIGHT_M):
        self.person_height_m = person_height_m
        self.people = {}
        self.frame_size = None

    def update(self, t, people, frame_size=None):
        """Adds p["motion"] = {"speed", "dir", "arrow", "state", "distance_m"} to every
        tracked person in this frame. `t` is in seconds; frame_size = (width, height)."""
        if frame_size:
            self.frame_size = frame_size
        for p in people:
            pid = p.get("id")
            if not pid:
                continue
            x1, y1, x2, y2 = p["box"]
            fx, fy, h = (x1 + x2) / 2.0, y2, max(1.0, y2 - y1)
            m = self.people.get(pid)
            if self._cut_off(x1, x2, y2):    # feet or side outside the picture: no measurement
                if m is None:
                    continue
            elif m is None:
                m = self.people[pid] = _Person(t, fx, fy, h)
            else:
                self._step(m, t, fx, fy, h)
            moving = m.angle is not None and m.state in ("walking", "running")
            p["motion"] = {"speed": round(m.speed, 2), "state": m.state,
                           "arrow": arrow_for(m.angle) if moving else "·",
                           "dir": describe(m.angle) if moving else "still",
                           "distance_m": round(m.distance_m, 1)}
        return people

    def _cut_off(self, x1, x2, y2):
        if not self.frame_size or not self.frame_size[0]:
            return False
        W, H = self.frame_size
        return y2 >= H - EDGE_PX or x1 <= EDGE_PX or x2 >= W - EDGE_PX

    def _step(self, m, t, fx, fy, h):
        dt = t - m.t_last
        if dt <= 0:
            return
        jump_m = math.hypot(fx - m.sx, fy - m.sy) * self.person_height_m / max(1.0, min(h, m.sh))
        limit = JUMP_MPS if dt <= UNSEEN_S else RUN_MPS
        if dt > GAP_S or (jump_m > JUMP_M and jump_m / dt > limit):
            # hidden or away for a while, or an impossible jump: start again from the
            # new position without counting the distance in between
            m.sx, m.sy, m.sh = fx, fy, h
            m.dx = m.dy = 0.0
            m.samples.clear()
            m.trail.clear()
            m.samples.append((t, fx, fy, self.person_height_m / h))
            m.path.append((t, fx, fy, 1))
            m.t_last = t
            m.speed, m.state = 0.0, "new"
            m.hist_t = t
            return
        m.sh += (1.0 - math.exp(-dt / HEIGHT_SMOOTH_S)) * (h - m.sh)
        a_d = _alpha(D_CUTOFF_HZ, dt)   # One Euro filter on the feet position
        m.dx += a_d * ((fx - m.sx) / dt - m.dx)
        m.dy += a_d * ((fy - m.sy) / dt - m.dy)
        cutoff = MIN_CUTOFF_HZ + BETA * math.hypot(m.dx, m.dy) / m.sh
        a = _alpha(cutoff, dt)
        m.sx += a * (fx - m.sx)
        m.sy += a * (fy - m.sy)
        m.t_last = t
        m.trail.append((t, m.sx, m.sy))
        while m.trail and t - m.trail[0][0] > TRAIL_S:
            m.trail.popleft()
        if t - m.samples[-1][0] < STEP_S:
            return
        # a new sample every STEP_S: distance, speed, direction, state
        t0, x0, y0, s0 = m.samples[-1]
        scale = (s0 + self.person_height_m / m.sh) / 2.0
        seg_m = math.hypot(m.sx - x0, m.sy - y0) * scale
        m.samples.append((t, m.sx, m.sy, self.person_height_m / m.sh))
        while len(m.samples) > 2 and t - m.samples[1][0] >= SPEED_WINDOW_S:
            m.samples.popleft()
        m.path.append((t, m.sx, m.sy, 0))
        if len(m.path) > MAX_PATH_POINTS:
            m.path = _thin(m.path, 2)
        ta, xa, ya, sa = m.samples[0]
        span = t - ta
        if span > 0:
            dist = math.hypot(m.sx - xa, m.sy - ya) * (sa + self.person_height_m / m.sh) / 2.0
            m.speed = dist / span
            m.max_speed = max(m.max_speed, m.speed)
            if m.speed >= STILL_MPS:
                m.angle = math.degrees(math.atan2(m.sy - ya, m.sx - xa))
        measured = "standing" if m.speed < STILL_MPS else ("running" if m.speed > RUN_MPS else "walking")
        # the label says "new" for the first half second (too little history to judge),
        # but distance still follows the measured speed
        m.state = "new" if t - m.hist_t < MIN_HISTORY_S else measured
        # Distance counts only while the person is moving over the whole last second:
        # box jumps of a seated or partly hidden person cancel out over a second, real
        # walking doesn't. (Counting every 0.25 s step that looked fast added ~7 m in
        # 2 minutes to people sitting at tables in demo video 2.)
        if measured != "standing":
            m.distance_m += seg_m
            m.moving_s += t - t0

    # --- outputs -----------------------------------------------------------
    def trails(self, now=None, max_age=GAP_S):
        """{P-ID: [(x, y) ...]} recent feet positions in pixels, for drawing."""
        out = {}
        for pid, m in self.people.items():
            if now is not None and now - m.t_last > max_age:
                continue
            if len(m.trail) >= 2:
                out[pid] = [(x, y) for _, x, y in m.trail]
        return out

    def live_view(self, now, max_points=120):
        """Per person still in view: current movement plus their path as 0-1
        fractions of the picture (for the page's movement map)."""
        w, h = self.frame_size or (1.0, 1.0)
        out = {}
        for pid, m in self.people.items():
            path = m.path[-max_points:] if len(m.path) > max_points else m.path
            out[pid] = {"speed": round(m.speed, 2), "max_speed": round(m.max_speed, 2),
                        "state": m.state if now - m.t_last <= GAP_S else "out of view",
                        "arrow": arrow_for(m.angle) if m.angle is not None and m.state in ("walking", "running") else "·",
                        "dir": describe(m.angle) if m.angle is not None and m.state in ("walking", "running") else "still",
                        "distance_m": round(m.distance_m, 1), "seconds": round(m.t_last - m.first_t, 1),
                        "in_view": now - m.t_last <= GAP_S,
                        "path": [[round(x / w, 4), round(y / h, 4), b] for _, x, y, b in path]}
        return out

    def summary(self, max_points=300):
        """One row per person for the saved result: distance, speeds, time
        moving, and the path (pixels, thinned to at most max_points)."""
        rows = []
        for pid, m in sorted(self.people.items(), key=lambda kv: int(kv[0][1:])):
            seconds = m.t_last - m.first_t
            step = max(1, math.ceil(len(m.path) / max_points))
            rows.append({"id": pid, "distance_m": round(m.distance_m, 1),
                         "avg_speed": round(m.distance_m / m.moving_s, 2) if m.moving_s > 0 else 0.0,
                         "max_speed": round(m.max_speed, 2), "seconds": round(seconds, 1),
                         "moving_s": round(m.moving_s, 1),
                         "standing_s": round(max(0.0, seconds - m.moving_s), 1),
                         "path": [[round(t, 2), round(x, 1), round(y, 1), b] for t, x, y, b in _thin(m.path, step)]})
        return {"person_height_m": self.person_height_m, "frame_size": self.frame_size,
                "estimated": True, "people": rows}


def _thin(path, step):
    """Every `step`-th point, but never dropping the point where a new piece starts."""
    if step <= 1:
        return list(path)
    return [p for i, p in enumerate(path) if i % step == 0 or p[3]]


def movement_from_frames(frames, frame_size=None):
    """Movement of a finished video or saved session: sets p["motion"] on every
    tracked person in `frames` and returns the summary. It is always worked
    out again from the stored positions, so the database needs no extra table."""
    mt = MovementTracker()
    for f in frames:
        if f.get("analyzed", True) and f["people"]:
            mt.update(f["t"], f["people"], frame_size)
    return mt.summary()


def trails_at(frames, index, seconds=TRAIL_S):
    """{P-ID: [(x, y) ...]} feet positions over the `seconds` before frame
    `index` (5-point moving average), for drawing one saved frame with trails."""
    t_now = frames[index]["t"]
    pts = {}
    k = index
    while k >= 0 and t_now - frames[k]["t"] <= seconds:
        for p in frames[k]["people"]:
            if p.get("id"):
                x1, _, x2, y2 = p["box"]
                pts.setdefault(p["id"], []).append(((x1 + x2) / 2.0, y2))
        k -= 1
    out = {}
    for pid, seq in pts.items():
        if len(seq) < 3:
            continue
        seq.reverse()
        smooth = []
        for i in range(len(seq)):
            win = seq[max(0, i - 2):i + 3]
            smooth.append((sum(x for x, _ in win) / len(win), sum(y for _, y in win) / len(win)))
        out[pid] = smooth
    return out


def draw_trails(img, trails, scale, color_for_id):
    """Draws each person's recent path as a line that fades in thickness
    towards the past, ending in their feet. `scale` maps frame pixels to
    the picture's pixels; color_for_id(pid) gives a BGR colour."""
    for pid, pts in trails.items():
        color = color_for_id(pid)
        n = len(pts)
        for k in range(1, n):
            (xa, ya), (xb, yb) = pts[k - 1], pts[k]
            thick = 1 + int(4 * k / n)
            cv2.line(img, (int(xa * scale), int(ya * scale)), (int(xb * scale), int(yb * scale)),
                     color, thick, cv2.LINE_AA)
    return img
