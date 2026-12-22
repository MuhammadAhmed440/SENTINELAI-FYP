"""
SENTINELAI runtime - Module 1: sensor file input
=================================================
Reads a phone-sensor recording, recognises its format automatically,
converts it to one standard form and resamples it to a fixed rate.

Proposal Module 1 core functions covered here:
  - "CSV sensor files"                        : the formats below
  - "automatic input-type detection and       : parse_sensor_file() picks the
     format normalization -- all sources       format from the file itself and
     converted to standardized timestamped     returns the same structure for
     data packets"                             all of them (see Recording)
  - "configurable sampling rates per channel" : every channel is resampled to
                                                `rate_hz` (default 20 Hz, the
                                                rate of WISDM)

Formats (from their documentation and real files; see docs/RESEARCH_NOTES.md):
  AndroSensor       the app named in the proposal. Semicolon (default) or comma
                    separated, often with a "sep=;" first line; units in the
                    headers, e.g. "ACCELEROMETER X (m/s²)"; times in
                    "Time since start in ms" plus a local clock column whose
                    values look like 2015-08-25 14:32:43:035
  Sensor Logger     one CSV per sensor (or its .zip export): time (UTC epoch
                    nanoseconds), seconds_elapsed, z, y, x
  Physics Toolbox   time + gFx/gFy/gFz (g), ax/ay/az (m/s², no gravity),
                    wx/wy/wz (rad/s), Bx/By/Bz (µT)
  WISDM v1.1 raw    user,activity,timestamp,x,y,z; -- one recording per user,
                    activity labels kept
  simple CSV        a time column (s or ms) and x,y,z in m/s²

Standard form ("channels"):
  acc   acceleration INCLUDING gravity, m/s²   (what WISDM-style models use)
  lin   linear acceleration, gravity removed, m/s²
  grav  gravity, m/s²
  gyro  rotation rate, rad/s
  mag   magnetic field, µT
Sensor fusion and stream synchronisation across devices is Module 5 and is
NOT done here; each recording keeps its own clock.
"""
import csv
import io
import math
import re
import unicodedata
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import numpy as np

G = 9.80665
CHANNELS = {
    "acc": "acceleration incl. gravity (m/s²)",
    "lin": "linear acceleration, gravity removed (m/s²)",
    "grav": "gravity (m/s²)",
    "gyro": "rotation rate (rad/s)",
    "mag": "magnetic field (µT)",
}
MAX_GAP_S = 1.0          # longer pauses split a recording into segments (not interpolated across)
WISDM_ACTIVITIES = {"Walking", "Jogging", "Sitting", "Standing", "Upstairs", "Downstairs"}


class SensorFileError(ValueError):
    """The file can't be used; the message says why in plain words."""


@dataclass
class Recording:
    """One recording in standard form."""
    format: str
    name: str                                  # e.g. "user 33" for WISDM, else the file name
    start_utc: datetime | None                 # real clock time of t = 0, if the file has one
    rate_hz: float
    t: np.ndarray                              # seconds since start, evenly spaced within segments
    data: dict                                 # channel -> (n, 3) array (NaN where it has no data)
    labels: list | None = None                 # per-sample label (WISDM activity), else None
    channels: dict = field(default_factory=dict)   # channel -> facts about the raw data
    segments: list = field(default_factory=list)   # [(t_start, t_end)] of continuous stretches
    warnings: list = field(default_factory=list)

    def summary(self):
        return {"format": self.format, "name": self.name,
                "start_utc": self.start_utc.isoformat() if self.start_utc else None,
                "rate_hz": self.rate_hz, "samples": int(len(self.t)),
                # span from first to last reading (includes gaps) vs. how much data there actually is
                "duration_s": round(float(self.t[-1] - self.t[0]), 2) if len(self.t) else 0.0,
                "data_seconds": round(len(self.t) / self.rate_hz, 2),
                "channels": self.channels, "segments": [[round(a, 3), round(b, 3)] for a, b in self.segments],
                "labels": sorted(set(self.labels)) if self.labels else None, "warnings": self.warnings}


# --- small helpers ----------------------------------------------------------
def _norm(header):
    """Header text for matching: unicode-normalised, micro sign fixed, spaces collapsed, lower case."""
    h = unicodedata.normalize("NFKC", header).replace("µ", "μ")
    h = re.sub(r"\s+", " ", h).strip().rstrip(":").strip()
    return h.casefold()


def _decode(raw):
    if raw.startswith(b"\xef\xbb\xbf") or not raw:
        return raw.decode("utf-8-sig")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:  # e.g. re-saved by Excel on Windows
        return raw.decode("cp1252")


def _split_preamble(text):
    """Returns (delimiter or None, lines without an Excel "sep=" line)."""
    lines = text.splitlines()
    while lines and not lines[0].strip():
        lines.pop(0)
    if lines:
        m = re.match(r'^\s*"?sep=(.)"?\s*$', lines[0], re.I)
        if m:
            return m.group(1), lines[1:]
    return None, lines


def _guess_delimiter(line):
    counts = {d: line.count(d) for d in (";", ",", "\t")}
    best = max(counts, key=counts.get)
    return best if counts[best] else ","


def _number(cell, decimal_comma):
    cell = cell.strip()
    if not cell:
        return math.nan
    if decimal_comma:
        cell = cell.replace(",", ".")
    try:
        return float(cell)
    except ValueError:
        return math.nan


UNITS = {"m/s²": 1.0, "m/s^2": 1.0, "m/s2": 1.0, "ms-2": 1.0, "g": G, "rad/s": 1.0,
         "°/s": math.pi / 180, "deg/s": math.pi / 180, "degrees/s": math.pi / 180,
         "μt": 1.0, "ut": 1.0}


def _unit_factor(unit, where):
    u = _norm(unit).replace(" ", "")
    if u not in UNITS:
        raise SensorFileError(f"Unknown unit '{unit}' in column '{where}'.")
    return UNITS[u]


# --- format readers: each returns (format, [(name, start_utc, {channel: (t, xyz)}, labels_or_None)]) ---
ANDRO_SENSORS = {"accelerometer": "acc", "linear acceleration": "lin", "gravity": "grav",
                 "gyroscope": "gyro", "magnetic field": "mag"}
ANDRO_COL = re.compile(r"^(accelerometer|linear acceleration|gravity|gyroscope|magnetic field) ([xyz]) \((.*)\)$")
ANDRO_DATE = re.compile(r"(\d{4})-(\d{2})-(\d{2})[ T](\d{2})[:\-](\d{2})[:\-](\d{2})[:._,](\d{1,3})")


def _read_androsensor(header, rows, delim, filename, tz):
    nh = [_norm(h) for h in header]
    if "time since start in ms" not in nh:
        raise SensorFileError("AndroSensor file without its 'Time since start in ms' column.")
    ms_col = nh.index("time since start in ms")
    date_col = nh.index("yyyy-mo-dd hh-mi-ss_sss") if "yyyy-mo-dd hh-mi-ss_sss" in nh else None
    cols = {}  # channel -> {axis: (column, factor)}
    for i, h in enumerate(nh):
        m = ANDRO_COL.match(h)
        if m:
            sensor, axis, unit = m.groups()
            cols.setdefault(ANDRO_SENSORS[sensor], {})[axis] = (i, _unit_factor(unit, header[i]))
    cols = {ch: ax for ch, ax in cols.items() if set(ax) == {"x", "y", "z"}}
    if not cols:
        raise SensorFileError("No accelerometer, gyroscope or similar columns found in this AndroSensor file.")
    decimal_comma = delim == ";" and any(re.fullmatch(r"-?\d+,\d+", c.strip()) for r in rows[:50] for c in r)
    ms = np.array([_number(r[ms_col], decimal_comma) if len(r) > ms_col else math.nan for r in rows])
    ok = ~np.isnan(ms)
    if not ok.any():
        raise SensorFileError("The 'Time since start in ms' column has no numbers.")
    t = (ms - ms[ok][0]) / 1000.0
    start = None
    if date_col is not None:
        first = next((r for r, good in zip(rows, ok) if good and len(r) > date_col and ANDRO_DATE.search(r[date_col])), None)
        if first is not None:
            y, mo, d, hh, mi, ss, frac = ANDRO_DATE.search(first[date_col]).groups()
            local = datetime(int(y), int(mo), int(d), int(hh), int(mi), int(ss), int(frac.ljust(3, "0")) * 1000, tzinfo=tz)
            row_ms = _number(first[ms_col], decimal_comma)
            start = (local - timedelta(milliseconds=row_ms - ms[ok][0])).astimezone(timezone.utc)
    data = {}
    for ch, ax in cols.items():
        xyz = np.array([[(_number(r[ax[a][0]], decimal_comma) * ax[a][1]) if len(r) > ax[a][0] else math.nan
                         for a in "xyz"] for r in rows])
        data[ch] = (t, xyz)
    return "AndroSensor", [(filename, start, data, None)]


SL_FILES = {"totalacceleration": "acc", "accelerometer": "lin?", "gravity": "grav", "gyroscope": "gyro",
            "magnetometer": "mag"}


def _read_sensor_logger_csv(header, rows, filename):
    stem = re.sub(r"\.csv$", "", filename.split("/")[-1].split("\\")[-1], flags=re.I).casefold()
    ch = SL_FILES.get(stem)
    if ch is None:
        return None  # e.g. Metadata.csv, Orientation.csv: not a channel we use (checked by name first)
    nh = [_norm(h) for h in header]
    idx = {k: nh.index(k) for k in ("time", "x", "y", "z") if k in nh}
    if len(idx) < 4:
        raise SensorFileError(f"Sensor Logger file '{filename}' has no time/x/y/z columns.")
    ns = np.array([_number(r[idx["time"]], False) for r in rows])
    xyz = np.array([[_number(r[idx[a]], False) for a in "xyz"] for r in rows])  # columns read by NAME (file order is z,y,x)
    ok = ~np.isnan(ns)
    if not ok.any():
        return None
    return ch, ns, xyz


def _resolve_accelerometer(xyz, warnings, what):
    """Sensor Logger's Accelerometer.csv is gravity-free on Android but can be
    in g with gravity on iOS: decide from the data itself. Gravity shows up
    as a steady AVERAGE vector (~1 g or ~9.8 m/s² long); gravity-free motion
    averages to roughly zero. (The size of single readings is not enough:
    gentle gravity-free motion of ~0.8 m/s² was once mistaken for 1 g.)"""
    mean_len = float(np.linalg.norm(np.nanmean(xyz, axis=0)))
    if 0.7 <= mean_len <= 1.3:
        warnings.append(f"{what}: values look like g including gravity (average {mean_len:.2f}); converted to m/s².")
        return "acc", xyz * G
    if 7 <= mean_len <= 12:
        return "acc", xyz
    return "lin", xyz


def _read_sensor_logger(files, tz, warnings):
    """files: [(name, header, rows)] from one Sensor Logger export."""
    parsed, t0 = {}, None
    for name, header, rows in files:
        got = _read_sensor_logger_csv(header, rows, name)
        if got is None:
            continue
        ch, ns, xyz = got
        if ch == "lin?":
            ch, xyz = _resolve_accelerometer(xyz, warnings, name)
        if ch in parsed:  # e.g. Accelerometer.csv looked gravity-including AND TotalAcceleration.csv exists
            warnings.append(f"{name}: a second source for {CHANNELS[ch]}; kept the first one read.")
            continue
        first = np.nanmin(ns)
        t0 = first if t0 is None else min(t0, first)
        parsed[ch] = (ns, xyz)
    if not parsed:
        raise SensorFileError("No accelerometer/gyroscope/gravity/magnetometer CSV found in this Sensor Logger export.")
    start = datetime.fromtimestamp(t0 / 1e9, tz=timezone.utc)
    data = {ch: ((ns - t0) / 1e9, xyz) for ch, (ns, xyz) in parsed.items()}
    return "Sensor Logger", [("Sensor Logger recording", start, data, None)]


PT_COLS = {"gfx": ("acc", "x", G), "gfy": ("acc", "y", G), "gfz": ("acc", "z", G),
           "ax": ("lin", "x", 1.0), "ay": ("lin", "y", 1.0), "az": ("lin", "z", 1.0),
           "wx": ("gyro", "x", 1.0), "wy": ("gyro", "y", 1.0), "wz": ("gyro", "z", 1.0),
           "bx": ("mag", "x", 1.0), "by": ("mag", "y", 1.0), "bz": ("mag", "z", 1.0)}


def _clock_seconds(cell):
    m = re.match(r"^(\d{1,2}):(\d{2}):(\d{2})(?:[:.](\d{1,3}))?$", cell.strip())
    if not m:
        return math.nan
    h, mi, s, f = m.groups()
    return int(h) * 3600 + int(mi) * 60 + int(s) + (int(f.ljust(3, "0")) / 1000 if f else 0)


def _read_physics_toolbox(header, rows, delim, filename, warnings):
    nh = [re.sub(r"\s*\(.*\)$", "", _norm(h)) for h in header]
    tcol = nh.index("time")
    cols = {}
    for i, h in enumerate(nh):
        if h in PT_COLS:
            ch, axis, f = PT_COLS[h]
            cols.setdefault(ch, {})[axis] = (i, f)
    cols = {ch: ax for ch, ax in cols.items() if set(ax) == {"x", "y", "z"}}
    if not cols:
        raise SensorFileError("Physics Toolbox file without gFx/ax/wx/Bx-style columns.")
    decimal_comma = delim == ";" and any(re.fullmatch(r"-?\d+,\d+", c.strip()) for r in rows[:50] for c in r)
    raw_t = [r[tcol] if len(r) > tcol else "" for r in rows]
    t = np.array([_number(c, decimal_comma) for c in raw_t])
    if np.isnan(t).all():  # "Clock Time" setting: HH:MM:SS:fff, no date
        t = np.array([_clock_seconds(c) for c in raw_t])
        warnings.append("Physics Toolbox clock times have no date, so this recording isn't placed on the calendar.")
    t = t - np.nanmin(t)
    data = {ch: (t, np.array([[_number(r[ax[a][0]], decimal_comma) * ax[a][1] if len(r) > ax[a][0] else math.nan
                               for a in "xyz"] for r in rows])) for ch, ax in cols.items()}
    return "Physics Toolbox", [(filename, None, data, None)]


def _read_wisdm(text, warnings):
    users, skipped = {}, {"short": 0, "zero_time": 0, "bad_number": 0}
    for record in text.replace("\r", "").replace("\n", ";").split(";"):
        parts = [p.strip() for p in record.split(",")]
        if len(parts) < 6 or not parts[0]:
            skipped["short"] += 1 if record.strip() else 0
            continue
        user, activity, ts, x, y, z = parts[:6]
        try:
            ts, vals = int(ts), (float(x), float(y), float(z))
        except ValueError:
            skipped["bad_number"] += 1
            continue
        if ts == 0:
            skipped["zero_time"] += 1
            continue
        users.setdefault(user, []).append((ts, activity, vals))
    if not users:
        raise SensorFileError("No WISDM records could be read.")
    for k, n in skipped.items():
        if n:
            warnings.append(f"WISDM: skipped {n} record(s) ({k.replace('_', ' ')}).")
    out = []
    for user in sorted(users, key=lambda u: int(u) if u.isdigit() else u):
        recs = sorted(users[user])
        ts = np.array([r[0] for r in recs], dtype=np.float64)
        t = (ts - ts[0]) / 1e9  # phone uptime, nanoseconds: only meaningful within one user
        xyz = np.array([r[2] for r in recs])
        out.append((f"user {user}", None, {"acc": (t, xyz)}, [r[1] for r in recs]))
    warnings.append("WISDM timestamps are phone uptime, not clock time, so these recordings aren't placed on the calendar.")
    return "WISDM", out


def _read_simple(header, rows, delim, filename):
    nh = [_norm(h) for h in header]
    tname = next((h for h in ("time", "timestamp", "t", "seconds") if h in nh), None)
    if tname is None or not {"x", "y", "z"} <= set(nh):
        raise SensorFileError("Unrecognised CSV. Supported: AndroSensor, Sensor Logger, Physics Toolbox, WISDM, "
                              "or a simple file with a time column and x, y, z columns.")
    decimal_comma = delim == ";" and any(re.fullmatch(r"-?\d+,\d+", c.strip()) for r in rows[:50] for c in r)
    t = np.array([_number(r[nh.index(tname)], decimal_comma) for r in rows])
    step = np.nanmedian(np.diff(t)) if len(t) > 1 else 1
    if step > 5:  # milliseconds
        t = t / 1000.0
    t = t - np.nanmin(t)
    xyz = np.array([[_number(r[nh.index(a)], decimal_comma) for a in "xyz"] for r in rows])
    return "simple CSV", [(filename, None, {"acc": (t, xyz)}, None)]


# --- standard form ----------------------------------------------------------
def _clean(t, xyz):
    ok = ~np.isnan(t) & ~np.isnan(xyz).all(axis=1)
    t, xyz = t[ok], xyz[ok]
    order = np.argsort(t, kind="stable")
    t, xyz = t[order], xyz[order]
    keep = np.concatenate([[True], np.diff(t) > 0])  # duplicate timestamps: keep the first
    return t[keep], xyz[keep]


def _segments(t, max_gap=MAX_GAP_S):
    if not len(t):
        return []
    cuts = np.where(np.diff(t) > max_gap)[0]
    starts = np.concatenate([[0], cuts + 1])
    ends = np.concatenate([cuts, [len(t) - 1]])
    return [(t[a], t[b]) for a, b in zip(starts, ends) if b > a]


def _standardise(fmt, name, start, data, labels, rate_hz, warnings):
    cleaned, facts = {}, {}
    for ch, (t, xyz) in data.items():
        raw_t = t
        t, xyz = _clean(np.asarray(t, float), np.asarray(xyz, float))
        if len(t) < 2:
            warnings.append(f"{CHANNELS[ch]}: fewer than 2 readings, ignored.")
            continue
        cleaned[ch] = (t, xyz)
        facts[ch] = {"meaning": CHANNELS[ch], "raw_samples": int(len(t)),
                     "raw_rate_hz": round(1.0 / float(np.median(np.diff(t))), 2),
                     "duplicates_or_empty_dropped": int(len(raw_t) - len(t))}
    if not cleaned:
        raise SensorFileError("No usable sensor readings in this file.")
    # one shared grid: every 1/rate_hz s inside stretches where some channel has data
    segs = sorted(s for ch in cleaned for s in _segments(cleaned[ch][0]))
    merged = []
    for a, b in segs:
        if merged and a <= merged[-1][1] + MAX_GAP_S:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    grid = np.concatenate([np.arange(a, b + 1e-9, 1.0 / rate_hz) for a, b in merged])
    out = {}
    for ch, (t, xyz) in cleaned.items():
        res = np.full((len(grid), 3), np.nan)
        for a, b in _segments(t):  # never interpolate across a gap in THIS channel
            m = (grid >= a) & (grid <= b)
            sel = (t >= a) & (t <= b)
            for k in range(3):
                res[m, k] = np.interp(grid[m], t[sel], xyz[sel, k])
        out[ch] = res
        facts[ch]["coverage"] = round(float(np.mean(~np.isnan(res[:, 0]))), 3)
    lab = None
    if labels is not None:
        t_raw = np.asarray(data["acc"][0], float)
        order = np.argsort(t_raw, kind="stable")
        idx = np.clip(np.searchsorted(t_raw[order], grid), 0, len(order) - 1)
        lab = [labels[order[i]] for i in idx]
    if "acc" in out:  # sanity check: acceleration including gravity is ~9.8 m/s² on average
        mag = float(np.nanmedian(np.linalg.norm(out["acc"], axis=1)))
        facts["acc"]["median_magnitude"] = round(mag, 2)
        if not 6 <= mag <= 14:
            warnings.append(f"Acceleration incl. gravity has median size {mag:.2f} m/s², not ~9.8: "
                            "check the units (g vs m/s²) and that this is the gravity-including sensor.")
    if len(merged) > 1:
        warnings.append(f"{len(merged) - 1} gap(s) longer than {MAX_GAP_S:g} s; values are not invented across gaps.")
    return Recording(fmt, name, start, rate_hz, grid, out, lab, facts, merged, warnings)


def parse_sensor_file(raw, filename, tz=timezone.utc, rate_hz=20.0):
    """Read one uploaded sensor file (bytes). Returns a list of Recordings
    (WISDM gives one per user; every other format one)."""
    if not raw:
        raise SensorFileError("The file is empty.")
    if not 1 <= rate_hz <= 500:
        raise SensorFileError("The sampling rate must be between 1 and 500 per second.")
    warnings = []
    if raw[:4] == b"PK\x03\x04":  # a .zip: Sensor Logger's export
        try:
            z = zipfile.ZipFile(io.BytesIO(raw))
        except zipfile.BadZipFile:
            raise SensorFileError("The .zip file is damaged.")
        files = []
        for info in z.infolist():
            if info.filename.lower().endswith(".csv") and info.file_size < 200 * 1024 * 1024:
                lines = _split_preamble(_decode(z.read(info)))[1]
                if lines:
                    reader = list(csv.reader(lines, delimiter=_guess_delimiter(lines[0])))
                    files.append((info.filename, reader[0], reader[1:]))
        fmt, recs = _read_sensor_logger(files, tz, warnings)
    else:
        text = _decode(raw)
        delim, lines = _split_preamble(text)
        if not lines:
            raise SensorFileError("The file has no rows.")
        first = lines[0]
        if re.match(r"^\s*\d+\s*,\s*(" + "|".join(WISDM_ACTIVITIES) + r")\s*,\s*\d+\s*,", first):
            fmt, recs = _read_wisdm(text, warnings)
        else:
            delim = delim or _guess_delimiter(first)
            rows = list(csv.reader(lines, delimiter=delim))
            header, body = rows[0], [r for r in rows[1:] if any(c.strip() for c in r)]
            if not body:
                raise SensorFileError("The file has a header but no data rows.")
            nh = [_norm(h) for h in header]
            if "time since start in ms" in nh or any(ANDRO_COL.match(h) for h in nh):
                fmt, recs = _read_androsensor(header, body, delim, filename, tz)
            elif {"time", "seconds_elapsed", "x", "y", "z"} <= set(nh):
                fmt, recs = _read_sensor_logger([(filename, header, body)], tz, warnings)
            elif "time" in [re.sub(r"\s*\(.*\)$", "", h) for h in nh] and \
                    any(re.sub(r"\s*\(.*\)$", "", h) in PT_COLS for h in nh):
                fmt, recs = _read_physics_toolbox(header, body, delim, filename, warnings)
            else:
                fmt, recs = _read_simple(header, body, delim, filename)
    out, skipped = [], []
    for name, start, data, labels in recs:
        try:
            out.append(_standardise(fmt, name, start, data, labels, rate_hz, list(warnings)))
        except SensorFileError as e:
            if len(recs) == 1:
                raise
            skipped.append(f"{name}: {e}")  # e.g. a WISDM user with a single stray line
    if not out:
        raise SensorFileError("No usable sensor readings in this file.")
    for r in out:
        r.warnings.extend(f"Skipped {s}" for s in skipped)
    return out
