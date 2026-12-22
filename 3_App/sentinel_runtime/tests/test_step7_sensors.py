"""
Step 7 test: sensor file input on its own (no server), on a throw-away database.
Run from the FYP folder:
    .venv\\Scripts\\python.exe sentinel_runtime\\tests\\test_step7_sensors.py

Test files: there is no real AndroSensor / Sensor Logger / Physics Toolbox
export on this laptop (downloading one needs permission), so those are BUILT
here exactly to their documented layout (docs/RESEARCH_NOTES.md), each with
a KNOWN signal: gravity on z plus a 2 Hz wave on x, and the real-world
quirks (sep=; line, ':' before milliseconds, decimal commas, jittery
timing, duplicate time, empty cell, z,y,x column order, a 3 s gap).
WISDM is the REAL file in Updated_HARS.

Expectations, fixed before the first run:
  detection   : every file is recognised as its own format
  signal      : resampled acc x equals a correct linear resampling of the
                values written in the file (within 0.001 m/s²);
                acc magnitude ~9.8 m/s² (units converted correctly)
                (run 1 compared with the pure 2 Hz wave at 0.05: but straight
                lines between ~19 Hz samples of a 2 Hz wave are off by up to
                (2*pi*2)^2 * 0.052^2 / 8 = 0.053 by geometry alone, so that bar
                tested interpolation, not the reader; the wave error is still shown)
  clock       : AndroSensor local time 14:00:00.017 (UTC+5) -> 09:00:00.017 UTC;
                Sensor Logger epoch ns -> the right UTC time
  axes        : Sensor Logger's z,y,x column order does not swap axes
  gaps        : no resampled point inside a 3 s gap
  WISDM       : one recording per user, labels kept, magnitude ~9.8, and the
                reported raw rate equals what the timestamps show
                (run 1 expected 18-22 Hz from WISDM's documentation; the real
                timestamps of user 33 are mostly 110 / 100 ms apart, ~9 Hz, so
                the reader's 9.09 Hz was right and the expectation was wrong)
  bad files   : empty / random text / unknown unit -> SensorFileError with a reason
  storage     : saved samples read back within half a unit of the 5th decimal
                of the original values (run 1 compared with numpy-rounded values
                and failed by exactly 1e-5: Python's round() and numpy's round
                a few ties differently; the stored values were correct)
"""
import io
import math
import os
import sys
import tempfile
import zipfile
from datetime import datetime, timedelta, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = tempfile.mkdtemp(prefix="sentinel_sensor_test_")
os.environ["DATABASE_URL"] = os.environ.get("SENTINEL_TEST_DATABASE_URL") or "sqlite:///" + os.path.join(TMP, "sensor_test.db").replace("\\", "/")
os.environ["SENTINEL_UPLOAD_DIR"] = os.path.join(TMP, "uploads")  # never write into the real uploads folder
FYP = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, FYP)

import numpy as np  # noqa: E402

from sentinel_runtime import db  # noqa: E402
from sentinel_runtime.sensors import G, SensorFileError, parse_sensor_file  # noqa: E402

KHI = timezone(timedelta(hours=5))  # Pakistan, UTC+5 (no daylight saving); Windows has no tz database for zoneinfo
results = []


def record(name, passed, **details):
    results.append(passed)
    print(f"[{'PASS' if passed else 'FAIL'}] {name}: {details}")


def wave(t):
    return np.sin(2 * math.pi * 2.0 * t)  # the known signal on acc x


def input_error(rec, written):
    """Largest difference between the reader's resampled acc x and a correct
    linear resampling of exactly the values written in the file."""
    t_w, x_w = written
    order = np.argsort(t_w, kind="stable")
    t_w, x_w = t_w[order], x_w[order]
    keep = np.concatenate([[True], np.diff(t_w) > 0])
    want = np.interp(rec.t, t_w[keep], x_w[keep])
    return float(np.nanmax(np.abs(rec.data["acc"][:, 0] - want)))


def jittered_times(n, step, seed):
    rng = np.random.default_rng(seed)
    t = np.cumsum(step * (1 + rng.uniform(-0.04, 0.12, n)))
    return t - t[0]


ANDRO_HEADER = ["ACCELEROMETER X (m/s²)", "ACCELEROMETER Y (m/s²)", "ACCELEROMETER Z (m/s²)",
                "LINEAR ACCELERATION X (m/s²)", "LINEAR ACCELERATION Y (m/s²)", "LINEAR ACCELERATION Z (m/s²)",
                "GYROSCOPE X (rad/s)", "GYROSCOPE Y (rad/s)", "GYROSCOPE Z (rad/s)",
                "MAGNETIC FIELD X (μT)", "MAGNETIC FIELD Y (μT)", "MAGNETIC FIELD Z (μT)",
                "LOCATION Latitude : ", "Satellites in range", "Time since start in ms ", "YYYY-MO-DD HH-MI-SS_SSS"]


def androsensor(sep=";", preamble=True, decimal_comma=False, micro_sign=False, gap_at=None, n=400):
    t = jittered_times(n, 0.05, 1)
    if gap_at is not None:
        t[gap_at:] += 3.0
    ms0 = 17
    start_local = datetime(2026, 10, 1, 14, 0, 0, 17000, tzinfo=KHI)
    # micro_sign: write U+00B5 MICRO SIGN instead of U+03BC GREEK MU, as people often do
    header = [h.replace("μ", "µ") for h in ANDRO_HEADER] if micro_sign else ANDRO_HEADER
    lines = (["sep=;"] if preamble else []) + [sep.join(header)]
    for i, ti in enumerate(t):
        ms = int(round(ti * 1000)) + ms0
        clock = start_local.timestamp() + (ms - ms0) / 1000
        dt = datetime.fromtimestamp(clock, KHI)
        date = dt.strftime("%Y-%m-%d %H:%M:%S") + f":{dt.microsecond // 1000:03d}"
        vals = [wave(ti), 0.0, 9.81, wave(ti), 0.0, 0.0, 0.5 * math.cos(ti), 0.1, -0.1, 20.0, -5.0, 40.0]
        cells = [f"{v:.4f}" for v in vals]
        if i == 50:
            cells[7] = ""  # an empty field (enabled sensor without a value)
        if decimal_comma:
            cells = [c.replace(".", ",") for c in cells]
        lines.append(sep.join(cells + ["", "3 / 19", str(ms), date]))
        if i == 100:  # a near-duplicate row with the SAME time
            lines.append(sep.join(cells + ["", "3 / 19", str(ms), date]))
    written = (np.array([int(round(ti * 1000)) / 1000 for ti in t]),  # times as written (whole ms)
               np.array([round(wave(ti), 4) for ti in t]))            # acc x as written (4 decimals)
    return ("\r\n".join(lines) + "\r\n").encode("utf-8"), written


def sensor_logger_zip(n=300):
    t = jittered_times(n, 0.02, 2)
    t0_ns = int(datetime(2026, 10, 1, 9, 30, 0, tzinfo=timezone.utc).timestamp() * 1e9)
    def csv_of(xyz):
        rows = ["time,seconds_elapsed,z,y,x"]  # Sensor Logger writes z,y,x
        for ti, (x, y, z) in zip(t, xyz):
            rows.append(f"{t0_ns + int(ti * 1e9)},{ti:.6f},{z:.6f},{y:.6f},{x:.6f}")
        return "\n".join(rows) + "\n"
    total = [(wave(ti), 0.3, 9.81) for ti in t]
    lin = [(wave(ti), 0.3, 0.0) for ti in t]
    gyro = [(0.5 * math.cos(ti), 0.1, -0.2) for ti in t]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("TotalAcceleration.csv", csv_of(total))
        z.writestr("Accelerometer.csv", csv_of(lin))
        z.writestr("Gyroscope.csv", csv_of(gyro))
        z.writestr("Metadata.csv", "version,device name,platform\n1.0,Test,android\n")
    return buf.getvalue(), (np.array([int(ti * 1e9) / 1e9 for ti in t]), np.array([round(wave(ti), 6) for ti in t]))


def physics_toolbox(n=300):
    t = jittered_times(n, 0.01, 3)
    rows = ["time,gFx,gFy,gFz,ax (m/s^2),ay (m/s^2),az (m/s^2),wx,wy,wz"]
    for ti in t:
        rows.append(f"{ti:.4f},{wave(ti) / G:.6f},0,{9.81 / G:.6f},{wave(ti):.5f},0,0,0.1,0.2,0.3")
    t_w = np.array([round(ti, 4) for ti in t])
    return ("\n".join(rows) + "\n").encode(), (t_w - t_w[0], np.array([round(wave(ti) / G, 6) * G for ti in t]))


def main():
    db.init_db()

    raw, written = androsensor()
    rec = parse_sensor_file(raw, "Sensor_record_20261001_140000_AndroSensor.csv", KHI)[0]
    err = input_error(rec, written)
    werr = float(np.nanmax(np.abs(rec.data["acc"][:, 0] - wave(rec.t))))
    mag = rec.channels["acc"]["median_magnitude"]
    record("AndroSensor (sep=; line, ':' ms, jitter, duplicate, empty cell)",
           rec.format == "AndroSensor" and set(rec.data) == {"acc", "lin", "gyro", "mag"} and err < 0.001
           and 9.6 < mag < 10.0 and rec.start_utc == datetime(2026, 10, 1, 9, 0, 0, 17000, tzinfo=timezone.utc),
           format=rec.format, channels=sorted(rec.data), error_vs_input=round(err, 6),
           error_vs_pure_wave=round(werr, 4), acc_magnitude=mag,
           start_utc=rec.start_utc.isoformat() if rec.start_utc else None, rate=rec.rate_hz, samples=len(rec.t),
           raw_rate=rec.channels["acc"]["raw_rate_hz"], dropped=rec.channels["acc"]["duplicates_or_empty_dropped"])

    variants = {
        "comma separated, no sep= line, micro sign": androsensor(sep=",", preamble=False, micro_sign=True),
        "semicolons with decimal commas": androsensor(decimal_comma=True),
    }
    for label, (raw_v, written_v) in variants.items():
        r = parse_sensor_file(raw_v, "x.csv", KHI)[0]
        e = input_error(r, written_v)
        record(f"AndroSensor variant: {label}", r.format == "AndroSensor" and "mag" in r.data and e < 0.001,
               channels=sorted(r.data), error_vs_input=round(e, 6))

    raw, _ = androsensor(gap_at=200)
    r = parse_sensor_file(raw, "gap.csv", KHI)[0]
    gap_start, gap_end = r.segments[0][1], r.segments[1][0]
    inside = int(np.sum((r.t > gap_start + 1e-6) & (r.t < gap_end - 1e-6)))
    record("3 s gap is not filled in", len(r.segments) == 2 and inside == 0 and any("gap" in w for w in r.warnings),
           segments=[[round(a, 2), round(b, 2)] for a, b in r.segments], grid_points_inside_gap=inside)

    raw, written = sensor_logger_zip()
    r = parse_sensor_file(raw, "SensorLogger_export.zip", KHI)[0]
    ex = input_error(r, written)
    y_ok = abs(float(np.nanmedian(r.data["acc"][:, 1])) - 0.3) < 1e-3  # y must stay y although columns are z,y,x
    record("Sensor Logger zip (z,y,x order, epoch ns)", r.format == "Sensor Logger"
           and set(r.data) == {"acc", "lin", "gyro"} and ex < 0.001 and y_ok
           and r.start_utc == datetime(2026, 10, 1, 9, 30, 0, tzinfo=timezone.utc),
           channels=sorted(r.data), error_vs_input=round(ex, 6), y_axis_correct=y_ok,
           start_utc=r.start_utc.isoformat())

    ios = "time,seconds_elapsed,z,y,x\n" + "\n".join(
        f"{1790000000000000000 + i * 20000000},{i * 0.02:.2f},{1.0:.4f},0,{wave(i * 0.02) / G:.5f}" for i in range(200))
    r = parse_sensor_file(ios.encode(), "Accelerometer.csv", KHI)[0]
    record("Sensor Logger Accelerometer.csv in g (iOS) converted", "acc" in r.data
           and 9.6 < r.channels["acc"]["median_magnitude"] < 10.0 and any("look like g" in w for w in r.warnings),
           channels=sorted(r.data), magnitude=r.channels["acc"]["median_magnitude"], warnings=r.warnings)

    raw, written = physics_toolbox()
    r = parse_sensor_file(raw, "physics_toolbox.csv", KHI)[0]
    e = input_error(r, written)
    record("Physics Toolbox (g units)", r.format == "Physics Toolbox" and set(r.data) == {"acc", "lin", "gyro"}
           and e < 0.001 and 9.6 < r.channels["acc"]["median_magnitude"] < 10.0,
           channels=sorted(r.data), error_vs_input=round(e, 6), magnitude=r.channels["acc"]["median_magnitude"])

    simple = "time_ms,x,y,z\n".replace("time_ms", "time") + "\n".join(
        f"{i * 50},{wave(i * 0.05):.4f},0,9.81" for i in range(200))
    r = parse_sensor_file(simple.encode(), "simple.csv")[0]
    record("simple time,x,y,z CSV (milliseconds)", r.format == "simple CSV" and abs(r.channels["acc"]["raw_rate_hz"] - 20) < 0.5,
           raw_rate=r.channels["acc"]["raw_rate_hz"])

    wisdm_path = os.path.join(FYP, "Updated_HARS", "Updated_HARS", "WISDM_dataset_raw.txt")
    with open(wisdm_path, "rb") as f:
        head = b"".join(f.readline() for _ in range(30000))
    head += b"33,Jogging,49106062271000,5.012288,11.264028,0.95342433;33,Jogging,49106112167000,4.903325,10.882658,-0.08172209;\n"
    head += b"21,Walking,117003963904000,0.65,9.51,5.13,;\n11,Walking,1867172313000,4.4,4.4,\n"
    recs = parse_sensor_file(head, "WISDM_dataset_raw.txt")
    users = [r.name for r in recs]
    big = max(recs, key=lambda r: len(r.t))
    uid = big.name.split()[-1]  # rate the timestamps really show, computed independently here
    own = np.unique([int(l.split(b",")[2]) for l in head.replace(b";", b"\n").split(b"\n")
                     if l.startswith(uid.encode() + b",") and l.count(b",") >= 5 and l.split(b",")[2].isdigit()
                     and int(l.split(b",")[2]) > 0])
    true_rate = round(1e9 / float(np.median(np.diff(own))), 2)
    record("WISDM real data (+ irregular lines)", all(r.format == "WISDM" for r in recs) and len(recs) >= 1
           and abs(big.channels["acc"]["raw_rate_hz"] - true_rate) < 0.05 and big.labels
           and 8 < big.channels["acc"]["median_magnitude"] < 12,
           recordings=len(recs), users=users[:6], biggest=big.name, raw_rate=big.channels["acc"]["raw_rate_hz"],
           rate_from_timestamps=true_rate,
           magnitude=big.channels["acc"]["median_magnitude"], labels=sorted(set(big.labels)),
           warnings=recs[0].warnings)

    bad = {}
    for label, raw_b, name in [("empty", b"", "e.csv"), ("random text", b"hello\nworld\n", "r.csv"),
                               ("unknown unit", "ACCELEROMETER X (furlongs),ACCELEROMETER Y (furlongs),ACCELEROMETER Z (furlongs),Time since start in ms\n1,2,3,4\n".encode(), "u.csv")]:
        try:
            parse_sensor_file(raw_b, name)
            bad[label] = "ACCEPTED (wrong)"
        except SensorFileError as e:
            bad[label] = str(e)
    record("bad files refused with a reason", all("ACCEPTED" not in v for v in bad.values()), **bad)

    raw, _ = androsensor()
    rec = parse_sensor_file(raw, "a.csv", KHI)[0]
    db.save_sensor_recording("sens-test", "a.csv", rec)
    meta, rows = db.sensor_samples("sens-test")
    back = np.array([[r.acc_x, r.acc_y, r.acc_z] for r in rows], dtype=float)
    diff = np.abs(back - rec.data["acc"])
    same = len(rows) == len(rec.t) and np.array_equal(np.isnan(back), np.isnan(rec.data["acc"])) \
        and float(np.nanmax(diff)) <= 5e-6 + 1e-9 and abs(rows[0].t - rec.t[0]) < 1e-4 \
        and db.as_utc(rows[0].ts) == rec.start_utc
    record("storage round trip", same, samples=len(rows), max_difference=float(np.nanmax(diff)),
           started_at=db.as_utc(meta.started_at).isoformat())

    print(f"\n{sum(results)}/{len(results)} tests passed  (temp folder {TMP})")


if __name__ == "__main__":
    main()
