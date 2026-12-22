# Research notes and measurements

These notes explain where design choices in the code came from. Each item is
marked:

- **[source]**: confirmed in documentation or source code (links at the end
  of each section)
- **[measured]**: measured on this laptop (RTX 3060 Laptop GPU, 6 GB; Python
  3.11 venv)
- **[inferred]**: my own conclusion, not directly confirmed

---

## 1. Live camera view (Module 1 live mode) — `live.py`, `server.py`

**Picture to the browser: MJPEG.** The annotated picture is sent as
`multipart/x-mixed-replace` (a stream of JPEG images that a plain `<img>` tag
shows). It needs no player library and works in every browser. [source]

- The stream is an **async** generator. With a normal (sync) generator, each
  viewer takes one of Starlette's 40 shared worker threads, and its clean-up
  only runs when Python's garbage collector gets to it. [source + measured]
- Starlette's own `StreamingResponse` notices when a viewer closes the page.
  `BaseHTTPMiddleware` breaks that notice, so the "local only" check is
  written as a plain ASGI middleware instead. [source: Starlette discussion
  #2094]
- Every processed frame is JPEG-encoded **once**, and all viewers share the
  bytes. [inferred; standard practice]
- An endless stream stops uvicorn from shutting down, because uvicorn waits
  for open connections before it runs the app's shutdown. With
  `timeout_graceful_shutdown` the server exited in about 2 s. With a stop flag
  set from a `uvicorn.Server` subclass (`launch.py`) it exited in 0.19 s.
  [measured]
- Viewers used to check for a new picture every 5 ms. With 2 or more viewers
  this starved the detection thread through Python's GIL, and processing
  dropped sharply. Viewers now sleep until a new picture is published
  (`loop.call_soon_threadsafe`). [measured; regression test in
  `tests/test_step6_api.py`]

**Reading cameras with OpenCV on Windows.**

- `CAP_PROP_BUFFERSIZE` does nothing on Windows. Only the Linux V4L backend
  uses it. So a thread that keeps **only the newest frame** is what stops the
  picture from lagging behind reality. [source: OpenCV videoio source]
- FFmpeg's open/read timeouts (`CAP_PROP_OPEN_TIMEOUT_MSEC`,
  `CAP_PROP_READ_TIMEOUT_MSEC`) only work when passed while opening. Both
  default to 30 s. A stalled stream blocked `read()` for 30.0 s by default
  and 2.05 s with a 2000 ms timeout. After a timeout every read fails, so the
  capture must be closed and reopened. [source + measured]
- `OPENCV_FFMPEG_CAPTURE_OPTIONS` set with `os.environ` did not reach the
  FFmpeg plugin. [measured]
- H.264 test clips were written with Windows Media Foundation
  (`cv2.CAP_MSMF`), because this OpenCV build's FFmpeg plugin has no H.264
  encoder. [measured]

Sources: starlette `responses.py` and `concurrency.py`, uvicorn `h11_impl.py`
and `httptools_impl.py`, OpenCV `cap.cpp`, `cap_ffmpeg_impl.hpp`,
`cap_msmf.cpp`, `cap_dshow.cpp` and `videoio.hpp`.

## 2. Storage (Module 12) — `db.py`

- **SQLAlchemy 2.1 changed the default PostgreSQL driver** to psycopg 3, which
  is not installed. `postgresql://…` then fails with `ModuleNotFoundError`
  (reproduced), and `postgres://…` fails with `NoSuchModuleError`. The code
  rewrites both to `postgresql+psycopg2://` (psycopg2 2.9.13 is installed).
  [source: SQLAlchemy 2.1 migration notes + measured]
- **Body points stored as packed float32** (33 × 3 × 4 = 396 bytes per
  person) instead of JSON text. On 54,000 rows (5,400 frames × 10 people):

  | Format | Insert | File size | 10-second query |
  |---|---|---|---|
  | float32 BLOB | 1.44 s | 27.1 MB | about 40 ms |
  | JSON text | 3.64 s | 46.8 MB | 418 ms |

  [measured]
- **Bulk insert needs `render_nulls=True`.** Real rows have many empty values,
  such as people without an ID yet or frames without body points. Without the
  option, SQLAlchemy split one insert into 29,165 statements (2.81 s); with it,
  it used 1 statement (0.81 s). [measured]
- **SQLite settings:** WAL mode, so readers don't block the writer (1 writer +
  4 readers gave zero lock errors), and a 30 s busy timeout. On Python 3.11
  the SQLAlchemy docs' PRAGMA example fails, because it reads
  `connection.autocommit`, which only exists from Python 3.12. [source +
  measured]
- **Times:** every detection has an absolute UTC time `ts` with an index, so
  "everyone between 14:00 and 15:00" is one index range scan. SQLite drops
  time-zone offsets when saving, so every time is converted to UTC first.
  [source + measured]
- Person IDs restart at P001 in every session. That is why the indexes are
  (session, t) and (session, person, t), not (person, t). [inferred]
- Deleting 54,000 rows took 0.46 s. The SQLite file reuses the freed space
  but doesn't shrink without VACUUM. [measured]

Sources: SQLAlchemy 2.1 docs (SQLite dialect, migration_21, ORM DML,
connections), the SQLAlchemy psycopg2 dialect source, Python 3.11/3.12
sqlite3 docs.

## 3. Smoothing body points (Module 4) — `pose.py`

- The One Euro filter (Casiez, Roussel and Vogel, CHI 2012) is a low-pass
  filter. Its cutoff rises with speed: `cutoff = min_cutoff + beta × |speed|`.
  The derivative cutoff is fixed at 1 Hz. [source]
- MediaPipe's own values (min_cutoff 0.05, beta 80) are in MediaPipe's units
  (speed in "object scales per second") and were tuned for its own stable
  tracking crops. They don't carry over to per-person crops. [source]
- **Mistake found and fixed:** an earlier version divided absolute pixel
  coordinates by the (jittery) box height, which turned box jitter into fake
  movement. MediaPipe documents the same flaw in its legacy filter ("not
  translation invariant"). Now the points stay in pixels, and only the speed
  term is divided by the person's height. [source + measured in a 20-seed
  simulation]
- Chosen setting: min_cutoff 5 Hz, beta 0 (a plain 5 Hz low-pass). Walking limb
  motion is slower than about 3 Hz [inferred], so this removes jitter and keeps
  real movement. On test clips A and B, frame-to-frame shakiness dropped by
  about half. Strict accuracy against CHAD's labels fell slightly (PCK@0.1 on
  clip B: 0.818 to 0.778; PCK@0.2 unchanged). So the **raw** points stay the
  main output, and the smoothed copy is extra. [measured]
- MediaPipe's minimum detection confidence was lowered from 0.5 to 0.3. At
  0.5, 23% of people 100 px or taller in clip B got no pose (159 people). At
  0.3, 109 of those 159 got one. [measured]
- MediaPipe's GPU mode is not available in its Windows build, so body points
  run on the CPU, with one MediaPipe instance per thread (4 threads).
  [source + measured]

Sources: gery.casiez.net/1euro, the CHI 2012 paper, Casiez's Python
OneEuroFilter, MediaPipe `one_euro_filter.cc/.h`,
`relative_velocity_filter.h` and the pose landmarker task graph.

## 4. Phone sensor files (Module 1) — `sensors.py`

**AndroSensor** (the app named in the proposal):

- One wide CSV per recording. The separator is `;` by default, with a
  `sep=;` first line, or `,`. The units are in the headers, e.g.
  `ACCELEROMETER X (m/s²)`. [source]
- The time columns are "Time since start in ms" (with a trailing space) and a
  local clock column. Its header says `YYYY-MO-DD HH-MI-SS_SSS`, but the
  values look like `2015-08-25 14:32:43:035`, with a colon before the
  milliseconds. [source: two independent real files]
- Clock times are the phone's local time with no time zone. The page sends
  the computer's offset from UTC. [inferred]
- The recording interval isn't exact: a "100 ms" recording had 103–110 ms
  steps. Each row repeats each sensor's latest value. [measured on a real
  file]
- **Risk:** AndroSensor is abandoned. The last version is 1.9.6.3 (January
  2015), and Google Play removed it (AppBrain: unpublished on 16 Dec 2023). An
  app that old targets Android API 21 or lower. Android 14 refuses to install
  apps targeting below 23 without an `adb` override. **This is a question for
  the group or supervisor** (see the report). [source]

**Sensor Logger:** one CSV per sensor (or a .zip). `time` is in nanoseconds
since 1970 (UTC), plus `seconds_elapsed`, and the columns come in the order
`z, y, x`. On Android, `Accelerometer.csv` is acceleration *without* gravity
and `TotalAcceleration.csv` includes gravity. On iOS only `Accelerometer.csv`
exists. [source: Sensor Logger docs, units and cross-platform pages]

**Physics Toolbox:** gFx/gFy/gFz are in g (multiplied by 9.80665), ax/ay/az
are in m/s² without gravity, wx/wy/wz are in rad/s, and Bx/By/Bz are in µT.
[source]

**WISDM v1.1 raw:** `user,activity,timestamp,x,y,z;`. The timestamp is the
phone's uptime in nanoseconds, not clock time, so no start time is known. The
dataset says 20 Hz, but **some users' real rate is about 9 Hz** (measured from
the timestamps). One recording is made per user, and the activity labels are
kept. [source + measured]

**Common steps:** convert to standard units (acceleration in m/s² with and
without gravity, gyroscope in rad/s, magnetometer in µT), then resample to
20 Hz by default. Gaps longer than 1 s split the recording instead of being
filled in. Joining several sensors and devices into one timeline is Module 5
(a teammate's), so it is not done here. [inferred from the proposal's module
split]

Sources: fivasim.com (AndroSensor page and changelog), fredrikolofsson.com,
sbussmann/sensor-fusion (a real AndroSensor file and parser), the
rutujar/androsensor sample, AndroSensorGTK, the AppBrain listing, the Sensor
Logger README and units page, Physics Toolbox Sensor Suite docs, the WISDM
v1.1 readme.

## 5. Speed (proposal: 15 fps) — measured with 2 people in view

Clip J (1920 × 1080, 29.97 fps) played as a live camera, laptop **plugged
in**, 15 s per setting (`tests/test_step6_live.py`):

| Setting | Frames/s |
|---|---|
| Detection only | about 30 |
| + tracking | about 24 |
| + body points on every frame | about 15 |
| + body points on every 2nd frame (live default) | about 20 |
| + body points on every 3rd frame | about 20 |

The same test on **battery** was slower, and slower again as the charge dropped
(2 Oct 2026): at about 83% charge 29.1 / 17.8 / 10.9 / 14.0 / 14.6 frames/s; at
about 55% 25.2 / 12.9 / 8.1 / 9.7 / 9.3. Windows lowers GPU and CPU speed on
battery. The new "slowest single second" check gave 7 frames at the live default
on battery; it has not yet been run plugged in. [measured]

Uploaded videos with body points on every frame run at about 5–9 frames/s.
That is fine there, because every frame is analysed and nothing is skipped; it
just takes longer than the video's own length. [measured]

## 6. CHAD data notes

- CHAD's skeleton files store points as **(y, x, confidence)**. Read as
  (y, x), 100% of points fall inside their person's box; read as (x, y), only
  4.9% do. [measured]
- 5.73% of CHAD's confidence values are NaN (missing); they are treated as 0.
  [measured]
- Clip 4_008_0 has a coordinate-scale quirk. [measured]
