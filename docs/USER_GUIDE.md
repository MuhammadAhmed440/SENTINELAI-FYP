# User guide and API

Start the app as described in the main [README](../README.md). It runs on <http://127.0.0.1:8000> and answers only
requests from the same computer. Commands below are run from the `3_App` folder.

## 1. The video and live camera pages

**Live Camera page** (<http://127.0.0.1:8000/camera>, also in the menu bar):
press *Find cameras*, pick one, press *Start live camera*. You see the live
picture with every person's box, ID, skeleton and a fading **movement trail**
behind their feet, and next to it a table with each person's speed (m/s),
direction, distance walked and time in view, plus a **movement map** of
everyone's paths. *Stop and save* stores the session; the link it shows opens
the saved result. Under *Other sources*: a phone camera (IP Webcam app →
`http://<phone address>:8080/video`), an IP camera address, or one of the demo
videos played as if it were a camera (for practising without a camera).

On the video page:

1. **Analyse a video.** Choose a video (.mp4, .avi, .mov, .mkv, .m4v, up to
   2 GB) and press *Analyse*. Options: tracking on/off, body points on/off,
   motion pre-filter, only the first N seconds, and *Recorded at* (the clock
   time the video was filmed, so the time search works; if empty, the upload
   time is used). You see progress, then your video plays with boxes, IDs and
   skeletons drawn on it, a "People seen" table and a "people per frame" chart.
   If your browser can't play the video's format, the backend draws the
   frames itself instead.
2. **Watch a live camera.** Type `0` (this laptop's camera), an `rtsp://` or
   `http://` camera address, or the full path of a video file, then *Start*.
   The backend reads it, finds and tracks people, and sends back the
   annotated picture. *Stop and save* turns it into a saved result. Up to 4
   sources at once, up to 3 viewers each. The picture itself is not recorded,
   only what was found in it. Camera passwords in addresses are hidden before
   anything is saved or shown.
3. **Open a skeleton file** (`sentinel-skeleton-v1` JSON, see section 4): the
   skeletons are shown and saved like a video's results, with no model run.
4. **Upload phone sensor data** (AndroSensor, Sensor Logger, Physics Toolbox,
   WISDM, or a simple time,x,y,z CSV): it is read, converted to standard units,
   resampled to 20 samples a second and saved, with a chart.
5. **Saved results**: every finished video / live session / skeleton file.
   Click one to open it again; *Delete* removes it and its video file.
6. **Who was seen, and when?**: pick a time window; every person seen in any
   saved session in that window is listed. Click a row to open that session at
   that moment with the person highlighted.
7. **Back up the database**: makes a safe copy while the app runs.

## 2. Settings (environment variables, all optional)

| Variable | Default | Meaning |
|---|---|---|
| `DATABASE_URL` | SQLite file `sentinel_runtime/data/sentinel.db` | Use PostgreSQL instead (see below) |
| `SENTINEL_RETENTION_DAYS` | `30` | Finished sessions older than this are deleted (with their video files) at start-up and once a day |
| `SENTINEL_UPLOAD_DIR` | `sentinel_runtime/uploads` | Where uploaded files are kept (the tests use a temporary folder) |

### Using PostgreSQL

SQLite is the default because it needs no setup and no password. The same
code runs on PostgreSQL, and it has been **tested on a real PostgreSQL 18
server**. The storage and API tests all pass on it
(`run_all_tests.py --postgres postgresql://<user>@localhost:<port>/postgres`
repeats that on any PostgreSQL server; each test gets its own new database,
dropped afterwards).

1. In pgAdmin or `psql`, create an empty database, e.g. `sentinelai`.
2. Before starting, set the address (in the same terminal):

   ```bash
   set DATABASE_URL=postgresql://postgres:YOUR_PASSWORD@localhost:5432/sentinelai
   ```

   then start with `.venv\Scripts\python.exe -m sentinel_runtime.launch`.
3. The tables are created automatically on the first start. The page's
   storage line then says "PostgreSQL database".
4. Backups: the page's *Back up the database* button works on both: a
   time-stamped copy of the SQLite file, or a `pg_dump` file (custom format,
   restore with `pg_restore`) in `sentinel_runtime/data/backups`.

`postgresql://` addresses are automatically switched to the `psycopg2`
driver, which is installed (SQLAlchemy 2.1 would otherwise look for
`psycopg` 3, which isn't).

## 3. Backend API

All answers are JSON unless noted. Times are ISO 8601; a time with no offset is
read as UTC. Interactive documentation: <http://127.0.0.1:8000/docs>.

| Method and path | What it does |
|---|---|
| `GET /api/health` | Model, device (GPU name), database type |
| `POST /api/videos?filename=…` | Upload a video (raw bytes as the body). Options: `track`, `pose`, `pose_every`, `use_predetector`, `max_frames`, `max_seconds`, `recorded_at`. Answers 202 with a `job_id` |
| `GET /api/jobs`, `GET /api/jobs/{id}` | List of sessions; one session's status and progress |
| `GET /api/jobs/{id}/results` | Per-frame results: boxes, IDs, 33 body points (+ smoothed), each person's `motion` (speed, direction, state), people log, `movement` (per person: distance, average / top speed, time moving, path), summary |
| `GET /api/jobs/{id}/detections?t0=&t1=&person=` | Detections inside a time range of one session, optionally one person |
| `GET /api/jobs/{id}/video` | The uploaded video file |
| `GET /api/jobs/{id}/frames/{i}.jpg` | Frame *i* drawn by the backend (boxes / skeletons on or off) |
| `DELETE /api/jobs/{id}` | Delete a session and its video |
| `GET /api/history?start=&end=` | Everyone seen between two clock times, across all sessions |
| `POST /api/live/start` | Start a live source: JSON `{"source": "0", "track": true, "pose": true, "pose_every": 2, "target_fps": null, "loop": true}` |
| `GET /api/live`, `GET /api/live/{id}/status` | Running live sources: health, speed, delay, people now, and `movement` (per person: speed, direction, state, distance, path) |
| `GET /api/live/{id}/stream` | The annotated live picture (MJPEG, use it as an `<img src>`) |
| `POST /api/live/{id}/stop` | Stop and save |
| `GET /api/alerts?job_id=` | Source health warnings (camera stopped sending, never connected, back again) |
| `POST /api/skeletons?filename=…` | Upload a skeleton JSON file |
| `POST /api/sensors?filename=…&utc_offset_minutes=&rate_hz=` | Upload a sensor file |
| `POST /api/ingest?filename=…` | One entry point for any file: recognised by type and handled as a video, skeleton file or sensor file (answer has `input_type`) |
| `GET /api/cameras` | Camera numbers that work on this computer (each is opened for a moment) and the names Windows lists |
| `GET /api/demo-videos` | Recorded videos that can be played as a live camera |
| `GET /api/sensors`, `GET /api/sensors/{id}`, `GET /api/sensors/{id}/samples?t0=&t1=&max_points=` | Sensor recordings and their samples |
| `DELETE /api/sensors/{id}` | Delete a sensor recording |
| `GET /api/storage`, `POST /api/admin/backup` | Database size and counts; time-stamped backup (SQLite copy or pg_dump) |

## 4. Skeleton file format (`sentinel-skeleton-v1`)

```json
{
  "format": "sentinel-skeleton-v1",
  "layout": "coco17",
  "fps": 30,
  "width": 1280, "height": 720,
  "frames": [
    {"i": 0, "people": [{"id": "1", "keypoints": [[x, y, confidence], ...]}]}
  ]
}
```

Coordinates are pixels; confidence is 0–1 (0 = missing point). `layout` is
`coco17` (17 points, placed into MediaPipe's 33-point layout) or
`mediapipe33`; if it is left out it is guessed from the number of points.
Frames that are not listed have nobody in them. `width` and `height` are
optional. Python pickle files are refused because opening one can run
code. CHAD's own `.pkl` annotations can be converted (put `CHAD_Meta` and `CHAD_Videos` in `3_App` first):

```bash
.venv\Scripts\python.exe -m sentinel_runtime.tools.chad_to_skeleton --clip 2_002_0 --start 0 --frames 300 --out skel.json
```

## 5. Sensor activity recognition

Pages (start with **START SENTINELAI.bat**, then use the menu at the top):

| Page | What it does |
|---|---|
| `/` Home | Overview and links |
| `/har` Sensor Pipeline | Upload a raw accelerometer `.txt`; the 9 paper steps run one at a time, each asks for its settings and shows charts |
| `/live-sensor` Live Sensor | Plays the `.txt` back as a live phone stream; a new activity decision every second |
| `/model` Model Performance | Confusion matrix, ROC, per-class scores, comparison with the paper |
| `/report` Report | Visual report of the last analysis; "Save as PDF / Print" |
| `/video` Video Analysis | The earlier video page (YOLOv8 + DeepSORT + pose) |

Accepted `.txt` lines: `user,activity,timestamp,x,y,z;` (WISDM raw), `timestamp,x,y,z` or `x,y,z` (no labels needed).
Demo files from users the model never trained on: `har/samples/`.

The maths is the research code behind M Sudais ur Rehman's ICET'26 paper, ported into `har/pipeline.py`
(same functions, same settings). The original scripts and the raw WISDM file are not in this repository.
With them in `3_App/Updated_HARS`, `har/build_model.py` rebuilds `har/model/har_model.pkl` from their saved
step outputs (attention scores, the 62 HFIA features, Soft-DTW barycenters) and retrains XGBoost exactly like
`Activity_Classification.py`. It also re-runs steps 1-4 on the raw WISDM file: all 10,591 windows match the
paper's `extracted_features.csv` (99.999 % of values identical).

Rebuild the model: `.venv\Scripts\python.exe -m sentinel_runtime.har.build_model` (about 7 minutes).
Extra packages used: scikit-learn, xgboost, pandas, scikit-image, tslearn.

## 6. Known limits

- Body points need people roughly 100 px tall or more; under about 60 px
  MediaPipe finds none, so distant CCTV views get few skeletons.
- Two people with similar clothes who fully hide each other can swap IDs.
- MediaPipe runs on the CPU on Windows (its GPU mode is not available there),
  which makes body points the slowest part.
- Live mode keeps up by skipping camera frames it has no time for (it always
  works on the newest frame). The number skipped is shown and saved.
- A live session is saved properly when it is stopped (with *Stop and save*
  or by closing the app normally). If the app ends abnormally while a camera
  is running (a crash or power loss), that session is marked as failed at
  the next start: what was already written (every 5 seconds) stays
  searchable by time, but it can't be opened as a result and the last few
  seconds are lost.
- Skeletons are 2D (ordinary cameras give no depth).
- Movement in metres is an estimate without camera calibration: a standing
  adult's box is taken as 1.70 m tall. It is least accurate for people walking
  straight towards or away from the camera, sitting, or bending, and for
  children.
- Re-entry: a person who leaves and comes back within about 30 s gets their old
  ID back only when their appearance clearly matches one person who left;
  people dressed alike are deliberately not guessed between (they get a new ID).
