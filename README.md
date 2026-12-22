# SENTINELAI

SENTINELAI watches people through cameras and phone sensors. It finds everyone in a video or live camera picture, gives
each person an ID that stays with them, estimates their body pose and movement, and saves the results in a database that
can be searched by time. A second pipeline recognises six activities (walking, jogging, stairs up, stairs down, sitting,
standing) from a phone's accelerometer.

It is our final year project for the BS in Computer Science at Air University, Islamabad, supervised by Dr. Ahmad Jalal.
Everything runs on one laptop: videos, sensor files and results stay on it.

![A video analysed by the app: boxes, IDs and body points](docs/images/video_analysis.png)

## Modules

| Module | What it does | Code in `3_App/sentinel_runtime/` | Status |
|---|---|---|---|
| M1 Ingestion | Reads video files, webcams, IP and phone cameras, skeleton files and phone sensor files | `server.py`, `live.py`, `sensors.py`, `skeletons.py` | Working |
| M2 Person detection | YOLOv8-L on the GPU, with an optional motion pre-filter | `video_pipeline.py`, `../deliverables/` | Working |
| M3 Tracking and movement | DeepSORT IDs, recognition of people who come back, speed, direction and distance | `tracking.py`, `movement.py` | Working |
| M4 Pose | MediaPipe, 33 body points per person | `pose.py` | Working |
| M5 to M7 Sensor activity recognition | Filtering, features and an XGBoost classifier | `har/` | Working |
| M11 Web pages | Home, video, live camera, sensor pipeline, live sensor, model performance, report | `static/` | Working |
| M12 Storage | SQLite by default or PostgreSQL, search by time, backup, 30-day retention | `db.py` | Working |
| M14 Evaluation | Automated tests and measurements on the CHAD dataset | `tests/`, `tools/`, `../deliverables/` | Working |
| M8, M9, M10, M13 | Interaction analysis, threat rules, alert messages, orchestrator | | Planned |

![Architecture](docs/images/architecture.png)

## Run it

You need Windows 10 or 11, Python 3.11 and an NVIDIA GPU with CUDA. It was built and tested on an RTX 3060 Laptop GPU
with 6 GB of memory.

```powershell
git clone https://github.com/MuhammadAhmed440/SENTINELAI-FYP.git
cd SENTINELAI-FYP\3_App
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
.venv\Scripts\python -m pip install -r requirements.txt
```

Then double-click `START SENTINELAI.bat` in the main folder. The app opens at <http://127.0.0.1:8000>. The first start
downloads the YOLOv8-L weights (84 MB); after that no internet is needed.

Three things to try:

1. **Video Analysis:** choose an `.mp4` with people in it and press *Analyse video*.
2. **Live Camera:** press *Find cameras*, pick the webcam and walk in front of it.
3. **Sensor Pipeline:** pick one of the included phone recordings and run the nine steps.

The [user guide](docs/USER_GUIDE.md) covers every page, the settings, PostgreSQL and the REST API.

## Measured results

All values were measured on the laptop above.

| What | Result |
|---|---|
| Live camera with tracking and pose, two people in view | about 20 frames per second plugged in, 10 to 14 on battery |
| Tracking on three CHAD clips | IDF1 0.78, 0.75 and 0.88 |
| Pose on the same clips | PCK@0.2 of 0.94, 0.90 and 0.96 |
| Activity recognition on 8 WISDM users the model never saw | 92.33% accuracy |

Known limits: two people in similar clothes who fully hide each other can swap IDs, people shorter than about 60 pixels
get no body points, and distances in metres are estimates, because the cameras are not calibrated.

## Folders

| Path | What it holds |
|---|---|
| `3_App/sentinel_runtime/` | The app: server, pipelines, web pages, tests |
| `3_App/deliverables/` | The motion pre-filter and person detector, with their evaluation on CHAD |
| `2_Demo_Files/` | Phone sensor recordings to try; put your own videos in `Videos/` |
| `docs/` | User guide, design notes, screenshots |

## Tests

```powershell
cd 3_App
.venv\Scripts\python sentinel_runtime\tests\run_all_tests.py
```

This starts a separate test server with an empty database, runs every test and writes a summary to `sentinel_runtime\tests\results\`.
Two public datasets are needed for all of them:

- **CHAD:** put `CHAD_Videos` and `CHAD_Meta` in `3_App`, then run `sentinel_runtime\tests\make_test_clips.py` once.
- **WISDM:** save its raw file as `3_App\Updated_HARS\Updated_HARS\WISDM_dataset_raw.txt`.

On 22 December 2026, in a fresh copy of this repository, 103 of 105 checks passed. The two failures are known. In one clip CHAD labels only
its actors, so correctly detected bystanders count as mistakes. In another, two people in similar shirts hide each other
and the tracker mixes up their IDs.

## What is not in this repository

- Saved sessions, uploaded videos and the app's database.
- The CHAD demo videos and the raw WISDM file. Their authors distribute them.
- The original research scripts behind the sensor pipeline, by M Sudais ur Rehman. `har/` holds the version the app runs,
  with its trained model. Only retraining that model needs the original files.

## Team

| Member | Modules |
|---|---|
| Muhammad Ahmed | M1 to M4, M12 |
| M Sudais ur Rehman | M5 to M7, M14 |
| Abdulrehman Afaq | M8 to M11, M13, M14 |

## Built with

[Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) (AGPL-3.0),
[deep-sort-realtime](https://github.com/levan92/deep_sort_realtime) (MIT),
[MediaPipe](https://github.com/google-ai-edge/mediapipe) (Apache-2.0),
[FastAPI](https://github.com/fastapi/fastapi) (MIT), [SQLAlchemy](https://www.sqlalchemy.org) (MIT) and
[XGBoost](https://github.com/dmlc/xgboost) (Apache-2.0). Evaluated on [CHAD](https://github.com/TeCSAR-UNCC/CHAD) and
[WISDM](https://www.cis.fordham.edu/wisdm/dataset.php).

## Licence

Copyright (C) 2026 Muhammad Ahmed, M Sudais ur Rehman and Abdulrehman Afaq.

SENTINELAI is released under the [GNU Affero General Public License v3.0](LICENSE). Anyone may use, change and share it.
A changed version that is shared, or offered to others over a network, must come with its source code under the same
licence.

These parts keep their own terms: the MediaPipe pose model (`pose_landmarker_full.task`, Apache-2.0), the phone sensor
recordings (from WISDM) and the video frames in the screenshots (from CHAD).
