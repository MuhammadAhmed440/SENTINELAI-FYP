"""
SENTINELAI -- ONE command that produces every remaining Block 1 + Block 2 result
===============================================================================
Run from the FYP folder with the venv active:

    python deliverables\\run_final_block1_2.py

It runs, in order, and logs everything to deliverables\\final_run_log.txt:
  1. Environment check (GPU visible to PyTorch, dataset complete, weights).
  2. Finishes block1_fair_comparison.py (matched-operating-point FrameDiff vs
     MOG2 comparison; 26 of 40 clips were already done, ~10 min left).
  3. final_eval_block1_2.py over all 412 clips (~4-6 h). Resumable: if the
     laptop restarts or you press Ctrl+C, run this same command again and it
     continues from the next unfinished clip.
  4. final_analysis_block1_2.py -> deliverables\\final_eval_summary.json
     (a few minutes).

While it runs, Windows is asked not to sleep (only for as long as this
program is running). Keep the charger plugged in.
"""
import datetime
import os
import shutil
import subprocess
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(SCRIPT_DIR)
LOG = os.path.join(SCRIPT_DIR, "final_run_log.txt")


def log(msg):
    line = f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def keep_awake():
    if os.name == "nt":
        try:
            import ctypes
            ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
            ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
            log("Windows sleep is blocked while this program runs (display may still turn off).")
        except Exception as e:
            log(f"(could not block sleep: {e!r} -- set Power settings to 'never sleep' while plugged in)")


def run_step(name, args):
    log(f"=== {name} ===")
    t0 = time.time()
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    proc = subprocess.Popen([sys.executable] + args, cwd=BASE, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, env=env, text=True, encoding="utf-8",
                            errors="replace", bufsize=1)
    with open(LOG, "a", encoding="utf-8") as f:
        for line in proc.stdout:
            print(line, end="", flush=True)
            f.write(line)
    rc = proc.wait()
    log(f"=== {name}: exit code {rc}, {(time.time() - t0) / 60:.1f} min ===")
    return rc


def environment_check():
    log("=== Environment check ===")
    ok = True
    log(f"python {sys.version.split()[0]} at {sys.executable}")
    try:
        import torch
        cuda = torch.cuda.is_available()
        log(f"torch {torch.__version__}, CUDA available: {cuda}"
            + (f", GPU: {torch.cuda.get_device_name(0)}" if cuda else ""))
        if not cuda:
            log("ERROR: PyTorch cannot see the GPU. The benchmark earlier ran on the RTX 3060, so "
                "this is probably the wrong Python/venv. Activate .venv and try again.")
            ok = False
    except Exception as e:
        log(f"ERROR: torch not importable: {e!r}")
        ok = False
    try:
        import ultralytics
        log(f"ultralytics {ultralytics.__version__}")
    except Exception as e:
        log(f"ERROR: ultralytics not importable: {e!r}")
        ok = False
    vids = [f for f in os.listdir(os.path.join(BASE, "CHAD_Videos")) if f.endswith(".mp4")]
    pkls = [f for f in os.listdir(os.path.join(BASE, "CHAD_Meta", "annotations")) if f.endswith(".pkl")]
    npys = [f for f in os.listdir(os.path.join(BASE, "CHAD_Meta", "anomaly_labels")) if f.endswith(".npy")]
    log(f"dataset: {len(vids)} videos, {len(pkls)} annotation files, {len(npys)} label files")
    if len(vids) != 412:
        log("WARNING: expected 412 videos")
    missing = [v for v in vids if v[:-4] + ".pkl" not in set(pkls) or v[:-4] + ".npy" not in set(npys)]
    if missing:
        log(f"ERROR: videos without annotation/label files: {missing[:10]}")
        ok = False
    free_gb = shutil.disk_usage(SCRIPT_DIR).free / 1e9
    log(f"free disk space: {free_gb:.1f} GB (results need ~0.5 GB)")
    if free_gb < 2:
        log("ERROR: less than 2 GB free")
        ok = False
    for w in ("yolov8n.pt", "yolov8s.pt", "yolov8l.pt"):
        where = os.path.join(BASE, w)
        log(f"{w}: {'found' if os.path.exists(where) else 'not in FYP folder -- will download (needs internet)'}")
    return ok


def main():
    import argparse
    ap = argparse.ArgumentParser()
    # testing only -- the real run takes no arguments
    ap.add_argument("--test-allow-cpu", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--test-clips", nargs="+", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--test-max-frames", type=int, default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()

    log("#" * 90)
    log("SENTINELAI final Block 1 + Block 2 run started")
    keep_awake()
    if not environment_check() and not args.test_allow_cpu:
        log("Stopping: fix the errors above, then run the same command again.")
        sys.exit(1)
    eval_args = [os.path.join(SCRIPT_DIR, "final_eval_block1_2.py")]
    fair_args = [os.path.join(SCRIPT_DIR, "block1_fair_comparison.py")]
    if args.test_allow_cpu:
        eval_args.append("--allow-cpu")
        fair_args += ["--limit", "1"]
    if args.test_clips:
        eval_args += ["--clips"] + args.test_clips
    if args.test_max_frames:
        eval_args += ["--max-frames", str(args.test_max_frames)]
    try:
        rc = run_step("Step 1/3: finish matched-operating-point comparison (block1_fair_comparison.py)",
                      fair_args)
        if rc != 0:
            log("Step 1 failed -- continuing with the main evaluation anyway (it is independent).")
        rc = run_step("Step 2/3: full-dataset evaluation (final_eval_block1_2.py)", eval_args)
        if rc != 0:
            log("Step 2 did not finish cleanly. Re-run this same command to resume.")
            sys.exit(rc)
        rc = run_step("Step 3/3: analysis (final_analysis_block1_2.py)",
                      [os.path.join(SCRIPT_DIR, "final_analysis_block1_2.py")])
        if rc != 0:
            log("Analysis failed -- the raw results are safe in deliverables\\final_eval_raw.")
            sys.exit(rc)
    except KeyboardInterrupt:
        log("Stopped by Ctrl+C. Finished clips are saved -- run the same command again to resume.")
        sys.exit(130)
    log("ALL DONE. Results: deliverables\\final_eval_summary.json and deliverables\\final_eval_raw\\")
    log("The evaluation has finished.")


if __name__ == "__main__":
    main()
