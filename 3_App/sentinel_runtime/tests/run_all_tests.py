"""
Runs every SENTINELAI runtime test in one go and writes a summary.

Run from the 3_App folder (plug the laptop in first: on
battery Windows slows the GPU and the speed checks fail):

    .venv\\Scripts\\python.exe sentinel_runtime\\tests\\run_all_tests.py

What it does:
  1. starts a test server on port 8030 with a throw-away database and upload
     folder (the real database and uploads are never touched),
  2. runs the tests one after another (never in parallel, so speed numbers
     are not disturbed),
  3. counts every [PASS] / [FAIL] line and writes
     tests/results/regression_<date>_<time>.md and .json.

Options: --only step4 (run the tests whose name contains "step4"),
         --skip step6 (leave those out),
         --postgres postgresql://user@localhost:5499/postgres  (run everything on
           PostgreSQL instead of SQLite: each test gets its own new, empty
           database, created through that address and dropped afterwards).
"""
import argparse
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
MODULE_ROOT = os.path.dirname(os.path.dirname(HERE))   # 3_App
RESULTS = os.path.join(HERE, "results")
PORT = 8030
URL = f"http://127.0.0.1:{PORT}"

# Order matters only for readability; each test is independent.
# needs_server: talks to the shared test server through SENTINEL_URL.
TESTS = [
    ("test_step1_api.py", True),
    ("test_step2_api.py", True),
    ("test_step3_api.py", True),
    ("test_step3_tracking.py", False),
    ("test_step4_api.py", True),
    ("test_step4_pose.py", False),
    ("test_step5_storage.py", False),
    ("test_step5_api.py", False),
    ("test_step6_live.py", False),
    ("test_step6_api.py", False),
    ("test_step6_shutdown.py", False),
    ("test_step7_sensors.py", False),
    ("test_step7_api.py", False),
    ("test_step8_movement.py", False),
]

LINE = re.compile(r"^\[(PASS|FAIL)\]\s*(.*)$")


def on_battery():
    """True when Windows reports the laptop is running on battery."""
    try:
        import ctypes

        class SPS(ctypes.Structure):
            _fields_ = [("ACLineStatus", ctypes.c_ubyte), ("BatteryFlag", ctypes.c_ubyte),
                        ("BatteryLifePercent", ctypes.c_ubyte), ("SystemStatusFlag", ctypes.c_ubyte),
                        ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]
        s = SPS()
        ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s))
        return s.ACLineStatus == 0
    except Exception:
        return False


PG = {"admin": None, "dbs": []}   # --postgres: the admin address, and the databases made for tests


def fresh_database(tmp, label):
    """A new empty database for one test: SQLite file, or a new PostgreSQL database."""
    if not PG["admin"]:
        return "sqlite:///" + os.path.join(tmp, f"{label}.db").replace("\\", "/")
    from sqlalchemy import create_engine, text
    from sqlalchemy.engine import make_url
    name = f"sentinel_test_{label}_{os.getpid()}".lower()
    eng = create_engine(PG["admin"].replace("postgresql://", "postgresql+psycopg2://", 1), isolation_level="AUTOCOMMIT")
    with eng.connect() as c:
        c.execute(text(f'DROP DATABASE IF EXISTS "{name}"'))
        c.execute(text(f'CREATE DATABASE "{name}"'))
    eng.dispose()
    PG["dbs"].append(name)
    return make_url(PG["admin"]).set(database=name).render_as_string(hide_password=False)


def drop_databases():
    if not PG["admin"] or not PG["dbs"]:
        return
    from sqlalchemy import create_engine, text
    eng = create_engine(PG["admin"].replace("postgresql://", "postgresql+psycopg2://", 1), isolation_level="AUTOCOMMIT")
    with eng.connect() as c:
        for name in PG["dbs"]:
            c.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
    eng.dispose()


def start_server(tmp):
    env = dict(os.environ,
               DATABASE_URL=fresh_database(tmp, "server"),
               SENTINEL_UPLOAD_DIR=os.path.join(tmp, "uploads"),
               PYTHONIOENCODING="utf-8")
    log = open(os.path.join(tmp, "server.log"), "w", encoding="utf-8")
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "sentinel_runtime.server:app",
                             "--host", "127.0.0.1", "--port", str(PORT)],
                            cwd=MODULE_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    t0 = time.time()
    while time.time() - t0 < 180:
        if proc.poll() is not None:
            raise RuntimeError(f"test server exited early, see {log.name}")
        try:
            if requests.get(f"{URL}/api/health", timeout=2).ok:
                return proc
        except requests.RequestException:
            pass
        time.sleep(1)
    proc.terminate()
    raise RuntimeError("test server did not answer within 3 minutes")


def run_test(name, tmp):
    env = dict(os.environ, SENTINEL_URL=URL, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    if PG["admin"]:  # the tests use SENTINEL_TEST_DATABASE_URL instead of their own SQLite file
        env["SENTINEL_TEST_DATABASE_URL"] = fresh_database(tmp, name[:-3])
    t0 = time.time()
    p = subprocess.run([sys.executable, os.path.join(HERE, name)], cwd=MODULE_ROOT, env=env,
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=3600)
    out = p.stdout + ("\n" + p.stderr if p.stderr.strip() else "")
    with open(os.path.join(tmp, name + ".log"), "w", encoding="utf-8") as f:
        f.write(out)
    checks = [(m.group(1), m.group(2)) for m in map(LINE.match, out.splitlines()) if m]
    return {"test": name, "exit_code": p.returncode, "seconds": round(time.time() - t0, 1),
            "passed": sum(1 for r, _ in checks if r == "PASS"),
            "failed": sum(1 for r, _ in checks if r == "FAIL"),
            "checks": [{"result": r, "detail": d[:400]} for r, d in checks],
            "tail": out.strip().splitlines()[-8:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--skip", default="")
    ap.add_argument("--postgres", default="", help="admin address of a PostgreSQL server to test on")
    args = ap.parse_args()

    tests = [(n, s) for n, s in TESTS if args.only in n and not (args.skip and args.skip in n)]
    battery = on_battery()
    if battery:
        print("WARNING: the laptop is on battery; speed checks will probably fail. Plug it in.")
    tmp = tempfile.mkdtemp(prefix="sentinel_regression_")
    started = datetime.datetime.now()
    PG["admin"] = args.postgres or None
    server = start_server(tmp) if any(s for _, s in tests) else None
    results = []
    try:
        for name, _ in tests:
            print(f"--- {name} ...", flush=True)
            r = run_test(name, tmp)
            results.append(r)
            print(f"    {r['passed']} pass, {r['failed']} fail, exit {r['exit_code']}, {r['seconds']} s", flush=True)
            for c in r["checks"]:
                if c["result"] == "FAIL":
                    print(f"    FAIL: {c['detail'][:200]}", flush=True)
    finally:
        if server:
            server.terminate()
            try:
                server.wait(15)
            except subprocess.TimeoutExpired:
                server.kill()
        drop_databases()

    total_p = sum(r["passed"] for r in results)
    total_f = sum(r["failed"] for r in results)
    crashed = [r["test"] for r in results if r["exit_code"] not in (0, 1) or (r["passed"] + r["failed"] == 0
                                                                           and r["exit_code"] != 0)]
    os.makedirs(RESULTS, exist_ok=True)
    stamp = started.strftime("%Y-%m-%d_%H%M")
    summary = {"started": started.isoformat(timespec="seconds"),
               "minutes": round((datetime.datetime.now() - started).total_seconds() / 60, 1),
               "on_battery": battery, "passed": total_p, "failed": total_f, "crashed": crashed,
               "python": sys.version.split()[0], "database": "PostgreSQL" if PG["admin"] else "SQLite",
               "tests": results}
    with open(os.path.join(RESULTS, f"regression_{stamp}.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    md = [f"# Regression run {started:%Y-%m-%d %H:%M}", "",
          f"**{total_p} / {total_p + total_f} checks pass** · {summary['minutes']} min · "
          f"{'ON BATTERY (speed checks unreliable)' if battery else 'plugged in'} · "
          f"database: {summary['database']}", "",
          "| Test | Pass | Fail | Exit | Seconds |", "|---|---|---|---|---|"]
    md += [f"| {r['test']} | {r['passed']} | {r['failed']} | {r['exit_code']} | {r['seconds']} |" for r in results]
    fails = [(r["test"], c["detail"]) for r in results for c in r["checks"] if c["result"] == "FAIL"]
    if fails:
        md += ["", "## Failed checks", ""] + [f"- **{t}**: {d}" for t, d in fails]
    if crashed:
        md += ["", "## Crashed (no result lines or unusual exit code)", ""] + [f"- {t}" for t in crashed]
    with open(os.path.join(RESULTS, f"regression_{stamp}.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print(f"\n{total_p} / {total_p + total_f} checks pass. Summary: tests/results/regression_{stamp}.md")
    print(f"Per-test logs: {tmp}")
    shutil.rmtree(os.path.join(tmp, "uploads"), ignore_errors=True)


if __name__ == "__main__":
    main()
