"""
Starts the SENTINELAI backend and opens the page in the browser once the
model has loaded. Used by "Start SENTINELAI.bat" in the FYP folder.

    .venv\\Scripts\\python.exe -m sentinel_runtime.launch [--no-browser] [--port 8000]

Shutting down (closing the window / Ctrl+C) with a live view open: uvicorn
normally waits for every open connection before it stops, and a live MJPEG
stream never closes by itself. So shutdown first tells the streams to end
(STREAMS_STOP), with a 3-second limit as a safety net; then the server's
own shutdown saves what the live cameras recorded.
"""
import argparse
import threading
import time
import urllib.request
import webbrowser

import uvicorn

HOST = "127.0.0.1"  # this computer only; nothing is exposed to the network


class Server(uvicorn.Server):
    async def shutdown(self, sockets=None):
        from .server import STREAMS_STOP
        STREAMS_STOP.set()
        await super().shutdown(sockets=sockets)


def open_when_ready(url):
    for _ in range(180):  # the model takes a few seconds to load onto the GPU
        try:
            with urllib.request.urlopen(url + "api/health", timeout=2) as r:
                if b'"ok"' in r.read():
                    webbrowser.open(url)
                    return
        except OSError:
            pass
        time.sleep(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    url = f"http://{HOST}:{args.port}/"
    print("Starting the SENTINELAI backend - loading the model takes a few seconds...")
    print(f"The page will open at {url}")
    print("Keep this window open while you use the page. Close it to stop the backend.\n")
    if not args.no_browser:
        threading.Thread(target=open_when_ready, args=(url,), daemon=True).start()
    Server(uvicorn.Config("sentinel_runtime.server:app", host=HOST, port=args.port,
                          timeout_graceful_shutdown=3)).run()
