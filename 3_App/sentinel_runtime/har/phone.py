"""Live accelerometer from a phone running the free Phyphox app (Android / iPhone), over Wi-Fi.

In Phyphox: open "Acceleration (with g)", menu -> "Allow remote access"; the app shows an address
such as http://192.168.1.5:8080. The laptop reads that address (the phone is the server), so the
SENTINELAI server stays reachable from this laptop only.

Phyphox remote API used:
  /config                     -> buffer names of the open experiment (accX, accY, accZ, acc_time ...)
  /control?cmd=clear|start    -> empty the buffers and start measuring
  /get?acc_time=T&accX=T|acc_time&...   -> new samples with time > T
The phone samples at ~100-500 Hz; the model was trained at 20 Hz, so readings are averaged into
50 ms bins (anti-aliasing) and handed out as a 20 Hz stream in m/s^2, like WISDM.
"""
import ipaddress
import json
import threading
import time
import urllib.parse
import urllib.request
from collections import deque

import numpy as np

FS = 20.0
POLL_S = 0.25
TIMEOUT_S = 3.0


def check_url(url):
    """Accept http(s)://host[:port] on the local network only (phones are on the same Wi-Fi)."""
    u = urllib.parse.urlsplit(url.strip())
    if u.scheme not in ("http", "https") or not u.hostname:
        raise ValueError("Type the address Phyphox shows, e.g. http://192.168.1.5:8080")
    try:
        ip = ipaddress.ip_address(u.hostname)
    except ValueError:
        ip = None
    local = u.hostname.endswith(".local") if ip is None else (ip.is_private or ip.is_loopback or ip.is_link_local)
    if not local:
        raise ValueError("Use the phone's local Wi-Fi address shown in Phyphox (e.g. http://192.168.1.5:8080).")
    return f"{u.scheme}://{u.netloc}"


def _get(base, path):
    with urllib.request.urlopen(base + path, timeout=TIMEOUT_S) as r:
        return json.loads(r.read().decode("utf-8", "ignore"))


def find_buffers(config):
    """Pick the x/y/z acceleration buffers and their time buffer from /config."""
    names = [b["name"] if isinstance(b, dict) else str(b) for b in config.get("buffers", [])]
    for pre in ("acc", "accg", "lin", ""):
        trio = [f"{pre}X", f"{pre}Y", f"{pre}Z"]
        if all(n in names for n in trio):
            t = next((n for n in (f"{pre}_time", f"{pre}Time", "acc_time", "time", "t") if n in names), None)
            if t:
                return trio, t
    raise ValueError("The open Phyphox experiment has no x/y/z acceleration. Open 'Acceleration (with g)'.")


class PhoneSource:
    """Polls the phone in a background thread and keeps the newest readings as a 20 Hz stream."""

    def __init__(self, url, keep_seconds=60):
        self.base = check_url(url)
        self.out = deque(maxlen=int(keep_seconds * FS))   # 20 Hz (x, y, z)
        self.total = 0                                     # 20 Hz samples produced so far
        self.raw_hz = None
        self.error = None
        self.measuring = False
        self._raw = []                                     # (t, x, y, z) not yet binned
        self._next_bin = 0
        self._last_t = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread = None

    def connect(self):
        """Check the phone answers, find the buffers, clear old data and start measuring."""
        try:
            cfg = _get(self.base, "/config")
        except Exception as e:
            raise ConnectionError(f"No answer from {self.base}. Is Phyphox open with remote access on, and are the "
                                  f"phone and laptop on the same Wi-Fi? ({type(e).__name__})")
        self.xyz, self.tname = find_buffers(cfg)
        for cmd in ("clear", "start"):
            try:
                _get(self.base, f"/control?cmd={cmd}")
            except Exception:
                pass
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return {"experiment": cfg.get("title") or cfg.get("crc32") or "Phyphox", "buffers": self.xyz + [self.tname]}

    def stop(self):
        self._stop.set()

    def _query(self):
        t = self.tname
        if self._last_t is None:                      # first request: whole buffers ("full" takes no reference)
            parts = [f"{b}=full" for b in [t] + self.xyz]
        else:                                         # then only readings newer than the last time we got
            th = repr(self._last_t)
            parts = [f"{t}={th}"] + [f"{b}={th}|{t}" for b in self.xyz]
        # Phyphox docs: the "|" must be URL-encoded as %7C, otherwise the phone answers 400
        return "/get?" + "&".join(urllib.parse.quote(p, safe="=") for p in parts)

    def _loop(self):
        fails = 0
        while not self._stop.is_set():
            try:
                d = _get(self.base, self._query())
                fails = 0
                self.error = None
                self.measuring = bool(d.get("status", {}).get("measuring", True))
                buf = d.get("buffer", {})
                cols = [buf.get(n, {}).get("buffer", []) for n in [self.tname] + self.xyz]
                n = min(len(c) for c in cols)
                if n:
                    a = np.array([c[:n] for c in cols], dtype=float).T          # (n, 4): t, x, y, z
                    a = a[np.isfinite(a).all(1)]
                    if self._last_t is not None:
                        a = a[a[:, 0] > self._last_t]
                    if len(a):
                        self._last_t = float(a[-1, 0])
                        self._ingest(a)
            except Exception as e:
                fails += 1
                if fails >= 3:
                    code = getattr(e, "code", None)
                    self.error = (f"The phone rejected the data request (HTTP {code}). Keep Phyphox on 'Acceleration (with g)' "
                                  "with remote access on." if code else
                                  f"Lost the phone ({type(e).__name__}). Check Wi-Fi and that Phyphox is still open.")
            self._stop.wait(POLL_S)

    def _ingest(self, a):
        """Average raw readings into 50 ms bins -> 20 Hz samples (missing bins repeat the last value)."""
        if not self._raw and not self.out:
            self._next_bin = int(np.floor(a[0, 0] * FS))       # start binning at the first reading
        self._raw.extend(a.tolist())
        dt = np.diff(a[:, 0])
        dt = dt[dt > 0]
        if len(dt) >= 5:
            self.raw_hz = round(1.0 / float(np.median(dt)))     # the phone's own sampling rate
        raw = np.array(self._raw)
        new = []
        while (self._next_bin + 1) / FS <= raw[-1, 0]:
            lo, hi = self._next_bin / FS, (self._next_bin + 1) / FS
            m = (raw[:, 0] >= lo) & (raw[:, 0] < hi)
            if m.any():
                new.append(raw[m, 1:].mean(0))
            elif new or self.out:
                new.append(new[-1] if new else self.out[-1])
            self._next_bin += 1
        keep = raw[:, 0] >= self._next_bin / FS
        self._raw = raw[keep].tolist()
        if new:
            with self._lock:
                self.out.extend(np.asarray(v, float) for v in new)
                self.total += len(new)

    def window(self, n):
        """Newest n samples at 20 Hz as an (n, 3) array (fewer if not collected yet)."""
        with self._lock:
            data = list(self.out)[-n:]
        return np.array(data, dtype=float).reshape(-1, 3)
