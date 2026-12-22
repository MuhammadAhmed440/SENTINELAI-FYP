"""Web API for the sensor HAR pipeline: upload a raw .txt, run the 9 paper steps one at a time with
your own settings, stream it as a live sensor, and fetch everything for the report page.
All maths is the paper's own code (pipeline.py)."""
import asyncio
import json
import os
import threading
import time
import uuid
from collections import Counter, OrderedDict

import numpy as np
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse, StreamingResponse

from . import pipeline as P

router = APIRouter(prefix="/api/har")
SAMPLES = os.path.join(P.HERE, "samples")
MAX_BYTES = 200 * 1024 * 1024
MAX_SESSIONS = 6
SESSIONS = OrderedDict()
_lock = threading.Lock()
_model = None
EXCERPT = 400   # samples drawn in the step charts (20 s at 20 Hz)


def get_model():
    global _model
    with _lock:
        if _model is None:
            if not os.path.exists(P.MODEL_PATH):
                raise HTTPException(503, "The HAR model isn't built yet. Run: "
                                         ".venv\\Scripts\\python.exe -m sentinel_runtime.har.build_model")
            _model = P.load_model()
    return _model


def _session(sid):
    s = SESSIONS.get(sid)
    if s is None:
        raise HTTPException(404, "Unknown or expired session; upload the file again.")
    return s


def _r(a, d=3):
    return np.round(np.nan_to_num(np.asarray(a, dtype=np.float64)), d).tolist()


def _group_alpha(m):
    tot = np.zeros(4)
    for row in m["aff"]["scores"]:
        tot[P.feature_group(row["feature"])] += row["attention_weight"]
    return tot / tot.sum()


def _dtw_dim(m):
    sel = m["hfia"]["selected"]
    return sel.index("attention_fused_feature") if "attention_fused_feature" in sel else 0


# ---------------------------------------------------------------- model + samples
@router.get("/model")
def model_info():
    m = get_model()
    d = _dtw_dim(m)
    return {"metrics": m["metrics"], "hfia": {"history": [], "n_total": m["hfia"]["n_total"], "lambda": 0.02,
                                              "settings": m["hfia"]["settings"], "acc": m["hfia"]["acc"],
                                              "fitness": m["hfia"]["fitness"]},
            "n_selected": len(m["hfia"]["selected"]), "alpha": _r(_group_alpha(m), 4), "groups": P.GROUPS,
            "params": m["params"], "activities": P.ACTIVITIES, "dtw_feature": m["hfia"]["selected"][d],
            "templates": [{"activity": a, "seq": _r(m["align"]["barycenters"][a][:, d])} for a in P.ACTIVITIES]}


@router.get("/samples")
def samples():
    if not os.path.isdir(SAMPLES):
        return []
    return [{"name": f, "kb": round(os.path.getsize(os.path.join(SAMPLES, f)) / 1024)}
            for f in sorted(os.listdir(SAMPLES)) if f.endswith(".txt")]


@router.get("/samples/{name}")
def sample_file(name: str):
    path = os.path.join(SAMPLES, os.path.basename(name))
    if not os.path.isfile(path):
        raise HTTPException(404, "No such sample.")
    return FileResponse(path, media_type="text/plain", filename=os.path.basename(name))


# ---------------------------------------------------------------- upload (step 0)
def _create(text, name):
    m = get_model()
    data = P.parse_raw(text)
    n = len(data["acc"])
    if n < 50:
        raise HTTPException(422, f"Only {n} readings could be read. Expected lines like "
                                 "'user,activity,timestamp,x,y,z;' or 'timestamp,x,y,z' or 'x,y,z'.")
    fs_est = P.estimate_fs(data["t"])
    segs = P.segments(data)
    longest = max(segs, key=lambda se: se[1] - se[0])
    a = next((s for s, e in segs if e - s >= EXCERPT), longest[0])
    excerpt = (a, min(n, a + EXCERPT))
    acts = None
    if data["labelled"]:
        acts = [{"activity": k, "samples": v} for k, v in Counter(x for x in data["acts"] if x).most_common()]
    users = sorted(set(data["users"]))
    s = {"id": uuid.uuid4().hex[:12], "name": name, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
         "data": data, "params": dict(m["params"]), "excerpt": excerpt, "results": {}, "state": {}}
    if fs_est:
        s["params"]["fs"] = fs_est
    ex = data["acc"][excerpt[0]:excerpt[1]]
    s["summary"] = {"name": name, "samples": n, "bad_lines": data["bad"], "labelled": data["labelled"],
                    "fs_estimate": fs_est, "fs": s["params"]["fs"], "users": users[:50], "n_users": len(users),
                    "duration_s": round(n / s["params"]["fs"], 1), "activities": acts, "segments": len(segs),
                    "preview": {"x": _r(ex[:, 0]), "y": _r(ex[:, 1]), "z": _r(ex[:, 2])},
                    "excerpt_start_s": round(excerpt[0] / s["params"]["fs"], 2),
                    "known_test_users": [u for u in users if u in m["metrics"]["test_users"]],
                    "known_train_users": [u for u in users if u in m["metrics"]["train_users"]]}
    with _lock:
        SESSIONS[s["id"]] = s
        while len(SESSIONS) > MAX_SESSIONS:
            SESSIONS.popitem(last=False)
    return {"id": s["id"], "summary": s["summary"], "params": s["params"]}


@router.post("/sessions")
async def create_session(request: Request, name: str = Query("upload.txt"), sample: str = Query(None)):
    if sample:
        path = os.path.join(SAMPLES, os.path.basename(sample))
        if not os.path.isfile(path):
            raise HTTPException(404, "No such sample.")
        with open(path, encoding="utf-8", errors="ignore") as fh:
            text = fh.read()
        name = os.path.basename(sample)
    else:
        body = await request.body()
        if not body:
            raise HTTPException(400, "Send the .txt file as the request body.")
        if len(body) > MAX_BYTES:
            raise HTTPException(413, "File is larger than 200 MB.")
        text = body.decode("utf-8", errors="ignore")
    return await asyncio.to_thread(_create, text, os.path.basename(name)[:120])


@router.get("/sessions/{sid}")
def session_info(sid: str):
    s = _session(sid)
    return {"id": s["id"], "summary": s["summary"], "params": s["params"], "created": s["created"],
            "results": {str(k): v for k, v in s["results"].items()}}


# ---------------------------------------------------------------- the 9 steps
def _ex(s, arr):
    a, b = s["excerpt"]
    return arr[a:b]


def step1(s, m, p):
    d = s["data"]
    filt = np.zeros_like(d["acc"])
    for a, b in P.segments(d):
        filt[a:b] = P.bilateral(d["acc"][a:b], p["sigma_spatial"], p["sigma_color"])
    s["state"]["filtered"] = filt
    raw, f = _ex(s, d["acc"]), _ex(s, filt)
    rough_raw = np.abs(np.diff(d["acc"], axis=0)).mean(0)
    rough_f = np.abs(np.diff(filt, axis=0)).mean(0)
    r = int(np.ceil(3 * p["sigma_spatial"]))
    return {"raw": {k: _r(raw[:, i]) for i, k in enumerate("xyz")},
            "filtered": {k: _r(f[:, i]) for i, k in enumerate("xyz")},
            "noise_removed": _r(np.std(d["acc"] - filt, axis=0)),
            "roughness_drop_pct": _r(100 * (1 - rough_f / (rough_raw + 1e-12)), 1),
            "kernel": _r([np.exp(-k * k / (2 * p["sigma_spatial"] ** 2)) for k in range(-r, r + 1)])}


def step2(s, m, p):
    d = s["data"]
    filt = s["state"]["filtered"]
    w = np.clip(np.asarray(p["mkf_weights"], float), 0, None)
    w = w / w.sum()
    ch = np.zeros((len(filt), len(P.CHANNELS)))
    for a, b in P.segments(d):
        ch[a:b] = P.mkf(filt[a:b], w)
    s["state"]["channels"] = ch
    e = _ex(s, ch)
    return {"gyro": {k: _r(e[:, 4 + i]) for i, k in enumerate("xyz")}, "acc_mag": _r(e[:, 3]),
            "gyro_mag": _r(e[:, 7]), "kernels": {k: _r(e[:, 8 + i]) for i, k in enumerate(P.KERNELS)},
            "fused": _r(e[:, 13]), "weights": _r(w, 3), "kernel_names": P.KERNELS,
            "kernel_corr": _r([np.corrcoef(ch[:, 8 + i], ch[:, 13])[0, 1] for i in range(5)])}


def step3(s, m, p):
    d = s["data"]
    L = int(p["window"])
    S = max(1, int(L * (1 - float(p["overlap"]))))          # STEP_SIZE = int(WINDOW_SIZE * (1 - OVERLAP))
    wins, gid, dropped = [], [], 0
    for g, (a, b) in enumerate(P.segments(d)):
        st = P.window_starts(b - a, L, S)
        if len(st) == 0:
            dropped += b - a
        wins += [(a + x, a + x + L) for x in st]
        gid += [g] * len(st)
    W = np.array(wins, int).reshape(-1, 2)
    if len(W) == 0:
        raise HTTPException(422, f"Every user-activity sequence is shorter than one window ({L} samples). "
                                 "Use a smaller window.")
    s["state"]["windows"], s["state"]["group_of"] = W, np.array(gid)
    s["state"]["L"], s["state"]["hop"] = L, S
    a, b = s["excerpt"]
    shown = [(int(x - a), int(y - a)) for x, y in W if x < b and y > a][:8]
    per = None
    if d["labelled"]:
        per = [{"activity": k, "windows": v} for k, v in Counter(d["acts"][W[:, 0]]).most_common()]
    return {"n_windows": int(len(W)), "L": L, "S": S, "seconds": round(L / p["fs"], 2),
            "hop_seconds": round(S / p["fs"], 2), "dropped_samples": int(dropped), "per_activity": per,
            "signal": _r(_ex(s, s["state"]["channels"])[:, 13]), "shown": shown, "trained_L": m["params"]["window"]}


FEATURE_SHOW = ["magnitude_mean", "magnitude_std", "magnitude_energy", "x_mean", "y_mean", "z_mean", "magnitude_range",
                "magnitude_iqr", "magnitude_skew", "magnitude_kurtosis", "magnitude_dom_freq", "magnitude_spec_entropy",
                "y_dom_freq", "magnitude_mcr", "magnitude_entropy", "sma", "gyro_magnitude_mean", "gyro_magnitude_std",
                "kernel_linear_mean", "kernel_polynomial_mean", "kernel_rbf_mean", "kernel_sigmoid_std",
                "neuro_fuzzy_fusion_mean", "neuro_fuzzy_fusion_std", "xy_corr", "yz_corr"]


def step4(s, m, p):
    names = P.feature_names()
    groups = np.array([P.feature_group(n) for n in names])
    X = P.window_tensor(s["state"]["channels"], s["state"]["windows"])
    F = P.extract_features(X, p["fs"])
    s["state"]["F"] = F
    idx = [names.index(n) for n in FEATURE_SHOW]
    rows = np.unique(np.linspace(0, len(F) - 1, min(60, len(F))).astype(int))
    Z = np.clip((F[rows][:, idx] - m["aff"]["full_mean"][idx]) / m["aff"]["full_scale"][idx], -3, 3)
    out = {"n_features": len(names), "per_group": [int((groups == g).sum()) for g in range(4)], "groups": P.GROUPS,
           "heat": {"features": FEATURE_SHOW, "windows": rows.tolist(), "z": _r(Z, 2)},
           "first_window": [{"feature": names[i], "group": P.GROUPS[groups[i]], "value": round(float(F[0, i]), 4)}
                            for i in idx[:14]]}
    d = s["data"]
    if d["labelled"]:
        lab = d["acts"][s["state"]["windows"][:, 0]]
        key = ["magnitude_std", "magnitude_dom_freq", "magnitude_mcr", "sma"]
        ki = [names.index(k) for k in key]
        out["per_activity"] = {"features": key, "rows": [
            {"activity": a, "values": _r(F[lab == a][:, ki].mean(0))} for a in P.ACTIVITIES if (lab == a).any()]}
    return out


def step5(s, m, p):
    A = P.apply_aff(s["state"]["F"], m)
    s["state"]["A"] = A
    top = m["aff"]["top"]
    tg = np.array([P.feature_group(f) for f in top])
    rows = np.unique(np.linspace(0, len(A) - 1, min(150, len(A))).astype(int))
    return {"alpha": _r(_group_alpha(m), 4), "groups": P.GROUPS, "n_top": len(top),
            "top": [{"feature": r["feature"], "group": P.GROUPS[P.feature_group(r["feature"])],
                     "weight": round(float(r["attention_weight"]), 5), "mi": r["mutual_info_score"],
                     "rf": r["random_forest_score"]} for r in m["aff"]["scores"][:15]],
            "fused_series": {g: _r(A[rows][:, :len(top)][:, tg == k].sum(1), 3) for k, g in enumerate(P.GROUPS)},
            "total_series": _r(A[rows, len(top)], 3), "windows": rows.tolist(), "dim": int(A.shape[1])}


def step6(s, m, p):
    s["state"]["S"] = s["state"]["A"][:, m["hfia"]["idx"]]
    anames = P.aff_names(m)
    cat = np.array([4 if n == "attention_fused_feature" else P.feature_group(n[4:] if n.startswith("att_") else n)
                    for n in anames])
    sel = m["hfia"]["idx"]
    return {"history": [], "settings": m["hfia"]["settings"], "acc": m["hfia"]["acc"], "fitness": m["hfia"]["fitness"],
            "n_total": int(len(anames)), "n_selected": int(len(sel)), "lambda": 0.02,
            "per_group": [{"group": g, "total": int((cat == k).sum()), "kept": int((cat[sel] == k).sum())}
                          for k, g in enumerate(P.GROUPS + ["AFF fused"])],
            "selected": m["hfia"]["selected"]}


def step7(s, m, p):
    from tslearn.metrics import dtw_path
    Z = P.select_and_scale(s["state"]["A"], m)
    s["state"]["Z"] = Z
    gid = s["state"]["group_of"]
    ug = np.unique(gid)
    dists = np.array([P.soft_dtw_to_barycenters(Z[gid == g], m, p["gamma"]) for g in ug])
    i = int(np.clip(p.get("inspect", 0), 0, len(ug) - 1))
    near = int(dists[i].argmin())
    seq = Z[gid == ug[i]]
    bary = m["align"]["barycenters"][P.ACTIVITIES[near]]
    path, _ = dtw_path(seq, bary)
    dim = _dtw_dim(m)
    d = s["data"]
    first = s["state"]["windows"][gid == ug[i]][0, 0]
    label = f"user {d['users'][first]}" + (f", {d['acts'][first]}" if d["labelled"] else "")
    nearest = Counter(P.ACTIVITIES[k] for k in dists.argmin(1))
    return {"inspect": i, "n_groups": int(len(ug)), "group_label": label, "seq_len": int(len(seq)),
            "dim_name": m["hfia"]["selected"][dim], "window_seq": _r(seq[:, dim]), "template_seq": _r(bary[:, dim]),
            "template_activity": P.ACTIVITIES[near], "path": [list(map(int, x)) for x in path[::max(1, len(path) // 80)]],
            "distances": _r(dists[i], 2), "activities": P.ACTIVITIES, "gamma": p["gamma"],
            "nearest_counts": [{"activity": a, "windows": nearest.get(a, 0)} for a in P.ACTIVITIES]}


def step8(s, m, p):
    d = s["data"]
    W = s["state"]["windows"]
    truth = None
    if d["labelled"]:
        lab = d["acts"][W[:, 0]]
        truth = np.array([P.ACTIVITIES.index(a) if a in P.ACTIVITIES else -1 for a in lab])
    s["state"]["truth"] = truth
    return {"mapping": [{"activity": a, "code": c,
                         "windows": None if truth is None else int((truth == c).sum())} for c, a in enumerate(P.ACTIVITIES)],
            "unknown_windows": None if truth is None else int((truth == -1).sum()), "labelled": d["labelled"]}


def step9(s, m, p):
    st = s["state"]
    t0 = time.perf_counter()
    proba = m["xgb"].predict_proba(st["Z"])
    ms = (time.perf_counter() - t0) * 1000
    pred, conf = proba.argmax(1), proba.max(1)
    W, fs = st["windows"], p["fs"]
    users = s["data"]["users"][W[:, 0]]
    episodes = []
    for k in range(len(pred)):
        if episodes and episodes[-1]["code"] == pred[k] and W[k, 0] <= episodes[-1]["end_idx"]:
            episodes[-1].update(end_idx=int(W[k, 1]), n=episodes[-1]["n"] + 1, conf=episodes[-1]["conf"] + float(conf[k]))
        else:
            episodes.append({"code": int(pred[k]), "start_idx": int(W[k, 0]), "end_idx": int(W[k, 1]), "n": 1,
                             "conf": float(conf[k]), "user": str(users[k])})
    for e in episodes:
        e.update(activity=P.ACTIVITIES[e["code"]], start=round(e["start_idx"] / fs, 1), end=round(e["end_idx"] / fs, 1),
                 duration=round((e["end_idx"] - e["start_idx"]) / fs, 1), conf=round(e["conf"] / e["n"], 3))
    secs = Counter()
    for k in range(len(pred)):
        secs[P.ACTIVITIES[pred[k]]] += st["hop"] / fs      # each window adds one hop of new time
    out = {"n_windows": int(len(pred)), "predict_ms": round(ms, 1), "per_window_ms": round(ms / max(1, len(pred)), 3),
           "mean_confidence": round(float(conf.mean()), 3),
           "timeline": [{"start": round(W[k, 0] / fs, 1), "end": round(W[k, 1] / fs, 1), "code": int(pred[k]),
                         "conf": round(float(conf[k]), 3)} for k in range(len(pred))][:4000],
           "distribution": [{"activity": a, "seconds": round(secs.get(a, 0.0), 1)} for a in P.ACTIVITIES],
           "episodes": episodes[:400],
           "table": [{"window": k, "user": str(users[k]), "start": round(W[k, 0] / fs, 1), "end": round(W[k, 1] / fs, 1),
                      "activity": P.ACTIVITIES[pred[k]], "conf": round(float(conf[k]), 3),
                      "probs": _r(proba[k], 3)} for k in range(min(len(pred), 300))],
           "activities": P.ACTIVITIES}
    truth = st.get("truth")
    if truth is not None:
        ok = truth >= 0
        out["truth_timeline"] = [{"start": round(W[k, 0] / fs, 1), "end": round(W[k, 1] / fs, 1), "code": int(truth[k])}
                                 for k in range(len(pred)) if truth[k] >= 0][:4000]
        for row in out["table"]:
            t = truth[row["window"]]
            row["truth"] = P.ACTIVITIES[t] if t >= 0 else None
        if ok.any():
            yt, yp = truth[ok], pred[ok]
            cm = np.zeros((6, 6), int)
            np.add.at(cm, (yt, yp), 1)
            per = []
            for c, a in enumerate(P.ACTIVITIES):
                tp = cm[c, c]
                prec = tp / cm[:, c].sum() if cm[:, c].sum() else 0.0
                rec = tp / cm[c].sum() if cm[c].sum() else 0.0
                f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
                per.append({"activity": a, "precision": round(float(prec), 3), "recall": round(float(rec), 3),
                            "f1": round(float(f1), 3), "support": int(cm[c].sum())})
            out["evaluation"] = {"accuracy": round(float((yt == yp).mean()), 4), "confusion": cm.tolist(),
                                 "per_class": per, "n": int(ok.sum())}
    return out


STEPS = {1: step1, 2: step2, 3: step3, 4: step4, 5: step5, 6: step6, 7: step7, 8: step8, 9: step9}
STEP_PARAMS = {1: ("fs", "sigma_spatial", "sigma_color"), 2: ("mkf_weights",), 3: ("window", "overlap"),
               7: ("gamma", "inspect")}


def _run(s, n, body):
    m = get_model()
    p = s["params"]
    for k in STEP_PARAMS.get(n, ()):
        if k in body and body[k] is not None:
            p[k] = [float(v) for v in body[k]] if k == "mkf_weights" else float(body[k])
    if (p["fs"] <= 0 or p["window"] < 20 or not 0 <= p["overlap"] < 0.95 or p["sigma_spatial"] <= 0
            or p["sigma_color"] <= 0 or p["gamma"] <= 0 or sum(p["mkf_weights"]) <= 0):
        raise HTTPException(422, "Settings out of range (fs > 0, window >= 20, overlap 0-0.95, sigmas, gamma and "
                                 "weights > 0).")
    t0 = time.perf_counter()
    res = STEPS[n](s, m, p)
    res["seconds"] = round(time.perf_counter() - t0, 2)
    res["params"] = {k: p[k] for k in STEP_PARAMS.get(n, ()) if k in p}
    for k in list(s["results"]):
        if k >= n:
            del s["results"][k]      # re-running a step invalidates the later ones
    s["results"][n] = res
    return res


@router.post("/sessions/{sid}/steps/{n}")
async def run_step(sid: str, n: int, request: Request):
    s = _session(sid)
    if n not in STEPS:
        raise HTTPException(404, "Steps are 1-9.")
    if n > 1 and n - 1 not in s["results"]:
        raise HTTPException(409, f"Run step {n - 1} first.")
    try:
        body = await request.json()
    except Exception:
        body = {}
    return await asyncio.to_thread(_run, s, n, body or {})


@router.post("/sessions/{sid}/run-all")
async def run_all(sid: str):
    s = _session(sid)
    for n in range(1, 10):
        await asyncio.to_thread(_run, s, n, {})
    return session_info(sid)


# ---------------------------------------------------------------- live stream
def _classify_tail(m, p, acc):
    """Newest window through the same chain: filter + MKF on the buffer, features, AFF, HFIA, scaler, XGBoost."""
    t0 = time.perf_counter()
    w = np.asarray(p["mkf_weights"], float)
    ch = P.mkf(P.bilateral(acc, p["sigma_spatial"], p["sigma_color"]), w / w.sum())
    F = P.extract_features(ch[-int(p["window"]):][None], p["fs"])
    proba, _ = P.classify(F, m)
    return proba[0], (time.perf_counter() - t0) * 1000


@router.get("/sessions/{sid}/stream")
async def stream(sid: str, request: Request, speed: float = Query(5.0, ge=0.25, le=100)):
    s = _session(sid)
    m = get_model()
    p = dict(s["params"])
    d = s["data"]
    acc, acts = d["acc"], d["acts"]
    n, fs, L = len(acc), float(p["fs"]), int(p["window"])
    hop = max(1, int(round(fs)))                   # a new decision every second of data

    async def gen():
        meta = {"n": n, "fs": fs, "L": L, "hop": hop, "labelled": d["labelled"], "activities": P.ACTIVITIES,
                "speed": speed, "name": s["name"]}
        yield f"event: meta\ndata: {json.dumps(meta)}\n\n"
        start = time.monotonic()
        pos = 0
        while pos < n:
            if await request.is_disconnected():
                return
            end = min(n, pos + hop)
            msg = {"pos": end, "t": round(end / fs, 2), "samples": _r(acc[pos:end:2], 2)}
            if end >= L:
                proba, ms = await asyncio.to_thread(_classify_tail, m, p, acc[max(0, end - 2 * L):end])
                msg.update(code=int(proba.argmax()), proba=_r(proba, 3), latency_ms=round(ms, 1))
                if acts is not None:
                    c = Counter(acts[end - L:end]).most_common(1)[0][0]
                    msg["truth"] = P.ACTIVITIES.index(c) if c in P.ACTIVITIES else -1
            yield f"data: {json.dumps(msg)}\n\n"
            pos = end
            await asyncio.sleep(max(0.0, start + pos / fs / speed - time.monotonic()))
        yield "event: end\ndata: {}\n\n"
    return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-store"})


@router.get("/phone/stream")
async def phone_stream(request: Request, url: str = Query(..., max_length=200)):
    """Live activity from a phone running Phyphox: every second, the newest 10 s go through the 9 steps."""
    from .phone import PhoneSource
    m = get_model()
    p = dict(m["params"])
    fs, L = float(p["fs"]), int(p["window"])

    def event(name, data):
        return f"event: {name}\ndata: {json.dumps(data)}\n\n"

    async def gen():
        src = None
        try:
            try:
                src = PhoneSource(url)
                info = await asyncio.to_thread(src.connect)
            except (ValueError, ConnectionError) as e:
                yield event("fail", {"message": str(e)})
                return
            yield event("meta", {"n": None, "fs": fs, "L": L, "hop": int(fs), "labelled": False, "live": True,
                                 "activities": P.ACTIVITIES, "speed": 1, "name": f"Phone {src.base}", **info})
            sent, tick = 0, time.monotonic()
            while not await request.is_disconnected():
                tick += 1.0
                await asyncio.sleep(max(0.0, tick - time.monotonic()))
                if src.error:
                    yield event("fail", {"message": src.error})
                    return
                total = src.total
                if total <= sent:
                    yield event("status", {"message": "Waiting for readings - press ▶ in Phyphox if it is not measuring.",
                                           "measuring": src.measuring})
                    continue
                newest = src.window(total - sent)
                sent = total
                msg = {"pos": total, "t": round(total / fs, 2), "samples": _r(newest[::2], 2), "raw_hz": src.raw_hz}
                if total >= L:
                    proba, ms = await asyncio.to_thread(_classify_tail, m, p, src.window(2 * L))
                    msg.update(code=int(proba.argmax()), proba=_r(proba, 3), latency_ms=round(ms, 1))
                else:
                    msg["buffering"] = round(total / L, 2)
                yield f"data: {json.dumps(msg)}\n\n"
        finally:
            if src is not None:
                src.stop()
    return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-store"})
