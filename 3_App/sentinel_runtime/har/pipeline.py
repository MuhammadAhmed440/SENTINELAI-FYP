"""Sensor HAR pipeline of the ICET'26 paper, run on new data with the paper's own code.

Every computation below is ported line-for-line from the paper's scripts in
Updated_HARS/Updated_HARS (file named next to each function), only turned from
"read CSV -> loop -> write CSV" scripts into functions that work on any upload:

  1 Preprocessing.py           bilateral filter per user-activity sequence
  2 MKFusion.py                pseudo-gyroscope + 5 kernel responses + weighted fusion
  3 Multiple_Windowing.py      200-sample windows, 50 % overlap, per user-activity sequence
  4 Feature_Extraction.py      287 features per window
  5 Feature_Fusion.py          attention weights (mutual information + random forest), top 80
  6 Featyre_optimization.py    HFIA-selected subset (the 62 features the paper's run kept)
  7 Temporal_Alignment.py      standardisation + Soft-DTW to activity barycenters (gamma 1)
  8 Activity_Mapping.py        LabelEncoder (alphabetical)
  9 Activity_Classification.py XGBoost (800 trees); Soft-DTW columns are dropped before it

The fitted parts (scalers, attention weights, HFIA subset, barycenters, XGBoost) come from
the paper's own saved outputs; see build_model.py.
"""
import io
import math
import os
import pickle
import re

import numpy as np
import pandas as pd
from scipy.fft import rfft, rfftfreq
from scipy.signal import savgol_filter
from scipy.stats import kurtosis, skew
from skimage.restoration import denoise_bilateral

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "model", "har_model.pkl")

ACTIVITIES = ["Downstairs", "Jogging", "Sitting", "Standing", "Upstairs", "Walking"]  # LabelEncoder order
DEFAULTS = {"fs": 20.0, "sigma_spatial": 5.0, "sigma_color": 0.05, "window": 200, "overlap": 0.5,
            "mkf_weights": [0.25, 0.20, 0.25, 0.15, 0.15], "gamma": 1.0}
CHANNELS = ["x", "y", "z", "magnitude", "gyro_x", "gyro_y", "gyro_z", "gyro_magnitude",
            "kernel_linear", "kernel_polynomial", "kernel_rbf", "kernel_sigmoid", "kernel_magnitude",
            "neuro_fuzzy_fusion"]
KERNELS = ["Linear", "Polynomial", "RBF", "Sigmoid", "Magnitude"]
GROUPS = ["Statistical", "Frequency", "Temporal", "Kernel"]
EPS = 1e-8
FS = 20

_ACT = {a.lower(): a for a in ACTIVITIES}


# ---------------------------------------------------------------- input (Preprocessing.py loading)
def parse_raw(text):
    """WISDM raw text exactly as Preprocessing.py reads it; other layouts
    (`timestamp,x,y,z[,activity]` or `x,y,z`, no labels) through a simple fallback."""
    first = next((ln for ln in text.splitlines() if ln.strip()), "")
    if len(first.strip().rstrip(";").split(",")) >= 6:
        df = pd.read_csv(io.StringIO(text), header=None, names=["user", "activity", "timestamp", "x", "y", "z"],
                         on_bad_lines="skip", dtype={"user": str, "activity": str})
        n0 = len(df)
        df["z"] = df["z"].astype(str).str.replace(";", "", regex=False)
        df[["x", "y", "z"]] = df[["x", "y", "z"]].apply(pd.to_numeric, errors="coerce")
        df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
        df.dropna(inplace=True)
        df["activity"] = df["activity"].astype(str).str.strip().map(lambda a: _ACT.get(a.lower(), a))
        df["user"] = df["user"].astype(str).str.strip()
        df = df.sort_values(["user", "activity", "timestamp"], kind="mergesort").reset_index(drop=True)
        return {"users": df["user"].to_numpy(object), "acts": df["activity"].to_numpy(object),
                "t": df["timestamp"].to_numpy(np.float64), "acc": df[["x", "y", "z"]].to_numpy(np.float64),
                "bad": int(n0 - len(df)), "labelled": True}
    users, acts, ts, vals, bad = [], [], [], [], 0
    for rec in re.split(r"[;\r\n]+", text):
        parts = [p for p in re.split(r"\s*[,\t]\s*", rec.strip().strip(",")) if p != ""]
        if len(parts) == 1:
            parts = rec.split()
        if not parts:
            continue
        try:
            if len(parts) in (4, 5):
                t, v = float(parts[0]), tuple(float(p) for p in parts[1:4])
                a = parts[4].strip() if len(parts) == 5 else None
            elif len(parts) == 3:
                t, v, a = math.nan, tuple(float(p) for p in parts), None
            else:
                bad += 1
                continue
        except ValueError:
            bad += 1
            continue
        if not all(math.isfinite(x) for x in v):
            bad += 1
            continue
        users.append("1")
        acts.append(None if a is None else _ACT.get(a.lower(), a))
        ts.append(t)
        vals.append(v)
    labelled = any(a is not None for a in acts)
    return {"users": np.array(users, dtype=object), "acts": np.array(acts, dtype=object) if labelled else None,
            "t": np.array(ts, np.float64), "acc": np.array(vals, np.float64).reshape(-1, 3), "bad": bad,
            "labelled": labelled}


def estimate_fs(t):
    """Sampling rate from timestamps in ns, us, ms or s; None when it can't be told."""
    t = t[np.isfinite(t)]
    d = np.diff(t)
    d = d[d > 0]
    if len(d) < 10:
        return None
    med = float(np.median(d))
    for scale in (1e9, 1e6, 1e3, 1.0):
        hz = scale / med
        if 1 <= hz <= 500:
            return round(hz, 1)
    return None


def segments(data, min_len=1):
    """The paper's sequences: one per (user, activity) group (data is sorted that way)."""
    n = len(data["acc"])
    if n == 0:
        return []
    brk = np.zeros(n, bool)
    brk[0] = True
    brk[1:] |= data["users"][1:] != data["users"][:-1]
    if data["acts"] is not None:
        brk[1:] |= data["acts"][1:] != data["acts"][:-1]
    starts = np.flatnonzero(brk)
    ends = np.append(starts[1:], n)
    return [(int(s), int(e)) for s, e in zip(starts, ends) if e - s >= min_len]


# ---------------------------------------------------------------- 1 Preprocessing.py
def bilateral_denoise(signal, sigma_color=0.05, sigma_spatial=5):
    signal = np.asarray(signal, dtype=float)
    min_val = np.min(signal)
    max_val = np.max(signal)
    if max_val - min_val < 1e-8:
        return signal.copy()
    signal_norm = (signal - min_val) / (max_val - min_val)
    filtered_norm = denoise_bilateral(signal_norm, sigma_color=sigma_color, sigma_spatial=sigma_spatial,
                                      channel_axis=None)
    return filtered_norm * (max_val - min_val) + min_val


def bilateral(acc, sigma_spatial=5.0, sigma_color=0.05):
    return np.column_stack([bilateral_denoise(acc[:, i], sigma_color, sigma_spatial) for i in range(3)])


# ---------------------------------------------------------------- 2 MKFusion.py
def safe_savgol(signal, window_length=31, polyorder=3):
    signal = np.asarray(signal, dtype=float)
    if len(signal) < 7:
        return signal.copy()
    adjusted_window = min(window_length, len(signal))
    if adjusted_window % 2 == 0:
        adjusted_window -= 1
    minimum_window = polyorder + 2
    if minimum_window % 2 == 0:
        minimum_window += 1
    adjusted_window = max(adjusted_window, minimum_window)
    if adjusted_window > len(signal):
        adjusted_window = len(signal)
        if adjusted_window % 2 == 0:
            adjusted_window -= 1
    if adjusted_window <= polyorder or adjusted_window < 3:
        return signal.copy()
    return savgol_filter(signal, window_length=adjusted_window, polyorder=polyorder)


def normalize_signal(signal):
    signal = np.asarray(signal, dtype=float)
    maximum_absolute_value = np.max(np.abs(signal))
    if maximum_absolute_value < 1e-8:
        return np.zeros_like(signal)
    return signal / maximum_absolute_value


def mkf(filtered, weights=None):
    """create_kernel_features() for one sequence -> (n, 14) array in CHANNELS order."""
    w = DEFAULTS["mkf_weights"] if weights is None else weights
    x, y, z = filtered[:, 0], filtered[:, 1], filtered[:, 2]
    magnitude = np.sqrt(x ** 2 + y ** 2 + z ** 2)                       # Preprocessing.py
    gyro_x = safe_savgol(np.gradient(x), window_length=31, polyorder=3)
    gyro_y = safe_savgol(np.gradient(y), window_length=31, polyorder=3)
    gyro_z = safe_savgol(np.gradient(z), window_length=31, polyorder=3)
    gyro_magnitude = np.sqrt(gyro_x ** 2 + gyro_y ** 2 + gyro_z ** 2)
    nx, ny, nz = normalize_signal(x), normalize_signal(y), normalize_signal(z)
    ngz, nmag = normalize_signal(gyro_z), normalize_signal(magnitude)
    kernel_linear = safe_savgol(nx, window_length=41, polyorder=3)
    kernel_polynomial = safe_savgol(ny ** 2, window_length=41, polyorder=3)
    kernel_rbf = safe_savgol(np.exp(-(nz ** 2)), window_length=41, polyorder=3)
    kernel_sigmoid = safe_savgol(np.tanh(ngz), window_length=41, polyorder=3)
    kernel_magnitude = safe_savgol(nmag, window_length=41, polyorder=3)
    neuro_fuzzy_fusion = (w[0] * kernel_linear + w[1] * kernel_polynomial + w[2] * kernel_rbf +
                          w[3] * kernel_sigmoid + w[4] * kernel_magnitude)
    return np.column_stack([x, y, z, magnitude, gyro_x, gyro_y, gyro_z, gyro_magnitude, kernel_linear,
                            kernel_polynomial, kernel_rbf, kernel_sigmoid, kernel_magnitude, neuro_fuzzy_fusion])


# ---------------------------------------------------------------- 3 Multiple_Windowing.py
def window_starts(n, L=200, S=100):
    return np.arange(0, n - L + 1, S) if n >= L else np.empty(0, int)


# ---------------------------------------------------------------- 4 Feature_Extraction.py
def safe_corr(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(a) != len(b) or len(a) < 2:
        return 0.0
    if np.std(a) < EPS or np.std(b) < EPS:
        return 0.0
    correlation = np.corrcoef(a, b)[0, 1]
    if not np.isfinite(correlation):
        return 0.0
    return float(correlation)


def safe_skew(x):
    x = np.asarray(x, dtype=float)
    if len(x) < 3 or np.std(x) < EPS:
        return 0.0
    value = skew(x, bias=False, nan_policy="omit")
    return float(value) if np.isfinite(value) else 0.0


def safe_kurtosis(x):
    x = np.asarray(x, dtype=float)
    if len(x) < 4 or np.std(x) < EPS:
        return 0.0
    value = kurtosis(x, fisher=True, bias=False, nan_policy="omit")
    return float(value) if np.isfinite(value) else 0.0


def zero_crossing_rate(x):
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return 0.0
    return float(np.sum((x[:-1] * x[1:]) < 0))


def mean_crossing_rate(x):
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return 0.0
    centered = x - np.mean(x)
    return float(np.sum((centered[:-1] * centered[1:]) < 0))


def signal_energy(x):
    x = np.asarray(x, dtype=float)
    return 0.0 if len(x) == 0 else float(np.mean(x ** 2))


def signal_entropy(x, bins=20):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0 or np.std(x) < EPS:
        return 0.0
    counts, _ = np.histogram(x, bins=bins)
    total = np.sum(counts)
    if total < EPS:
        return 0.0
    probabilities = counts / total
    probabilities = probabilities[probabilities > 0]
    return float(-np.sum(probabilities * np.log2(probabilities + EPS)))


def dominant_frequency(x, fs=20):
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return 0.0
    centered_signal = x - np.mean(x)
    fft_magnitude = np.abs(rfft(centered_signal))
    frequencies = rfftfreq(len(centered_signal), d=1 / fs)
    if len(fft_magnitude) <= 1:
        return 0.0
    return float(frequencies[np.argmax(fft_magnitude[1:]) + 1])


def spectral_energy(x):
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return 0.0
    fft_values = np.abs(rfft(x - np.mean(x)))
    return 0.0 if len(fft_values) == 0 else float(np.mean(fft_values ** 2))


def spectral_entropy(x):
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return 0.0
    power_spectrum = np.abs(rfft(x - np.mean(x))) ** 2
    total_power = np.sum(power_spectrum)
    if total_power < EPS:
        return 0.0
    normalized_power = power_spectrum / total_power
    normalized_power = normalized_power[normalized_power > 0]
    return float(-np.sum(normalized_power * np.log2(normalized_power + EPS)))


def axis_features(x, prefix, fs=FS):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        x = np.array([0.0])
    q25 = np.percentile(x, 25)
    q75 = np.percentile(x, 75)
    mean_value = np.mean(x)
    return {
        f"{prefix}_mean": float(mean_value), f"{prefix}_std": float(np.std(x)),
        f"{prefix}_min": float(np.min(x)), f"{prefix}_max": float(np.max(x)),
        f"{prefix}_range": float(np.max(x) - np.min(x)), f"{prefix}_median": float(np.median(x)),
        f"{prefix}_q25": float(q25), f"{prefix}_q75": float(q75), f"{prefix}_iqr": float(q75 - q25),
        f"{prefix}_mad": float(np.mean(np.abs(x - mean_value))), f"{prefix}_rms": float(np.sqrt(np.mean(x ** 2))),
        f"{prefix}_energy": signal_energy(x), f"{prefix}_skew": safe_skew(x), f"{prefix}_kurtosis": safe_kurtosis(x),
        f"{prefix}_zcr": zero_crossing_rate(x), f"{prefix}_mcr": mean_crossing_rate(x),
        f"{prefix}_entropy": signal_entropy(x), f"{prefix}_dom_freq": dominant_frequency(x, fs),
        f"{prefix}_spec_energy": spectral_energy(x), f"{prefix}_spec_entropy": spectral_entropy(x)}


def window_features(win, fs=FS):
    """extract_features() for one window given as (L, 14) array in CHANNELS order."""
    features = {}
    for i, column in enumerate(CHANNELS):
        features.update(axis_features(win[:, i], column, fs))
    x, y, z = win[:, 0], win[:, 1], win[:, 2]
    features["xy_corr"] = safe_corr(x, y)
    features["xz_corr"] = safe_corr(x, z)
    features["yz_corr"] = safe_corr(y, z)
    features["sma"] = float((np.sum(np.abs(x)) + np.sum(np.abs(y)) + np.sum(np.abs(z))) / len(x))
    gx, gy, gz = win[:, 4], win[:, 5], win[:, 6]
    features["gyro_xy_corr"] = safe_corr(gx, gy)
    features["gyro_xz_corr"] = safe_corr(gx, gz)
    features["gyro_yz_corr"] = safe_corr(gy, gz)
    return features


def feature_names():
    return list(window_features(np.random.default_rng(0).normal(size=(64, len(CHANNELS)))).keys())


def feature_group(name):
    """Display group, using the keyword lists of Feature_Extraction.py (kernel first)."""
    low = name.lower()
    if "kernel" in low or "neuro_fuzzy" in low:
        return 3
    if any(k in name for k in ("_dom_freq", "_spec_energy", "_spec_entropy")):
        return 1
    if any(k in name for k in ("_zcr", "_mcr", "_entropy", "sma", "_corr")):
        return 2
    return 0


def extract_features(X, fs=FS):
    F = np.array([list(window_features(w, fs).values()) for w in X], dtype=np.float64).reshape(len(X), -1)
    F[~np.isfinite(F)] = 0.0                                             # replace inf -> NaN -> fillna(0)
    return F


# ---------------------------------------------------------------- 5 Feature_Fusion.py
def aff_names(model):
    top = model["aff"]["top"]
    return [f"att_{f}" for f in top] + ["attention_fused_feature"] + list(top)


def apply_aff(F, model):
    a = model["aff"]
    X_top = F[:, a["top_idx"]]
    X_top_scaled = (X_top - a["top_mean"]) / a["top_scale"]
    weighted = X_top_scaled * a["top_weights"]
    return np.hstack([weighted, weighted.sum(1, keepdims=True), X_top])


# ---------------------------------------------------------------- 6 + 7 HFIA subset, Temporal_Alignment.py scaler
def select_and_scale(A, model):
    S = A[:, model["hfia"]["idx"]]
    return (S - model["align"]["mean"]) / model["align"]["scale"]


def soft_dtw_to_barycenters(seq, model, gamma=None):
    from tslearn.metrics import soft_dtw
    g = model["align"]["gamma"] if gamma is None else gamma
    return np.array([soft_dtw(seq, model["align"]["barycenters"][a], gamma=g) for a in ACTIVITIES])


# ---------------------------------------------------------------- whole chain
def window_tensor(chans, wins):
    if len(wins) == 0:
        return np.zeros((0, 1, len(CHANNELS)))
    idx = wins[:, :1] + np.arange(wins[0, 1] - wins[0, 0])[None, :]
    return chans[idx]


def classify(F, model):
    """Steps 5-9 on a feature matrix: AFF -> HFIA subset -> standardise -> XGBoost probabilities."""
    Z = select_and_scale(apply_aff(F, model), model)
    return model["xgb"].predict_proba(Z), Z


def load_model(path=MODEL_PATH):
    with open(path, "rb") as fh:
        return pickle.load(fh)
