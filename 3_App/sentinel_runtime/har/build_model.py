"""Build model/har_model.pkl from the paper's own saved outputs (Updated_HARS/Updated_HARS/step0X_*).

    .venv\\Scripts\\python.exe -m sentinel_runtime.har.build_model

- Step 5: attention weights and top-80 features from feature_attention_scores.csv; the scaler
  is refit on extracted_features.csv exactly like Feature_Fusion.py does.
- Step 6: the HFIA subset from selected_features.csv (the paper run's 62 features).
- Step 7: the StandardScaler of Temporal_Alignment.py (refit on hfia_optimized_features.csv)
  and the saved Soft-DTW barycenters.
- Step 9: XGBoost trained exactly as Activity_Classification.py (same data, split, params, seeds).
It then checks that the web app's port of steps 1-5/7 reproduces the paper's CSV files.
"""
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, auc, confusion_matrix, precision_recall_fscore_support,
                             roc_curve)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier

from . import pipeline as P

ROOT = os.path.dirname(os.path.dirname(P.HERE))
HARS = os.path.join(ROOT, "Updated_HARS", "Updated_HARS")
SAMPLES = os.path.join(P.HERE, "samples")
XGB = dict(objective="multi:softprob", num_class=6, n_estimators=800, learning_rate=0.03, max_depth=8,
           min_child_weight=1, gamma=0.05, subsample=0.9, colsample_bytree=0.9, reg_alpha=0.01, reg_lambda=1.0,
           eval_metric="mlogloss", tree_method="hist", n_jobs=-1)
META = ["window_id", "user", "activity", "activity_label", "window_start", "window_end"]


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def csv(*parts):
    return pd.read_csv(os.path.join(HARS, *parts))


def clean(df):
    return df.replace([np.inf, -np.inf], np.nan).fillna(0)


def scaler(X):
    s = StandardScaler().fit(X)
    return s.mean_, s.scale_


def evaluate(clf, X, y):
    proba = clf.predict_proba(X)
    pred = proba.argmax(1)
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=range(6), zero_division=0)
    roc = []
    for c in range(6):
        fpr, tpr, _ = roc_curve(y == c, proba[:, c])
        keep = np.unique(np.linspace(0, len(fpr) - 1, min(60, len(fpr))).astype(int))
        roc.append({"auc": round(float(auc(fpr, tpr)), 4), "fpr": fpr[keep].round(4).tolist(), "tpr": tpr[keep].round(4).tolist()})
    return {"accuracy": round(float(accuracy_score(y, pred)), 4),
            "per_class": [{"activity": a, "precision": round(float(p[i]), 4), "recall": round(float(r[i]), 4),
                           "f1": round(float(f[i]), 4), "support": int(s[i])} for i, a in enumerate(P.ACTIVITIES)],
            "macro": {"precision": round(float(p.mean()), 4), "recall": round(float(r.mean()), 4), "f1": round(float(f.mean()), 4)},
            "confusion": confusion_matrix(y, pred, labels=range(6)).tolist(), "roc": roc}


def verify(model, ext):
    """Run the app's steps 1-4 on the raw WISDM file and compare with the paper's step-4 CSV."""
    with open(os.path.join(HARS, "WISDM_dataset_raw.txt"), encoding="utf-8", errors="ignore") as fh:
        data = P.parse_raw(fh.read())
    rows, keys = [], []
    for a, b in P.segments(data):
        if b - a < 200:
            continue
        ch = P.mkf(P.bilateral(data["acc"][a:b]))
        for st in P.window_starts(b - a):
            rows.append(ch[st:st + 200])
            keys.append((str(data["users"][a]), data["acts"][a], int(st)))
    F = P.extract_features(np.array(rows))
    ref = ext.copy()
    ref["key"] = list(zip(ref["user"].astype(str), ref["activity"].astype(str), ref["window_start"].astype(int)))
    pos = {k: i for i, k in enumerate(keys)}
    common = [(i, pos[k]) for i, k in enumerate(ref["key"]) if k in pos]
    names = P.feature_names()
    R = clean(ref[names]).to_numpy()[[c[0] for c in common]]
    M = F[[c[1] for c in common]]
    rel = np.abs(M - R) / (np.abs(R) + 1e-6)
    close = np.isclose(M, R, rtol=1e-4, atol=1e-6)
    return {"paper_windows": int(len(ref)), "app_windows": int(len(F)), "matched_windows": int(len(common)),
            "values_identical_pct": round(float(close.mean() * 100), 3),
            "median_relative_diff": float(np.median(rel)), "data": data}


def write_samples(data, test_users):
    os.makedirs(SAMPLES, exist_ok=True)
    for f in os.listdir(SAMPLES):
        os.remove(os.path.join(SAMPLES, f))
    u, a, t, acc = data["users"], data["acts"], data["t"], data["acc"]
    order = ["Walking", "Jogging", "Upstairs", "Downstairs", "Sitting", "Standing"]

    def pick(user):
        sel = []
        for act in order:
            sel.extend(np.flatnonzero((u == user) & (a == act))[:1200].tolist())   # up to 60 s each
        return sel
    for user in test_users[:2]:
        sel = pick(user)
        with open(os.path.join(SAMPLES, f"wisdm_user{user}_6activities.txt"), "w") as fh:
            fh.write("".join(f"{u[i]},{a[i]},{int(t[i])},{acc[i, 0]:.6g},{acc[i, 1]:.6g},{acc[i, 2]:.6g};\n" for i in sel))
    sel = pick(test_users[0])
    with open(os.path.join(SAMPLES, f"unlabelled_user{test_users[0]}.txt"), "w") as fh:
        fh.write("".join(f"{int(t[i])},{acc[i, 0]:.6g},{acc[i, 1]:.6g},{acc[i, 2]:.6g}\n" for i in sel))


def main():
    t0 = time.time()
    names = P.feature_names()
    log("step 4: paper features (extracted_features.csv)")
    ext = csv("step04_feature_extraction_output", "extracted_features.csv")
    assert [c for c in ext.columns if c not in META] == names, "feature order differs from Feature_Extraction.py"
    X_all = clean(ext[names])

    log("step 5: attention scores (feature_attention_scores.csv)")
    sc = csv("step05_feature_fusion_output", "feature_attention_scores.csv")
    top = sc["feature"].head(80).tolist()
    w = sc["attention_weight"].head(80).to_numpy(float)
    full_mean, full_scale = scaler(X_all)
    top_mean, top_scale = scaler(X_all[top])
    model = {"params": dict(P.DEFAULTS), "aff": {
        "top": top, "top_idx": np.array([names.index(f) for f in top]), "top_weights": w / (w.sum() + P.EPS),
        "top_mean": top_mean, "top_scale": top_scale, "full_mean": full_mean, "full_scale": full_scale,
        "scores": sc[["feature", "mutual_info_score", "random_forest_score", "attention_weight"]].round(6).to_dict("records")}}

    log("step 6: HFIA subset (selected_features.csv)")
    selected = csv("step06_hfia_feature_optimization_output", "selected_features.csv")["feature"].tolist()
    anames = P.aff_names(model)
    model["hfia"] = {"selected": selected, "idx": np.array([anames.index(f) for f in selected]), "n_total": len(anames),
                     "settings": {"population": 40, "generations": 15, "elite": 8, "mutation_rate": 0.10,
                                  "early_stop": 5, "penalty": 0.02, "fitness_model": "RandomForest(150)"}}
    fused = csv("step05_feature_fusion_output", "attention_fused_features.csv")
    fcols = [c for c in fused.columns if c not in META]
    assert fcols == anames, "AFF column order differs from Feature_Fusion.py"
    Xh = StandardScaler().fit_transform(clean(fused[fcols]).values)
    yh = fused["activity_label"].values
    Xtr, Xte, Ytr, Yte = train_test_split(Xh, yh, test_size=0.2, stratify=yh, random_state=42)
    idx = model["hfia"]["idx"]
    rf = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1).fit(Xtr[:, idx], Ytr)
    acc = accuracy_score(Yte, rf.predict(Xte[:, idx]))
    model["hfia"].update(acc=round(float(acc), 4), fitness=round(float(acc - 0.02 * len(idx) / len(anames)), 4))

    log("step 7: Temporal_Alignment scaler + barycenters")
    hf = csv("step06_hfia_feature_optimization_output", "hfia_optimized_features.csv")
    assert [c for c in hf.columns if c not in META] == selected
    a_mean, a_scale = scaler(clean(hf[selected]))
    bary = {a: np.load(os.path.join(HARS, "step07_temporal_alignment_output", f"barycenter_{a}.npy")) for a in P.ACTIVITIES}
    model["align"] = {"mean": a_mean, "scale": a_scale, "barycenters": bary, "gamma": 1.0}

    log("steps 8-9: label mapping + XGBoost exactly as Activity_Classification.py")
    df = csv("step07_temporal_alignment_output", "soft_dtw_aligned_features.csv")
    df["activity_label"] = LabelEncoder().fit_transform(df["activity"].astype(str))
    drop = [c for c in META + ["aligned_position", "aligned_position_norm", "sequence_length",
                               "soft_dtw_distance_to_activity_barycenter"] if c in df.columns]
    X = clean(df.drop(columns=drop))
    assert list(X.columns) == selected
    y = df["activity_label"].astype(int).to_numpy()
    groups = df["user"].astype(str).to_numpy()
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(X, y, groups=groups))
    clf = XGBClassifier(**XGB, random_state=42).fit(X.iloc[tr], y[tr])
    test = evaluate(clf, X.iloc[te], y[te])
    log(f"  test accuracy on unseen users: {test['accuracy']:.4f}")
    folds = []
    for seed in range(5):
        a, b = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42 + seed).split(X, y, groups=groups))
        m = XGBClassifier(**XGB, random_state=42 + seed).fit(X.iloc[a], y[a])
        folds.append(round(float(accuracy_score(y[b], m.predict(X.iloc[b]))), 4))
        log(f"  validation {seed + 1}/5: {folds[-1]:.4f}")
    imp = clf.feature_importances_
    model["xgb"] = clf
    model["feature_names"] = selected
    test_users = sorted(set(groups[te]), key=lambda s: int(s) if s.isdigit() else s)
    train_users = sorted(set(groups[tr]), key=lambda s: int(s) if s.isdigit() else s)

    log("verifying the app's steps 1-4 against the paper's CSV")
    ver = verify(model, ext)
    data = ver.pop("data")
    ar = clean(ext[names]).to_numpy()[:200]
    ver["aff_max_abs_diff"] = float(np.abs(P.apply_aff(ar, model) - clean(fused[fcols]).to_numpy()[:200]).max())
    log(f"  {ver}")
    model["metrics"] = {
        "test": test, "val_folds": folds, "val_mean": round(float(np.mean(folds)), 4),
        "train_users": train_users, "test_users": test_users,
        "n_windows": {"train": int(len(tr)), "test": int(len(te))},
        "class_windows": [int((y == c).sum()) for c in range(6)],
        "importance": [{"feature": selected[i], "value": round(float(imp[i]), 4)} for i in np.argsort(-imp)[:20]],
        "n_features": {"extracted": len(names), "after_aff": len(anames), "after_hfia": len(selected), "final": len(selected)},
        "paper": {"test_accuracy": 0.8666, "val_accuracy": 0.8864, "saved_run_test": 0.8739},
        "verification": ver, "trained_at": time.strftime("%Y-%m-%d %H:%M"), "train_seconds": round(time.time() - t0),
        "device": "cpu", "xgb_params": {k: v for k, v in XGB.items() if k not in ("n_jobs",)}}
    os.makedirs(os.path.dirname(P.MODEL_PATH), exist_ok=True)
    with open(P.MODEL_PATH, "wb") as fh:
        pickle.dump(model, fh)
    write_samples(data, test_users)
    log(f"saved {P.MODEL_PATH}; test {test['accuracy']:.4f}, validation mean {np.mean(folds):.4f}")


if __name__ == "__main__":
    sys.exit(main())
