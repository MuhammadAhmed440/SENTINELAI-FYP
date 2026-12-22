"""
SENTINELAI -- analysis of the final Block 1 + Block 2 run
==========================================================
Reads deliverables/final_eval_raw/<clip>.npz (written by final_eval_block1_2.py
on Ahmed's laptop) and computes every number used in the Block 1 and Block 2
reports. Pure arithmetic on stored results -- no video decoding, no GPU -- so
it runs in a few minutes anywhere, and anyone can re-run it to check a number.

Conventions (fixed BEFORE looking at the results):
  * Matching: detections vs ground-truth boxes, one-to-one, COCO-style
    (detections in descending confidence, each takes the best still-unmatched
    ground-truth box if IoU >= threshold). IoU 0.5 is the primary threshold
    (the standard for "correctly localised"); 0.3 is also reported.
  * Confidence: 0.40 is the deployed threshold; 0.25 and 0.55 are reported to
    show the recall/precision trade-off.
  * Block 1 forwarding: a frame is forwarded when its motion-pixel ratio is
    > 0.001 (PreDetector.min_motion_ratio); "+SN30" adds the periodic safety
    net (frame_idx % 30 == 0), exactly as PreDetector implements it.
  * Warm-up: every metric that depends on Block 1 skips the first 150 frames
    of each clip, for every setting alike, so MOG2 is not judged while its
    background model is still forming (audit finding 10). Block 2's standalone
    accuracy uses every frame (YOLO has no warm-up).
  * Tracking gaps: for each ground-truth actor, the longest run of consecutive
    frames in which the actor is present but NOT detected by the full pipeline
    (not forwarded by Block 1, or forwarded but missed by Block 2). The run
    resets when the actor leaves the frame. Reported against 30 and 70 frames,
    the usual range of DeepSORT's max_age (frames a track survives unmatched).
  * Multi-person: an actor instance is "multi" when 2+ actors are annotated in
    that frame. Size: box height as a fraction of frame height.

Usage:
    python deliverables/final_analysis_block1_2.py
"""
import argparse
import glob
import json
import os
import time

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(SCRIPT_DIR, "final_eval_raw")
RAW_DIR_USED = RAW_DIR
OUT_JSON = os.path.join(SCRIPT_DIR, "final_eval_summary.json")

CONFS = [0.25, 0.40, 0.55]
IOUS = [0.3, 0.5]
DEPLOYED_CONF = 0.40
PRIMARY_IOU = 0.5
WARMUP = 150
MIN_RATIO = 0.001
SN_K = 30
SN_KS_EXTRA = [15, 60]
GAP_LIMITS = [30, 70]
SIZE_BANDS = [("<5%", 0.0, 0.05), ("5-10%", 0.05, 0.10), ("10-20%", 0.10, 0.20), (">=20%", 0.20, 99.0)]
ROC_4CLIPS = ["1_065_0", "1_066_1", "2_064_1", "1_049_0"]
ORIGINAL_BUGGY_ROC = {"FrameDiff": 0.8430, "MOG2_clean": 0.7306}
CI = CONFS.index(DEPLOYED_CONF)
II = IOUS.index(PRIMARY_IOU)


# --------------------------------------------------------------------------- helpers
def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = np.clip(a[:, 2] - a[:, 0], 0, None) * np.clip(a[:, 3] - a[:, 1], 0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    union = area_a[:, None] + area_b[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(union > 0, inter / union, 0.0)
    return out.astype(np.float32)


def greedy_match(iou, n_sel, thr):
    """COCO-style: detections 0..n_sel-1 are already in descending confidence."""
    G = iou.shape[1]
    hit = np.zeros(G, bool)
    tp = 0
    for d in range(n_sel):
        if G == 0:
            break
        row = np.where(hit, -1.0, iou[d])
        g = int(row.argmax())
        if row[g] >= thr:
            hit[g] = True
            tp += 1
    return hit, tp


def match_variant(gt_frame, gt_box, det_frame, det_box, det_conf, frames_eval):
    """Per ground-truth instance hit flags [n_gt, len(CONFS), len(IOUS)], and per
    evaluated frame: detections [n_frames, len(CONFS)] and true positives
    [n_frames, len(CONFS), len(IOUS)]. frames_eval: bool mask of frames the
    variant actually ran on."""
    n_frames = len(frames_eval)
    hits = np.zeros((len(gt_frame), len(CONFS), len(IOUS)), bool)
    ndet = np.zeros((n_frames, len(CONFS)), np.int32)
    ntp = np.zeros((n_frames, len(CONFS), len(IOUS)), np.int32)
    keep = det_conf >= min(CONFS)
    det_frame, det_box, det_conf = det_frame[keep], det_box[keep], det_conf[keep]
    order = np.lexsort((-det_conf, det_frame))
    det_frame, det_box, det_conf = det_frame[order], det_box[order], det_conf[order]
    frames = np.union1d(np.unique(gt_frame), np.unique(det_frame))
    frames = frames[frames_eval[frames]] if len(frames) else frames
    g_lo = np.searchsorted(gt_frame, frames, "left")
    g_hi = np.searchsorted(gt_frame, frames, "right")
    d_lo = np.searchsorted(det_frame, frames, "left")
    d_hi = np.searchsorted(det_frame, frames, "right")
    for f, gl, gh, dl, dh in zip(frames.tolist(), g_lo.tolist(), g_hi.tolist(), d_lo.tolist(), d_hi.tolist()):
        conf = det_conf[dl:dh]
        for ci, c in enumerate(CONFS):
            ndet[f, ci] = int((conf >= c).sum())
        if gh == gl or dh == dl:
            continue
        iou = iou_matrix(det_box[dl:dh], gt_box[gl:gh])
        for ci, c in enumerate(CONFS):
            n_sel = int((conf >= c).sum())
            for ii, t in enumerate(IOUS):
                hit, tp = greedy_match(iou, n_sel, t)
                hits[gl:gh, ci, ii] = hit
                ntp[f, ci, ii] = tp
    return hits, ndet, ntp


def longest_run(b):
    if len(b) == 0 or not b.any():
        return 0
    d = np.diff(np.concatenate(([0], b.astype(np.int8), [0])))
    return int((np.nonzero(d == -1)[0] - np.nonzero(d == 1)[0]).max())


def actor_gaps(gt_actor, gt_frame, success):
    """Per actor: (max consecutive present-but-undetected run, ever detected,
    frames present). Runs reset when the actor is absent."""
    out = []
    order = np.lexsort((gt_frame, gt_actor))
    a, f, s = gt_actor[order], gt_frame[order], success[order]
    bounds = np.nonzero(np.diff(a))[0] + 1
    for seg_a, seg_f, seg_s in zip(np.split(a, bounds), np.split(f, bounds), np.split(s, bounds)):
        if len(seg_f) == 0:
            continue
        breaks = np.nonzero(np.diff(seg_f) != 1)[0] + 1
        mg = max(longest_run(~part) for part in np.split(seg_s, breaks))
        out.append((mg, bool(seg_s.any()), len(seg_f)))
    return out


def auc_roc(scores, labels):
    from scipy.stats import rankdata
    labels = labels.astype(bool)
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = rankdata(scores)
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(scores, labels):
    labels = labels.astype(bool)
    P = int(labels.sum())
    if P == 0:
        return None
    order = np.argsort(-scores, kind="stable")
    s, l = scores[order], labels[order]
    distinct = np.nonzero(np.diff(s))[0]
    idx = np.concatenate((distinct, [len(s) - 1]))
    tps = np.cumsum(l)[idx]
    fps = (idx + 1) - tps
    precision = tps / (tps + fps)
    recall = tps / P
    return float(np.sum(np.diff(np.concatenate(([0.0], recall))) * precision))


def rate(num, den):
    return None if den == 0 else round(float(num) / float(den), 4)


def prf(tp, n_gt, n_det):
    r = rate(tp, n_gt)
    p = rate(tp, n_det)
    f1 = None if (r is None or p is None or r + p == 0) else round(2 * r * p / (r + p), 4)
    return {"recall": r, "precision": p, "f1": f1, "tp": int(tp), "n_gt": int(n_gt), "n_det": int(n_det)}


# --------------------------------------------------------------------------- per clip
def block1_settings(d, meta):
    n = meta["n_read"]
    n640 = meta["work640"][0] * meta["work640"][1]
    n1280 = meta["work1280"][0] * meta["work1280"][1]
    idx = np.arange(n)
    raw = {"ALL": np.ones(n, bool)}
    for i, t in enumerate(meta["fd640_thresholds"]):
        raw[f"FD640@{t}"] = d["fd640_count"][:, i] / n640 > MIN_RATIO
    for i, t in enumerate(meta["fd1280_thresholds"]):
        raw[f"FD1280@{t}"] = d["fd1280_count"][:, i] / n1280 > MIN_RATIO
    raw["MOG2@25"] = d["mog_count"] / n640 > MIN_RATIO
    fwd = dict(raw)
    for name, arr in raw.items():
        if name != "ALL":
            fwd[name + "+SN30"] = arr | (idx % SN_K == 0)
    for k in SN_KS_EXTRA:
        fwd[f"FD640@25+SN{k}"] = raw["FD640@25"] | (idx % k == 0)
    return fwd


class Acc:
    """Sums over clips."""
    def __init__(self):
        self.d = {}

    def add(self, key, val):
        self.d[key] = self.d.get(key, 0) + val

    def get(self, key):
        return self.d.get(key, 0)


def analyze(raw_dir):
    files = sorted(glob.glob(os.path.join(raw_dir, "*.npz")))
    files = [f for f in files if not f.endswith(".tmp.npz")]
    acc = Acc()
    gaps = {}
    per_clip = {}
    roc4 = {"FrameDiff": [], "MOG2_clean": [], "labels": []}
    rocfull = {"FrameDiff": [], "MOG2_clean": [], "labels": []}
    metas = []
    setting_names = None
    t0 = time.time()

    for fi, path in enumerate(files, 1):
        with np.load(path) as z:
            d = {k: z[k] for k in z.files}
        meta = json.loads(str(d["meta"]))
        metas.append(meta)
        clip = meta["clip"]
        n = meta["n_read"]
        H = meta["video_h"]
        gt_frame, gt_actor = d["gt_frame"].astype(np.int64), d["gt_actor"].astype(np.int64)
        gt_box = d["gt_box"].astype(np.float32)
        labels = d["labels"].astype(bool)
        cov = d["gt_cov"].astype(np.float32)

        # ---- buckets per ground-truth instance
        per_frame_n = np.bincount(gt_frame, minlength=n) if len(gt_frame) else np.zeros(n, int)
        multi = per_frame_n[gt_frame] >= 2 if len(gt_frame) else np.zeros(0, bool)
        anom = labels[gt_frame] if len(gt_frame) else np.zeros(0, bool)
        hfrac = (gt_box[:, 3] - gt_box[:, 1]) / float(H)
        post = gt_frame >= WARMUP
        buckets = {"overall": np.ones(len(gt_frame), bool), "single": ~multi, "multi": multi,
                   "anomalous": anom}
        for name, lo, hi in SIZE_BANDS:
            buckets["size" + name] = (hfrac >= lo) & (hfrac < hi)

        # ---- frame masks
        fidx = np.arange(n)
        frame_post = fidx >= WARMUP
        frame_multi = per_frame_n >= 2
        frame_single = per_frame_n == 1
        frame_anom = labels

        # ---- Block 2 matching
        all_frames = np.ones(n, bool)
        sub_frames = fidx % meta["subsample_every"] == 0
        match = {}
        for v in meta["variants_every_frame"] + meta["variants_subsampled"]:
            fe = all_frames if v in meta["variants_every_frame"] else sub_frames
            match[v] = (match_variant(gt_frame, gt_box, d[f"det_{v}_frame"].astype(np.int64),
                                      d[f"det_{v}_box"].astype(np.float32),
                                      d[f"det_{v}_conf"].astype(np.float32), fe), fe)

        # Block 2 standalone: primary variant on every frame
        for v, ((hits, ndet, ntp), fe) in match.items():
            g_in = fe[gt_frame] if len(gt_frame) else np.zeros(0, bool)
            tag = "all" if v in meta["variants_every_frame"] else "sub"
            for ci in range(len(CONFS)):
                for ii in range(len(IOUS)):
                    for bname, bmask in buckets.items():
                        m = bmask & g_in
                        acc.add(("b2", v, tag, ci, ii, bname, "tp"), int(hits[m, ci, ii].sum()))
                        acc.add(("b2", v, tag, ci, ii, bname, "gt"), int(m.sum()))
                    for fname, fmask in (("overall", fe), ("single", fe & frame_single),
                                         ("multi", fe & frame_multi), ("anomalous", fe & frame_anom)):
                        acc.add(("b2", v, tag, ci, ii, fname, "det"), int(ndet[fmask, ci].sum()))
                        acc.add(("b2", v, tag, ci, ii, fname, "dtp"), int(ntp[fmask, ci, ii].sum()))
            # the every-frame variant is also scored on the subsample, for the n/s/l comparison
            if v in meta["variants_every_frame"]:
                g_sub = sub_frames[gt_frame] if len(gt_frame) else np.zeros(0, bool)
                for ci in range(len(CONFS)):
                    for ii in range(len(IOUS)):
                        for bname, bmask in buckets.items():
                            m = bmask & g_sub
                            acc.add(("b2", v, "sub", ci, ii, bname, "tp"), int(hits[m, ci, ii].sum()))
                            acc.add(("b2", v, "sub", ci, ii, bname, "gt"), int(m.sum()))
                        for fname, fmask in (("overall", sub_frames), ("single", sub_frames & frame_single),
                                             ("multi", sub_frames & frame_multi),
                                             ("anomalous", sub_frames & frame_anom)):
                            acc.add(("b2", v, "sub", ci, ii, fname, "det"), int(ndet[fmask, ci].sum()))
                            acc.add(("b2", v, "sub", ci, ii, fname, "dtp"), int(ntp[fmask, ci, ii].sum()))

        # ---- Block 1: mask coverage (post warm-up; frame 0 has no FrameDiff mask)
        for si, sname in enumerate(meta["coverage_settings"]):
            for bname, bmask in buckets.items():
                m = bmask & post
                acc.add(("mask", sname, bname, "gt"), int(m.sum()))
                acc.add(("mask", sname, bname, "lenient"), int((cov[m, si] > 0).sum()))
                acc.add(("mask", sname, bname, "strict"), int((cov[m, si] >= 0.05).sum()))

        # ---- End-to-end (Block 1 forwarding x Block 2 detection), post warm-up
        fwd = block1_settings(d, meta)
        if setting_names is None:
            setting_names = list(fwd.keys())
        v0 = meta["variants_every_frame"][0]
        (hits0, ndet0, ntp0), _ = match[v0]
        acc.add(("frames", "post"), int(frame_post.sum()))
        acc.add(("frames", "total"), int(n))
        for sname, f_arr in fwd.items():
            fwd_post = f_arr & frame_post
            acc.add(("e2e", sname, "frames_fwd"), int(fwd_post.sum()))
            g_fwd = f_arr[gt_frame] if len(gt_frame) else np.zeros(0, bool)
            for ii in range(len(IOUS)):
                success = hits0[:, CI, ii] & g_fwd
                for bname, bmask in buckets.items():
                    m = bmask & post
                    acc.add(("e2e", sname, ii, bname, "gt"), int(m.sum()))
                    acc.add(("e2e", sname, ii, bname, "hit"), int(success[m].sum()))
                    acc.add(("e2e", sname, ii, bname, "not_fwd"), int((~g_fwd[m]).sum()))
                acc.add(("e2e", sname, ii, "det"), int(ndet0[fwd_post, CI].sum()))
                acc.add(("e2e", sname, ii, "dtp"), int(ntp0[fwd_post, CI, ii].sum()))
                if len(gt_frame):
                    res = actor_gaps(gt_actor[post], gt_frame[post], success[post])
                    gaps.setdefault((sname, ii), []).extend(res)

        # ---- ROC material (motion signal vs anomaly label)
        n640 = meta["work640"][0] * meta["work640"][1]
        i25 = meta["fd640_thresholds"].index(25)
        fd_ratio = d["fd640_count"][:, i25] / n640
        mog_ratio = d["mog_count"] / n640
        n_lab = min(n, meta["n_labels"])
        if clip in ROC_4CLIPS:
            sl = slice(1, n_lab)
            roc4["FrameDiff"].append(fd_ratio[sl]); roc4["MOG2_clean"].append(mog_ratio[sl])
            roc4["labels"].append(labels[sl])
        sl = slice(WARMUP, n_lab)
        rocfull["FrameDiff"].append(fd_ratio[sl]); rocfull["MOG2_clean"].append(mog_ratio[sl])
        rocfull["labels"].append(labels[sl])

        per_clip[clip] = {
            "n_frames": n, "n_gt": int(len(gt_frame)), "fps": meta["fps"], "elapsed_sec": meta["elapsed_sec"],
            "fwd_frac_FD640@25+SN30": rate((fwd["FD640@25+SN30"] & frame_post).sum(), frame_post.sum()),
            "b2_recall_s": rate(hits0[:, CI, II].sum(), len(gt_frame)),
            "e2e_recall_FD640@25+SN30": rate((hits0[:, CI, II] & fwd["FD640@25+SN30"][gt_frame])[post].sum()
                                              if len(gt_frame) else 0, post.sum()),
        }
        if fi % 25 == 0 or fi == len(files):
            print(f"  analysed {fi}/{len(files)} clips ({time.time() - t0:.0f}s)", flush=True)

    return acc, gaps, per_clip, roc4, rocfull, metas, setting_names


# --------------------------------------------------------------------------- summary
def summarise(acc, gaps, per_clip, roc4, rocfull, metas, setting_names):
    S = {"conventions": {"confs": CONFS, "ious": IOUS, "deployed_conf": DEPLOYED_CONF,
                         "primary_iou": PRIMARY_IOU, "warmup_frames": WARMUP, "min_motion_ratio": MIN_RATIO,
                         "safety_net_k": SN_K, "gap_limits": GAP_LIMITS,
                         "size_bands": [b[0] for b in SIZE_BANDS]}}
    # dataset accounting
    envs = {json.dumps(m.get("environment", {}), sort_keys=True) for m in metas}
    S["dataset"] = {
        "clips": len(metas),
        "errored_clips": sorted(os.path.basename(p)[:-len(".error.txt")]
                                for p in glob.glob(os.path.join(RAW_DIR_USED, "*.error.txt"))),
        "frames_read": int(sum(m["n_read"] for m in metas)),
        "labels_total": int(sum(m["n_labels"] for m in metas)),
        "gt_instances_in_pkl": int(sum(m["n_gt_total"] for m in metas)),
        "gt_instances_beyond_video_end": int(sum(m["n_gt_beyond_video"] for m in metas)),
        "gt_instances_beyond_video_end_anomalous": int(sum(m["n_gt_beyond_video_anomalous"] for m in metas)),
        "truncated_clips": sorted(m["clip"] for m in metas if m["n_read"] < m["n_labels"] - 100),
        "rescaled_annotation_clips": sorted(m["clip"] for m in metas if abs(m["gt_scale"] - 1.0) > 1e-6),
        "any_max_frames_truncation": any(m.get("truncated_by_max_frames") for m in metas),
        "run_elapsed_hours": round(sum(m["elapsed_sec"] for m in metas) / 3600, 2),
        "run_fps": round(sum(m["n_read"] for m in metas) / max(sum(m["elapsed_sec"] for m in metas), 1e-9), 1),
        "environments": [json.loads(e) for e in envs],
    }

    variants = sorted({v for m in metas for v in m["variants_every_frame"] + m["variants_subsampled"]},
                      key=lambda v: "nsmlx".index(v))
    v0 = metas[0]["variants_every_frame"][0]
    buckets = ["overall", "single", "multi", "anomalous"] + ["size" + b[0] for b in SIZE_BANDS]
    frame_buckets = ["overall", "single", "multi", "anomalous"]

    def b2(v, tag, ci, ii, bname):
        tp, gt = acc.get(("b2", v, tag, ci, ii, bname, "tp")), acc.get(("b2", v, tag, ci, ii, bname, "gt"))
        if bname in frame_buckets:
            det, dtp = acc.get(("b2", v, tag, ci, ii, bname, "det")), acc.get(("b2", v, tag, ci, ii, bname, "dtp"))
            return prf(tp, gt, det) | {"fp": int(det - dtp)}
        return {"recall": rate(tp, gt), "tp": int(tp), "n_gt": int(gt)}

    S["block2_standalone"] = {
        "variant": v0,
        "by_conf_iou": {f"conf{c}_iou{t}": {b: b2(v0, "all", ci, ii, b) for b in buckets}
                        for ci, c in enumerate(CONFS) for ii, t in enumerate(IOUS)},
    }
    S["block2_variant_comparison_subsample"] = {
        v: {f"conf{c}_iou{t}": {b: b2(v, "sub", ci, ii, b) for b in buckets}
            for ci, c in enumerate(CONFS) for ii, t in enumerate(IOUS)}
        for v in variants
    }

    S["block1_mask_recall_post_warmup"] = {
        sname: {b: {"lenient": rate(acc.get(("mask", sname, b, "lenient")), acc.get(("mask", sname, b, "gt"))),
                    "strict_5pct": rate(acc.get(("mask", sname, b, "strict")), acc.get(("mask", sname, b, "gt"))),
                    "n_gt": int(acc.get(("mask", sname, b, "gt")))}
                for b in buckets}
        for sname in metas[0]["coverage_settings"]
    }

    post_frames = acc.get(("frames", "post"))
    e2e = {}
    for sname in setting_names:
        row = {"frames_forwarded_frac": rate(acc.get(("e2e", sname, "frames_fwd")), post_frames)}
        for ii, t in enumerate(IOUS):
            r = {}
            for b in buckets:
                gt = acc.get(("e2e", sname, ii, b, "gt"))
                r[b] = {"recall": rate(acc.get(("e2e", sname, ii, b, "hit")), gt),
                        "lost_in_block1": rate(acc.get(("e2e", sname, ii, b, "not_fwd")), gt),
                        "n_gt": int(gt)}
            r["overall"]["missed_by_block2_after_forwarding"] = (
                None if r["overall"]["recall"] is None else
                round(1 - r["overall"]["recall"] - r["overall"]["lost_in_block1"], 4))
            det, dtp = acc.get(("e2e", sname, ii, "det")), acc.get(("e2e", sname, ii, "dtp"))
            r["precision"] = rate(dtp, det)
            g = gaps.get((sname, ii), [])
            if g:
                mg = np.array([x[0] for x in g])
                ever = np.array([x[1] for x in g])
                r["actors"] = {"n_actor_tracks": len(g),
                               "ever_detected": rate(ever.sum(), len(g)),
                               "max_gap_median": float(np.median(mg)),
                               "max_gap_p90": float(np.percentile(mg, 90)),
                               "max_gap_max": int(mg.max())}
                for L in GAP_LIMITS:
                    r["actors"][f"tracks_with_gap_over_{L}"] = rate((mg > L).sum(), len(g))
            row[f"iou{t}"] = r
        e2e[sname] = row
    S["end_to_end_post_warmup"] = {"detector": v0, "conf": DEPLOYED_CONF, "settings": e2e}

    def roc_block(src):
        lab = np.concatenate(src["labels"]) if src["labels"] else np.zeros(0, bool)
        out = {"n_frames": int(len(lab)), "n_anomalous": int(lab.sum()),
               "base_rate": rate(lab.sum(), len(lab))}
        for a in ("FrameDiff", "MOG2_clean"):
            sc = np.concatenate(src[a]) if src[a] else np.zeros(0)
            out[a] = {"auc_roc": auc_roc(sc, lab), "average_precision": average_precision(sc, lab)}
        return out
    S["motion_vs_anomaly_roc"] = {
        "note": "Block 1 is not an anomaly detector; this only measures how much the raw motion "
                "signal correlates with CHAD's anomaly labels. Not comparable to published "
                "anomaly-detection baselines (different task, no train/test protocol).",
        "four_clip_replication_of_roc_analysis_py": roc_block(roc4) | {"original_buggy_values": ORIGINAL_BUGGY_ROC},
        "full_dataset_post_warmup": roc_block(rocfull),
    }
    S["per_clip"] = per_clip
    return S


def fmt(x, pct=True):
    if x is None:
        return "  n/a"
    return f"{100 * x:6.2f}%" if pct else f"{x}"


def print_report(S):
    d = S["dataset"]
    print("\n" + "=" * 100)
    print(f"FINAL BLOCK 1 + BLOCK 2 EVALUATION  --  {d['clips']} clips, {d['frames_read']:,} frames, "
          f"{d['run_elapsed_hours']} h at {d['run_fps']} fps")
    print("=" * 100)
    print(f"Ground-truth actor instances: {d['gt_instances_in_pkl']:,} "
          f"({d['gt_instances_beyond_video_end']:,} lie beyond the end of truncated videos "
          f"{d['truncated_clips']}, {d['gt_instances_beyond_video_end_anomalous']} of them anomalous)")
    print(f"Clips with annotation-space rescaling: {d['rescaled_annotation_clips']}")
    if d["errored_clips"]:
        print(f"!! Clips that failed and are NOT included: {d['errored_clips']}")
    if d["any_max_frames_truncation"]:
        print("!! Some clips were run with --max-frames (test mode) -- not a full-dataset result")

    b2s = S["block2_standalone"]
    print(f"\n--- Block 2 alone (yolov8{b2s['variant']}, every frame) ---")
    for key, r in b2s["by_conf_iou"].items():
        o = r["overall"]
        print(f"  {key:<16} recall {fmt(o['recall'])}  precision {fmt(o['precision'])}  F1 {fmt(o['f1'])}"
              f"  | multi-person recall {fmt(r['multi']['recall'])}  anomalous {fmt(r['anomalous']['recall'])}")
    key = f"conf{DEPLOYED_CONF}_iou{PRIMARY_IOU}"
    r = b2s["by_conf_iou"][key]
    print("  recall by actor height (fraction of frame): " +
          "  ".join(f"{b[0]}: {fmt(r['size' + b[0]]['recall'])}" for b in SIZE_BANDS))

    print(f"\n--- Variant comparison on every 5th frame ({key}) ---")
    for v, rows in S["block2_variant_comparison_subsample"].items():
        o = rows[key]
        print(f"  yolov8{v}: recall {fmt(o['overall']['recall'])}  precision {fmt(o['overall']['precision'])}  "
              f"F1 {fmt(o['overall']['f1'])}  | multi {fmt(o['multi']['recall'])}  "
              f"small(<5%) {fmt(o['size<5%']['recall'])}")

    print("\n--- Block 1 mask recall, post warm-up (lenient any-pixel / strict >=5% of box) ---")
    for sname, rows in S["block1_mask_recall_post_warmup"].items():
        o = rows["overall"]
        print(f"  {sname:<10} {fmt(o['lenient'])} / {fmt(o['strict_5pct'])}   "
              f"small(<5%) {fmt(rows['size<5%']['lenient'])}   multi {fmt(rows['multi']['lenient'])}")

    e = S["end_to_end_post_warmup"]
    print(f"\n--- End-to-end: Block 1 forwarding x yolov8{e['detector']} @conf {e['conf']}, IoU {PRIMARY_IOU} "
          f"(post warm-up) ---")
    print(f"  {'setting':<18}{'fwd frames':>11}{'recall':>9}{'lost B1':>9}{'multi':>9}{'anom':>9}"
          f"{'ever det':>10}{'gap>30':>9}{'gap>70':>9}{'max gap':>9}")
    for sname, row in e["settings"].items():
        r = row[f"iou{PRIMARY_IOU}"]
        a = r.get("actors", {})
        print(f"  {sname:<18}{fmt(row['frames_forwarded_frac']):>11}{fmt(r['overall']['recall']):>9}"
              f"{fmt(r['overall']['lost_in_block1']):>9}{fmt(r['multi']['recall']):>9}"
              f"{fmt(r['anomalous']['recall']):>9}{fmt(a.get('ever_detected')):>10}"
              f"{fmt(a.get('tracks_with_gap_over_30')):>9}{fmt(a.get('tracks_with_gap_over_70')):>9}"
              f"{a.get('max_gap_max', 'n/a'):>9}")

    m = S["motion_vs_anomaly_roc"]
    f4, ff = m["four_clip_replication_of_roc_analysis_py"], m["full_dataset_post_warmup"]
    print("\n--- Motion signal vs anomaly label (NOT comparable to anomaly-detection papers) ---")
    for a in ("FrameDiff", "MOG2_clean"):
        print(f"  {a:<11} 4-clip AUC-ROC {f4[a]['auc_roc']}  (originally reported {f4['original_buggy_values'][a]})"
              f" | full dataset AUC-ROC {ff[a]['auc_roc']}  AP {ff[a]['average_precision']} "
              f"(base rate {ff['base_rate']})")
    print("=" * 100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=RAW_DIR)
    ap.add_argument("--out", default=OUT_JSON)
    args = ap.parse_args()
    global RAW_DIR_USED
    RAW_DIR_USED = args.raw_dir
    print(f"[analysis] reading {args.raw_dir}")
    acc, gaps, per_clip, roc4, rocfull, metas, setting_names = analyze(args.raw_dir)
    if not metas:
        raise SystemExit("no results found")
    S = summarise(acc, gaps, per_clip, roc4, rocfull, metas, setting_names)
    with open(args.out, "w") as f:
        json.dump(S, f, indent=1)
    print_report(S)
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
