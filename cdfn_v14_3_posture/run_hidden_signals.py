"""Exploratory search for further fatigue information in the recordings (not a pipeline stage).

make_paper_results uses oracle: the reference levels of Fig. S4 (what would be reached with each participant's own
session trend, exoskeleton response or block means).
"""
from __future__ import annotations

import argparse
import datetime as dt
import logging
import os
import pickle
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import run_imu_check as IC

log = logging.getLogger("run_hidden_signals")
EEG_CH = ["AF3", "F7", "F3", "FC5", "T7", "P7", "O1", "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"]
HR_SENSORS = (1, 2, 3, 4, 5, 6)                    # erector spinae and left shoulder: closest to the heart
CAND = np.arange(0.70, 3.00, 0.005)                # 42-180 bpm
PROM, MIN_SHARE, AGREE = 4.0, 0.40, 0.08
HR_FEATS = ["hr", "hr_rise"]
BLINK_FEATS = ["blink_rate", "blink_dur", "blink_amp", "blink_closure"]
ORDER0 = ["task context", "+ personal session trend (oracle)", "+ personal exoskeleton response (oracle)",
          "+ session trend estimated from heart rate", "+ session trend estimated from blinks",
          "worker x cell means (ceiling)"]
TEXT = {"hr": "heart rate", "hr_rise": "heart-rate rise within the trial", "blink_rate": "blink rate",
        "blink_dur": "blink duration", "blink_amp": "blink amplitude (log)", "blink_closure": "share of time eyes closing"}


# ================================================================== heart rate from ECG crosstalk in the EMG
def _env50(x, fs, lo, hi, deriv):
    """Band-pass, rectify (of the derivative for the sharp QRS), smooth at 10 Hz, resample to ~50 Hz."""
    from scipy import signal
    hi = min(hi, 0.45 * fs)
    if hi <= 1.3 * lo or len(x) < 4 * fs:
        return None, None
    e = signal.sosfiltfilt(signal.butter(3, [lo, hi], btype="band", fs=fs, output="sos"), x)
    a = np.abs(np.gradient(e)) if deriv else np.abs(e)
    a = signal.sosfiltfilt(signal.butter(2, 10.0, fs=fs, output="sos"), a)
    step = max(int(round(fs / 50.0)), 1)
    return a[::step], fs / step


def _hsum(seg, fe):
    """Harmonic-sum spectrum (f + 0.8 x 2f + 0.6 x 3f) on the candidate heart-rate grid."""
    from scipy.signal import welch
    seg = (seg - seg.mean()) / (seg.std() + 1e-12)
    f, P = welch(seg, fs=fe, nperseg=len(seg), nfft=8192, detrend="linear")
    return np.interp(CAND, f, P) + 0.8 * np.interp(2 * CAND, f, P) + 0.6 * np.interp(3 * CAND, f, P)


def _hr_windows(v, h, fe, win):
    """Per window: (relative centre, bpm, peak prominence, same rhythm in the broadband muscle envelope)."""
    n = int(win * fe)
    out = []
    if v is None or len(v) < n:
        return out
    for a in range(0, len(v) - n + 1, max(n // 2, 1)):
        hs = _hsum(v[a:a + n], fe)
        k = int(np.argmax(hs))
        prom = float(hs[k] / (np.median(hs) + 1e-12))
        mov = False
        if h is not None and len(h) >= a + n:
            hh = _hsum(h[a:a + n], fe)
            near = np.abs(CAND - CAND[k]) <= 0.05 * CAND[k]
            mov = float(hh[near].max() / (np.median(hh) + 1e-12)) >= max(3.0, 0.6 * prom)
        out.append(((a + n / 2) / len(v), 60.0 * CAND[k], prom, mov))
    return out


def heart_rate(chans):
    """chans {sensor number: (signal, fs)} -> heart-rate features of the trial (NaN when not recoverable)."""
    res = dict(hr=np.nan, hr_rise=np.nan, hr_quality=0.0, hr_sensor=0, hr_agree=0, hr_movement=0.0)
    if not chans:
        return res
    dur = min(len(x) / fs for x, fs in chans.values())
    win = 12.0 if dur >= 36 else (8.0 if dur >= 20 else None)
    if win is None:
        return res
    cands, n_mov, n_win = [], 0, 0
    for sn, (x, fs) in chans.items():
        x = np.nan_to_num(np.asarray(x, float)[: int(dur * fs)])
        if np.std(x) == 0:
            continue
        v, fe = _env50(x, fs, 10.0, 30.0, True)
        h, _ = _env50(x, fs, 60.0, 250.0, False)
        W = _hr_windows(v, h, fe, win)
        n_win += len(W)
        n_mov += sum(w[3] for w in W)
        good = [w for w in W if w[2] >= PROM and not w[3]]
        if not W or len(good) < 3:
            continue
        med = float(np.median([w[1] for w in good]))
        cons = [w for w in good if abs(w[1] - med) <= AGREE * med]
        share = len(cons) / len(W)
        cands.append((share * float(np.median([w[2] for w in cons])), sn, cons, share, med))
    res["hr_movement"] = n_mov / n_win if n_win else 0.0
    if not cands:
        return res
    cands.sort(key=lambda c: -c[0])
    _, sn, cons, share, _ = cands[0]
    res["hr_quality"] = share
    if share < MIN_SHARE or len(cons) < 3:
        return res
    hr = float(np.median([w[1] for w in cons]))
    first = [w[1] for w in cons if w[0] < 1 / 3]
    last = [w[1] for w in cons if w[0] > 2 / 3]
    res.update(hr=hr, hr_rise=float(np.median(last) - np.median(first)) if first and last else np.nan, hr_sensor=sn,
               hr_agree=int(sum(1 for c in cands[1:] if c[3] >= 0.25 and abs(c[4] - hr) <= AGREE * hr)))
    return res


# ================================================================== blinks from the frontal EEG
def blinks(X, fs, cq=None):
    """X [T, 14] raw EEG (uV) in EEG_CH order -> blink features of the trial (NaN when AF3/AF4 are unusable)."""
    from scipy import signal
    res = dict(blink_rate=np.nan, blink_dur=np.nan, blink_amp=np.nan, blink_closure=np.nan, blink_n=0,
               blink_rejected=0, blink_sign=0)
    X = pd.DataFrame(np.asarray(X, float)).interpolate(limit_direction="both").to_numpy(float)
    if len(X) < 10 * fs or not np.isfinite(X).all():
        return res
    if cq is not None and np.isfinite(cq).any() and np.nanmean(np.nanmean(cq, 0)[[0, 13]]) < 1.5:
        return res                                                        # poor contact on AF3 / AF4
    Y = signal.sosfiltfilt(signal.butter(2, [0.5, min(15.0, 0.45 * fs)], btype="band", fs=fs, output="sos"),
                           X - X.mean(0), axis=0)
    if (np.abs(Y[:, [0, 13]]) > 1000).mean() > 0.2:
        return res                                                        # frontal channels saturated / detached
    af, occ = Y[:, [0, 13]], Y[:, [6, 7]].mean(1)
    v = af.mean(1)
    med = float(np.median(v))
    sd = 1.4826 * float(np.median(np.abs(v - med))) + 1e-9
    half = int(fs)
    best = None
    for sign in (1.0, -1.0):
        u = sign * (v - med)
        pk, pr = signal.find_peaks(u, height=max(4 * sd, 30.0), distance=max(int(0.2 * fs), 1),
                                   width=(0.05 * fs, 0.6 * fs), rel_height=0.5)
        keep, rej = [], 0
        for j, p in enumerate(pk):
            a, b = max(p - half, 0), min(p + half, len(v))
            base_af = np.median(af[a:b], 0)
            base_oc = np.median(occ[a:b])
            A = float(u[p])
            ch = sign * (af[p] - base_af)
            if A > 800 or ch.min() < 0.4 * A or abs(sign * (occ[p] - base_oc)) > 0.35 * A:
                rej += 1
                continue
            keep.append(j)
        if best is None or len(keep) > len(best[1]):
            best = (sign, keep, pk, pr, rej, u)
    sign, keep, pk, pr, rej, u = best
    dur_min = len(v) / fs / 60
    w = pr["widths"][keep] / fs if keep else np.array([])
    res.update(blink_rate=len(keep) / dur_min, blink_n=len(keep), blink_rejected=rej, blink_sign=int(sign),
               blink_dur=float(np.median(w) * 1000) if len(w) else np.nan,
               blink_amp=float(np.log10(np.median(u[pk[keep]]))) if keep else np.nan,
               blink_closure=float(w.sum() / (len(v) / fs)))
    return res


# ================================================================== stage A: per-trial extraction
def _hr_channels(path, smap):
    h = IC.trigno_header(Path(path))
    if h is None:
        return None, "not a Trigno file"
    cols, info = [], []
    for sn in h["sensors"]:
        num = IC.sensor_number(sn, smap)
        if num in HR_SENSORS and "EMG" in sn["cols"] and "EMG" in sn["fs"]:
            cols.append(sn["cols"]["EMG"])
            info.append((num, sn["fs"]["EMG"]))
    if not cols:
        return None, "no trunk / left-shoulder EMG columns"
    df = pd.read_csv(path, header=None, skiprows=IC.DATA_LINE, usecols=cols, engine="c", low_memory=False)
    out = {}
    for c, (num, fs) in zip(cols, info):
        x = pd.to_numeric(df[c], errors="coerce").dropna().to_numpy(float)
        if len(x) > 4 * fs:
            out[num] = (x, fs)
    return out, None


def _trial(args):
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    i, emg_path, eeg_path, smap = args
    r = {"i": i}
    try:
        if emg_path:
            ch, err = _hr_channels(emg_path, smap)
            if ch:
                r.update(heart_rate(ch))
                r["emg_dur"] = min(len(x) / fs for x, fs in ch.values())
            else:
                r["hr_error"] = err
    except Exception as ex:
        r["hr_error"] = f"{type(ex).__name__}: {ex}"
    try:
        if eeg_path:
            from . import run_pipeline_v7 as R7
            X, cq, fe = R7.load_eeg_cq(Path(eeg_path))
            r.update(blinks(X, fe, cq))
            r["eeg_dur"] = len(X) / fe
    except Exception as ex:
        r["blink_error"] = f"{type(ex).__name__}: {ex}"
    return r


def extract(paths, keys, out: Path, jobs):
    tdir = out / "trials"
    tdir.mkdir(parents=True, exist_ok=True)
    headers = {}
    for p in [q[1] for q in paths if q[1]]:
        h = IC.trigno_header(Path(p))
        if h:
            headers[p] = h
    smap = IC.serial_map_of(headers.values())
    todo = [(i, str(e) if e else None, str(g) if g else None, smap) for i, (g, e) in enumerate(paths)
            if (e or g) and not (tdir / f"{i:04d}.pkl").exists()]
    log.info("A extraction: %d trials to read (%d cached)", len(todo), len(keys) - len(todo))
    t0 = time.time()
    if todo:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            for n, r in enumerate(ex.map(_trial, todo, chunksize=2), 1):
                pickle.dump(r, open(tdir / f"{r['i']:04d}.pkl", "wb"))
                if n % 50 == 0 or n == len(todo):
                    el = (time.time() - t0) / 60
                    log.info("read %d/%d trials (%.0f min, ~%.0f min left)", n, len(todo), el, el / n * (len(todo) - n))
    rows = []
    for i in range(len(keys)):
        f = tdir / f"{i:04d}.pkl"
        rows.append(pickle.load(open(f, "rb")) if f.exists() else {"i": i})
    F = pd.DataFrame(rows).set_index("i").reindex(range(len(keys)))
    F.insert(0, "trial_key", keys)
    return F, smap, headers


# ================================================================== stage B: MVIC timing
def _when(text):
    for fmt in ("%m/%d/%Y %I:%M:%S %p", "%m/%d/%Y %H:%M:%S", "%d/%m/%Y %I:%M:%S %p", "%d/%m/%Y %H:%M:%S"):
        try:
            return dt.datetime.strptime(str(text).strip(), fmt)
        except ValueError:
            continue
    return None


def mvic_timing(s, paths, headers, raw_root: Path, folder: str):
    """Per participant: MVIC recording times relative to the first and last task recording (minutes)."""
    rows, files = [], {}
    for p in np.unique(s):
        pid = re.sub(r"\D", "", p).lstrip("0")
        task_t = [_when(headers[q[1]]["date"]) for q, w in zip(paths, s) if w == p and q[1] in headers]
        task_t = [x for x in task_t if x]
        mv = []
        if raw_root.exists():
            for q in raw_root.glob("*"):
                if q.is_dir() and re.sub(r"\D", "", q.name).lstrip("0") == pid:
                    for sub in [x for x in q.rglob("*") if x.is_dir() and x.name.lower() == folder.lower()]:
                        mv += sorted(sub.glob("*.csv"))
        files[p] = []
        for f in sorted(set(mv)):
            h = IC.trigno_header(f)
            when = _when(h["date"]) if h else None
            if when:
                files[p].append((f, when))
        if not task_t:
            continue
        t_first, t_last = min(task_t), max(task_t)
        rel = [((w - t_first).total_seconds() / 60, f) for f, w in files[p]]
        after = [x for x in rel if x[0] > (t_last - t_first).total_seconds() / 60 - 5]
        rows.append({"worker": p, "MVIC files": len(rel),
                     "first MVIC (min from first task)": min(r[0] for r in rel) if rel else np.nan,
                     "last MVIC (min from first task)": max(r[0] for r in rel) if rel else np.nan,
                     "session length (min)": (t_last - t_first).total_seconds() / 60,
                     "MVIC files after the tasks": len(after)})
    return pd.DataFrame(rows), files


def mvic_pre_post(files, smap):
    """Per participant with MVICs both before and after the tasks: mean log10(post / pre) of the peak 500-ms RMS envelope
    over the sensors each test is designed for (same test name before and after)."""
    from . import run_fusion_v6 as R6
    out = {}
    for p, lst in files.items():
        if len(lst) < 2:
            continue
        by_test = {}
        for f, w in lst:
            test = re.sub(r"^MVIC_|_Trial\d+$", "", f.stem)
            by_test.setdefault(test, []).append((f, w))
        vals = []
        for test, fl in by_test.items():
            fl.sort(key=lambda x: x[1])
            if len(fl) < 2 or (fl[-1][1] - fl[0][1]).total_seconds() < 30 * 60:
                continue
            pre = [R6._mvic_file(f) for f, w in fl if (w - fl[0][1]).total_seconds() < 15 * 60]
            post = [R6._mvic_file(f) for f, w in fl if (fl[-1][1] - w).total_seconds() < 15 * 60
                    and (w - fl[0][1]).total_seconds() >= 30 * 60]
            pre = [r for r in pre if "peak" in r]
            post = [r for r in post if "peak" in r]
            if not pre or not post:
                continue
            targets = R6.TEST_SENSORS.get(test, list(range(1, 11)))

            def peak_by_sensor(rs):
                v = {}
                for r in rs:
                    nums = R6.sensor_numbers(r["labels"], smap)
                    for col, n in enumerate(nums):
                        if n in targets and col < len(r["peak"]):
                            v[n] = max(v.get(n, 0.0), float(r["peak"][col]))
                return v
            a, b = peak_by_sensor(pre), peak_by_sensor(post)
            vals += [np.log10(b[n] / a[n]) for n in a if n in b and a[n] > 0 and b[n] > 0]
        if vals:
            out[p] = float(np.mean(vals))
    return out


# ================================================================== stage C helpers
def context(d):
    act = d["activity"].astype(str).to_numpy()
    acts = sorted(set(act))
    A1 = np.eye(len(acts))[[acts.index(a) for a in act]]
    e1 = (d["exo"].astype(str).to_numpy() == "with").astype(float)
    t = d["start_min"].to_numpy(float)
    rep = d["trial_key"].astype(str).str.extract(r"__t(\d+)")[0].astype(float).fillna(1).to_numpy()
    return np.c_[A1, e1, A1 * e1[:, None], (t - t.mean()) / (t.std() + 1e-9), rep - 2]


def worker_rates(r, s, t_h, ex):
    """Per participant: session trend (least-squares slope of r on time, per hour) and exoskeleton response (mean of r
    with minus without the exoskeleton). The exoskeleton blocks are done in one half of the session, so the two
    overlap; both are reported."""
    P = np.unique(s)
    R = np.full((len(P), 2), np.nan)
    for k, p in enumerate(P):
        i = np.where((s == p) & np.isfinite(r))[0]
        if len(i) >= 6 and np.ptp(t_h[i]) > 0:
            R[k, 0] = np.polyfit(t_h[i], r[i], 1)[0]
        a, b = i[ex[i] == 1], i[ex[i] == 0]
        if len(a) >= 3 and len(b) >= 3:
            R[k, 1] = r[a].mean() - r[b].mean()
    return P, R


def oracle(y, s, cell, pop, t_h, ex, kind):
    """Context + a personal term estimated from the participant's OTHER blocks (leave one block out): the ceiling of
    what knowing that personal term is worth."""
    r = y - pop
    sc = pop.copy()
    for p in np.unique(s):
        ix = np.where(s == p)[0]
        for c in np.unique(cell[ix]):
            te, tr = ix[cell[ix] == c], ix[cell[ix] != c]
            if kind == "cell":
                continue
            if kind == "rate":
                X = np.c_[np.ones(len(tr)), t_h[tr]]
                b = np.linalg.lstsq(X, r[tr], rcond=None)[0]
                sc[te] = pop[te] + b[1] * t_h[te]
            elif kind == "exo" and np.ptp(ex[tr]) > 0:
                X = np.c_[np.ones(len(tr)), ex[tr]]
                b = np.linalg.lstsq(X, r[tr], rcond=None)[0]
                sc[te] = pop[te] + b[1] * ex[te]
    if kind == "cell":
        key = pd.Series(s).astype(str) + "#" + pd.Series(cell).astype(str)
        g = pd.Series(y).groupby(key.values)
        tot, cnt = g.transform("sum").to_numpy(), g.transform("count").to_numpy()
        loo = np.where(cnt > 1, (tot - y) / np.maximum(cnt - 1, 1), np.nan)
        sc = np.where(np.isfinite(loo), loo, pop) + 1e-3 * t_h
    return sc


def feature_rates(x, s, cell, t_h, ex):
    """Per participant: rate over the session and exoskeleton effect of a trial feature, after removing the population
    mean of that feature in each activity x exoskeleton cell (computed without the participant)."""
    res = np.full(len(x), np.nan)
    for p in np.unique(s):
        o = (s != p) & np.isfinite(x)
        m = pd.Series(x[o]).groupby(cell[o]).mean()
        i = s == p
        res[i] = x[i] - pd.Series(cell[i]).map(m).to_numpy(float)
    return worker_rates(res, s, t_h, ex)[1]


def perm_spearman(a, b, n=5000, seed=0):
    from scipy.stats import spearmanr
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 8:
        return np.nan, np.nan, int(ok.sum())
    a, b = a[ok], b[ok]
    r0 = spearmanr(a, b)[0]
    rng = np.random.default_rng(seed)
    null = np.array([spearmanr(a, rng.permutation(b))[0] for _ in range(n)])
    return float(r0), float((np.sum(np.abs(null) >= abs(r0)) + 1) / (n + 1)), int(ok.sum())


def rate_from_features(Fr, Rr, y, s, pop, t_h, ex, comp):
    """Leave one participant out: ridge WITHOUT intercept across the other participants, from the candidate's per-participant terms
    (Fr, standardised on the training participants) to the rating's personal term (Rr[:, comp]; 0 session trend,
    1 exoskeleton response). The personal terms are residuals of the population context and centred near zero, so
    without an intercept an uninformative candidate gives an estimate near 0 (no change), instead of the
    training-fold mean that makes leave-one-out estimates anti-correlated with the truth. Then rank with context +
    estimated term. Returns scores and the across-participant correlation of estimate and truth."""
    from sklearn.linear_model import RidgeCV
    P = np.unique(s)
    est = np.full(len(P), np.nan)
    for k in range(len(P)):
        tr = np.array([j for j in range(len(P)) if j != k and np.isfinite(Rr[j, comp]) and np.isfinite(Fr[j]).all()])
        if len(tr) < 8 or not np.isfinite(Fr[k]).all():
            continue
        mu, sd = Fr[tr].mean(0), Fr[tr].std(0) + 1e-9
        m = RidgeCV(alphas=np.logspace(-2, 3, 20), fit_intercept=False).fit((Fr[tr] - mu) / sd, Rr[tr, comp])
        est[k] = m.predict(((Fr[k] - mu) / sd)[None])[0]
    term = t_h if comp == 0 else ex
    sc = pop.copy()
    for k, p in enumerate(P):
        if np.isfinite(est[k]):
            sc[s == p] = pop[s == p] + est[k] * term[s == p]
    ok = np.isfinite(est) & np.isfinite(Rr[:, comp])
    r = float(np.corrcoef(est[ok], Rr[ok, comp])[0, 1]) if ok.sum() > 3 and np.std(est[ok]) > 0 else np.nan
    return sc, r


def holm(p):
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = np.where(np.isfinite(p))[0]
    o = ok[np.argsort(p[ok])]
    m, run = len(o), 0.0
    for k, i in enumerate(o):
        run = max(run, min(1.0, (m - k) * p[i]))
        out[i] = run
    return out


# ================================================================== figure
def figure(G, F, d, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    have_hr = np.isfinite(F["hr"]).sum() >= 30 if "hr" in F else False
    have_bl = np.isfinite(F["blink_rate"]).sum() >= 30 if "blink_rate" in F else False
    n = 1 + have_hr + have_bl
    fig, ax = plt.subplots(1, n, figsize=(6.4 + 4.6 * (n - 1), 4.4), squeeze=False,
                           gridspec_kw={"width_ratios": [1.5] + [1] * (n - 1)})
    ax = ax[0]
    order = [c for c in ORDER0 if c in set(G["model"])]
    short = {"task context": "Task\ncontext", "+ personal session trend (oracle)": "+ personal\ntrend\n(oracle)",
             "+ personal exoskeleton response (oracle)": "+ personal\nexo response\n(oracle)",
             "+ session trend estimated from heart rate": "+ trend from\nheart rate",
             "+ session trend estimated from blinks": "+ trend from\nblinks",
             "worker x cell means (ceiling)": "Ceiling\n(worker x\ncell means)"}
    col = {"VAS": "#4C72B0", "Borg": "#DD8452"}
    x = np.arange(len(order))
    for k, r in enumerate(["VAS", "Borg"]):
        v = [G[(G["rating"] == r) & (G["model"] == m)]["AUROC"].mean() for m in order]
        ax[0].bar(x + (k - 0.5) * 0.38, v, 0.36, color=col[r], label=r)
        for xi, vi in zip(x, v):
            ax[0].text(xi + (k - 0.5) * 0.38, vi + 0.004, f"{vi:.2f}", ha="center", fontsize=7)
    ax[0].set_xticks(x)
    ax[0].set_xticklabels([short.get(o, o) for o in order], fontsize=7.5)
    ax[0].set_ylim(0.5, 0.95)
    ax[0].set_ylabel("within-worker pairwise AUROC")
    ax[0].set_title("What the gap is made of", fontsize=10)
    ax[0].legend(frameon=False, fontsize=8)
    j = 1
    acts = sorted(d["activity"].astype(str).unique())
    for feat, ok, lab in (("hr", have_hr, "heart rate (bpm)"), ("blink_rate", have_bl, "blinks per minute")):
        if not ok:
            continue
        data = [F.loc[(d["activity"].astype(str) == a).to_numpy(), feat].dropna().to_numpy() for a in acts]
        ax[j].boxplot(data, showfliers=False)
        ax[j].set_xticks(range(1, len(acts) + 1))
        ax[j].set_xticklabels([a.replace("_", "\n") for a in acts], fontsize=7)
        ax[j].set_ylabel(lab)
        ax[j].set_title(f"{lab.split(' (')[0].capitalize()} by activity (recovered trials)", fontsize=10)
        j += 1
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "fig_hidden_signals.png", dpi=200)
    plt.close(fig)


# ================================================================== main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser("run_hidden_signals")
    ap.add_argument("--channel-dir", default="./channel_fusion")
    ap.add_argument("--manifest", default="cdfn_v9_data/v9_manifest.csv")
    ap.add_argument("--raw-root", default="Raw Dataset")
    ap.add_argument("--v7-dir", default="./pipeline_v7")
    ap.add_argument("--mvic-folder", default="MVIC")
    ap.add_argument("--workers", default="", help="optional CSV: participant column + numeric worker characteristics")
    ap.add_argument("--out-dir", default="./hidden_signals")
    ap.add_argument("--jobs", type=int, default=0)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, datefmt="%H:%M:%S", format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    jobs = args.jobs if args.jobs > 0 else max((os.cpu_count() or 2) - 1, 1)
    from . import run_fusion_v5 as R5
    d = pd.read_csv(Path(args.channel_dir) / "scores_channel.csv")
    keys = d["trial_key"].astype(str).tolist()
    s = d["participant"].astype(str).to_numpy()
    paths, miss = R5.locate(keys, s, Path(args.manifest), Path(args.raw_root))
    log.info("%d trials, %d workers; raw files missing for %d", len(keys), len(np.unique(s)), miss)

    # ---------------------------------------------------------------- A extraction
    F, smap, headers = extract(paths, keys, out, jobs)
    for c in HR_FEATS + BLINK_FEATS:
        if c not in F:
            F[c] = np.nan
    F.to_csv(out / "hidden_features.csv", index=False)

    Y = {"VAS": d["y_VAS"].to_numpy(float), "Borg": d["y_Borg"].to_numpy(float)}
    act = d["activity"].astype(str).to_numpy()
    exo = d["exo"].astype(str).to_numpy()
    ex = (exo == "with").astype(float)
    t_min = d["start_min"].to_numpy(float)
    t_h = t_min / 60.0
    cell = np.array([f"{a}|{b}" for a, b in zip(act, exo)])
    cellR = np.array([f"{p}|{a}|{b}" for p, a, b in zip(s, act, exo)])
    cellT = np.array([f"{p}|{a}" for p, a in zip(s, act)])
    rep = d["trial_key"].astype(str).str.extract(r"__t(\d+)")[0].astype(float).fillna(1).to_numpy()
    C = context(d)
    P = np.unique(s)
    md, verdicts = ["# Plan B: fatigue information hidden in the existing recordings\n"], {}

    # ---------------------------------------------------------------- 0 what the gap is made of
    log.info("C0 personal components of the ratings")
    POP, G, RATES = {}, [], {}
    comp_rows = []
    for r, y in Y.items():
        pop = IC.loso_rank(C, y, s)
        POP[r] = pop
        thr = 0.6 * np.nanstd(y)
        nb = nw = 0
        for p in P:
            ix = np.where(s == p)[0]
            a, b = np.nonzero(y[ix][:, None] - y[ix][None, :] >= thr)
            same = cellR[ix][a] == cellR[ix][b]
            nw += int(same.sum())
            nb += int((~same).sum())
        for name, sc in (("task context", pop),
                         ("+ personal session trend (oracle)", oracle(y, s, cell, pop, t_h, ex, "rate")),
                         ("+ personal exoskeleton response (oracle)", oracle(y, s, cell, pop, t_h, ex, "exo")),
                         ("worker x cell means (ceiling)", oracle(y, s, cell, pop, t_h, ex, "cell"))):
            G.append({"rating": r, "model": name, "AUROC": IC.auroc(sc, y, s).mean()})
        RATES[r] = worker_rates(y - pop, s, t_h, ex)[1]
        comp_rows.append({"rating": r, "pairs between task blocks": nb, "pairs within a block (repetitions)": nw,
                          "share within": nw / max(nb + nw, 1),
                          "repetition order alone, within-block AUROC": IC.auroc(rep + 1e-3 * t_h, y, s, cellR).mean(),
                          "SD of personal session trend (z per hour)": float(np.nanstd(RATES[r][:, 0])),
                          "SD of personal exoskeleton response (z)": float(np.nanstd(RATES[r][:, 1]))})
    G0 = pd.DataFrame(G)
    md.append("## 0. What the gap between task context and the ceiling is made of\n")
    md.append(IC.md_table(pd.DataFrame(comp_rows)) + "\n")
    T0 = G0.pivot(index="model", columns="rating", values="AUROC").reindex([m for m in ORDER0 if m in set(G0["model"])])
    md.append(IC.md_table(T0.reset_index()[["model", "VAS", "Borg"]]) + "\n")
    md.append("Personal session trend = slope of the worker's ratings over the session beyond what task context predicts; "
              "exoskeleton response = their with-minus-without difference beyond context (the exoskeleton blocks fill one "
              "half of the session, so the two overlap). Oracle rows use the worker's own ratings from their OTHER task blocks (leave one block out), so they "
              "show what knowing that personal term is worth, not a model. A candidate signal is useful if it can "
              "estimate these personal terms without ratings (section 3).\n")

    # ---------------------------------------------------------------- 1 extraction quality
    hr_ok = np.isfinite(F["hr"].to_numpy(float))
    bl_ok = np.isfinite(F["blink_rate"].to_numpy(float))
    q_rows = []
    for a in sorted(set(act)):
        m = act == a
        q_rows.append({"activity": a, "trials": int(m.sum()), "heart rate recovered": hr_ok[m].mean(),
                       "median heart rate (bpm)": float(np.nanmedian(F["hr"].to_numpy(float)[m])) if hr_ok[m].any() else np.nan,
                       "windows rejected as movement": float(np.nanmean(F["hr_movement"].to_numpy(float)[m])) if "hr_movement" in F else np.nan,
                       "blinks recovered": bl_ok[m].mean(),
                       "median blinks / min": float(np.nanmedian(F["blink_rate"].to_numpy(float)[m])) if bl_ok[m].any() else np.nan})
    TQ = pd.DataFrame(q_rows)
    TQ.to_csv(out / "C1_extraction_quality.csv", index=False)
    md.append("## 1. Extraction quality and sanity checks\n")
    md.append(f"- heart rate recovered in **{int(hr_ok.sum())} of {len(keys)}** trials; workers with >= 8 recovered trials: "
              f"{int((pd.Series(hr_ok).groupby(s).sum() >= 8).sum())} of {len(P)}; best sensor: "
              + (", ".join(f"Sensor {int(k)} ({v})" for k, v in F.loc[hr_ok, "hr_sensor"].value_counts().head(4).items())
                 if hr_ok.any() else "none"))
    md.append(f"- blinks recovered in **{int(bl_ok.sum())} of {len(keys)}** trials; workers with >= 8: "
              f"{int((pd.Series(bl_ok).groupby(s).sum() >= 8).sum())} of {len(P)}")
    errs = F.get("hr_error", pd.Series(dtype=object)).dropna()
    if len(errs):
        md.append(f"- EMG files not usable for heart rate: {len(errs)} ({errs.value_counts().head(3).to_dict()})")
    errs = F.get("blink_error", pd.Series(dtype=object)).dropna()
    if len(errs):
        md.append(f"- EEG files not usable for blinks: {len(errs)} ({errs.value_counts().head(3).to_dict()})")
    md.append("\n" + IC.md_table(TQ) + "\n")
    sanity = []
    for feat, ok, rating in (("hr", hr_ok, "Borg"), ("blink_rate", bl_ok, "VAS")):
        if ok.sum() < 30:
            continue
        x = F[feat].to_numpy(float)
        from scipy.stats import spearmanr
        rw = [spearmanr(x[(s == p) & ok], Y[rating][(s == p) & ok])[0] for p in P if ((s == p) & ok).sum() >= 8]
        rw = np.array([v for v in rw if np.isfinite(v)])
        rr = []                                                            # repeatability: rep 1 vs rep 2 in a block
        for c in np.unique(cellR[ok]):
            i = np.where((cellR == c) & ok)[0]
            r1, r2 = i[rep[i] == 1], i[rep[i] == 2]
            if len(r1) and len(r2):
                rr.append((x[r1[0]], x[r2[0]]))
        rr = np.array(rr)
        rep_r = float(np.corrcoef(rr[:, 0], rr[:, 1])[0, 1]) if len(rr) > 10 else np.nan
        sanity.append({"feature": TEXT[feat], "rating": rating,
                       "within-worker Spearman with rating (median)": float(np.median(rw)) if len(rw) else np.nan,
                       "workers positive": f"{int((rw > 0).sum())}/{len(rw)}", "p (Wilcoxon)": IC.wil(rw),
                       "repetition 1 vs 2 correlation": rep_r})
    if sanity:
        md.append("Sanity: a real heart rate should rise with Borg within each worker and agree between repetitions of "
                  "the same block.\n\n" + IC.md_table(pd.DataFrame(sanity)) + "\n")

    # ---------------------------------------------------------------- feature sets
    sets = {}
    if hr_ok.sum() >= 60:
        sets["heart rate"] = (np.c_[F["hr"].to_numpy(float), F["hr_rise"].to_numpy(float)], hr_ok, ["hr", "hr_rise"])
    if bl_ok.sum() >= 60:
        sets["blinks"] = (F[BLINK_FEATS].to_numpy(float), bl_ok, BLINK_FEATS)
    if "heart rate" in sets and "blinks" in sets:
        both = hr_ok & bl_ok
        if both.sum() >= 60:
            sets["heart rate + blinks"] = (np.c_[sets["heart rate"][0], sets["blinks"][0]], both,
                                           ["hr", "hr_rise"] + BLINK_FEATS)
    EE = None
    try:
        from . import run_signal_indicators as SI
        D = SI.load(Path(args.channel_dir), Path(args.v7_dir))
        XG, nG = SI.features(D)["level_group"]
        EE = IC.zw(XG, s)
        log.info("EEG + EMG features from %s: %d", args.v7_dir, EE.shape[1])
    except Exception as ex_:
        log.warning("EEG + EMG features not available (%s): candidates tested against context only", ex_)

    # ---------------------------------------------------------------- 2 within-task markers
    T2 = None
    try:
        from . import run_signal_indicators as SI
        rows = []
        for nm, (X, ok, fn) in sets.items():
            if "+" in nm:
                continue
            for r, y in Y.items():
                for cname, cc in (("R", cellR), ("T", cellT)):
                    sub = np.where(ok)[0]
                    df = SI.screen(IC.zw(X[sub], s[sub]), [(nm, "", f) for f in fn], y[sub], s[sub], cc[sub])
                    df["rating"], df["cell"] = r, cname
                    rows.append(df)
        if rows:
            T2 = pd.concat(rows)
            T2.to_csv(out / "C2_within_task_markers.csv", index=False)
            top = T2.sort_values("p").head(12).copy()
            top["feature"] = top["feature"].map(lambda f: TEXT.get(f, f))
            md.append("## 2. Within the same task: does the candidate track the rating? (cell R = same block, T = same "
                      "activity)\n\n" + IC.md_table(top[[c for c in ["rating", "cell", "feature", "mean_r", "same_sign",
                                                                       "workers", "p", "q"] if c in top]]) + "\n")
    except Exception as ex_:
        log.warning("section 2 skipped: %s", ex_)

    # ---------------------------------------------------------------- 3 personal rates
    log.info("C3 personal rates")
    rows3, est_rows = [], []
    for nm, (X, ok, fn) in sets.items():
        if "+" in nm:
            continue
        Xr = np.array(X, float)                                           # raw units: z-scoring within participant
        Xr[~ok] = np.nan                                                  # would rescale each participant's trend
        for j, f in enumerate(fn):
            FR = feature_rates(Xr[:, j], s, cell, t_h, ex)
            for r in Y:
                for comp, cname in ((0, "session trend"), (1, "exoskeleton response")):
                    rho, p, n = perm_spearman(FR[:, comp], RATES[r][:, comp], seed=j)
                    rows3.append({"candidate": nm, "feature": TEXT[f], "rating": r, "personal term": cname,
                                  "Spearman across workers": rho, "p (permutation)": p, "workers": n})
        # estimated personal term -> ranking
        FRall = np.stack([feature_rates(Xr[:, j], s, cell, t_h, ex) for j in range(len(fn))], 1)  # [P, f, 2]
        for r, y in Y.items():
            for comp, cname, gname in ((0, "session trend", "+ session trend estimated from "),
                                       (1, "exoskeleton response", "+ exoskeleton response estimated from ")):
                sc, rr = rate_from_features(FRall[:, :, comp], RATES[r], y, s, POP[r], t_h, ex, comp)
                a1, a0 = IC.auroc(sc, y, s), IC.auroc(POP[r], y, s)
                k = a1.index.intersection(a0.index)
                est_rows.append({"candidate": nm, "rating": r, "personal term": cname,
                                 "estimate vs truth r (across workers)": rr, "AUROC context": a0[k].mean(),
                                 "AUROC context + estimated term": a1[k].mean(), "Δ": (a1[k] - a0[k]).mean(),
                                 "p": IC.wil((a1[k] - a0[k]).to_numpy())})
                if comp == 0:
                    G.append({"rating": r, "model": gname + nm, "AUROC": a1.mean()})
    T3 = pd.DataFrame(rows3)
    T3e = pd.DataFrame(est_rows)
    if len(T3):
        T3["p (Holm, per candidate)"] = np.nan
        for nm in T3["candidate"].unique():
            m = T3["candidate"] == nm
            T3.loc[m, "p (Holm, per candidate)"] = holm(T3.loc[m, "p (permutation)"].to_numpy())
        T3.to_csv(out / "C3_personal_rates.csv", index=False)
        T3e.to_csv(out / "C3_estimated_terms.csv", index=False)
        md.append("## 3. Can the candidate reveal each worker's personal session trend and exoskeleton response? (key test)\n")
        md.append("Per worker, the trend of the candidate over the session (after removing each task's population mean, "
                  "in its own units) is compared with the worker's personal rating trend; the same for the exoskeleton "
                  "response (with minus without).\n\n"
                  + IC.md_table(T3.sort_values("p (permutation)").head(12)) + "\n")
        md.append("Using the candidate to estimate the personal term of a held-out worker (ridge across the other "
                  "workers), then ranking with context + estimated term:\n\n" + IC.md_table(T3e) + "\n")
        md.append("Read the AUROC change, not the sign of 'estimate vs truth r': with few workers, leave-one-out "
                  "estimates from an uninformative candidate correlate negatively with the truth (a known property of "
                  "cross-validation), while the AUROC change stays near zero.\n")

    # ---------------------------------------------------------------- 4 personal task difficulty
    rows4 = []
    for nm, (X, ok, fn) in sets.items():
        sub = np.where(ok)[0]
        for r, y in Y.items():
            q = IC.difficulty_test(IC.zw(X[sub], s[sub]), y[sub], s[sub], cell[sub], t_min[sub])
            rows4.append({"candidate": nm, "rating": r, **q})
            if EE is not None:
                q = IC.difficulty_test(np.c_[EE[sub], IC.zw(X[sub], s[sub])], y[sub], s[sub], cell[sub], t_min[sub], k_top=5)
                rows4.append({"candidate": nm + " + EEG + EMG (top 5)", "rating": r, **q})
    T4 = pd.DataFrame(rows4)
    if len(T4):
        T4.to_csv(out / "C4_personal_difficulty.csv", index=False)
        md.append("## 4. Personal task difficulty (as in the IMU check; EEG/EMG gave r <= 0.26, IMU <= 0.26)\n\n"
                  + IC.md_table(T4) + "\n")

    # ---------------------------------------------------------------- 5 ranking
    log.info("C5 ranking")
    rows5 = []
    for nm, (X, ok, fn) in sets.items():
        sub = np.where(ok)[0]
        ss = s[sub]
        Xc = IC.zw(X[sub], ss)
        models = {"context": C[sub], f"context + {nm}": np.c_[C[sub], Xc]}
        if EE is not None:
            models["context + EEG + EMG"] = np.c_[C[sub], EE[sub]]
            models[f"context + EEG + EMG + {nm}"] = np.c_[C[sub], EE[sub], Xc]
        for r, y in Y.items():
            sc = {m: IC.loso_rank(X_, y[sub], ss) for m, X_ in models.items()}
            a = {m: IC.auroc(v, y[sub], ss) for m, v in sc.items()}
            for m in models:
                row = {"candidate": nm, "rating": r, "trials": len(sub), "workers": len(np.unique(ss)), "model": m,
                       "AUROC": a[m].mean()}
                ref = "context + EEG + EMG" if m.startswith("context + EEG + EMG +") else ("context" if m != "context" else None)
                if ref:
                    k = a[m].index.intersection(a[ref].index)
                    dd = (a[m][k] - a[ref][k]).to_numpy()
                    row.update({"vs": ref, "Δ": float(dd.mean()), "better / workers": f"{int((dd > 0).sum())}/{len(dd)}",
                                "p": IC.wil(dd)})
                rows5.append(row)
    T5 = pd.DataFrame(rows5)
    if len(T5):
        T5.to_csv(out / "C5_ranking.csv", index=False)
        md.append("## 5. Ranking (leave one worker out, ridge; each candidate on the trials where it was recovered)\n\n"
                  + IC.md_table(T5) + "\n")

    # ---------------------------------------------------------------- 6 participant characteristics
    T6 = None
    if args.workers and Path(args.workers).exists():
        W = pd.read_csv(args.workers)
        pc = next((c for c in W.columns if c.lower() in ("participant", "worker", "subject", "id")), W.columns[0])
        W[pc] = W[pc].astype(str).str.strip()
        rows6 = []
        for c in [c for c in W.columns if c != pc and pd.api.types.is_numeric_dtype(W[c])]:
            v = pd.Series(W.set_index(pc)[c]).reindex(P).to_numpy(float)
            for r in Y:
                for comp, cname in ((0, "session trend"), (1, "exoskeleton response")):
                    rho, p, n = perm_spearman(v, RATES[r][:, comp])
                    rows6.append({"characteristic": c, "rating": r, "personal term": cname,
                                  "Spearman across workers": rho, "p (permutation)": p, "workers": n})
        T6 = pd.DataFrame(rows6)
        if len(T6):
            T6["p (Holm)"] = holm(T6["p (permutation)"].to_numpy())
            T6.to_csv(out / "C6_worker_characteristics.csv", index=False)
            md.append("## 6. Worker characteristics vs personal rates\n\n" + IC.md_table(T6) + "\n")
    else:
        md.append("## 6. Worker characteristics\n\nNot tested (no --workers file). If age, height, body mass, years of "
                  "experience or fitness were recorded, put them in a CSV with a participant column and rerun with "
                  "--workers (extraction is cached, so the rerun takes minutes).\n")

    # ---------------------------------------------------------------- 7 MVIC timing
    T7, mfiles = mvic_timing(s, paths, headers, Path(args.raw_root), args.mvic_folder)
    n_post = int((T7["MVIC files after the tasks"] > 0).sum()) if len(T7) else 0
    md.append("## 7. MVIC timing\n")
    if len(T7):
        T7.to_csv(out / "C7_mvic_timing.csv", index=False)
        md.append(f"- workers with MVIC files: {int((T7['MVIC files'] > 0).sum())} of {len(P)}; workers with an MVIC "
                  f"recorded after the tasks: **{n_post}**")
        md.append(f"- first MVIC relative to the first task: median {np.nanmedian(T7['first MVIC (min from first task)']):.0f} min; "
                  f"last MVIC: median {np.nanmedian(T7['last MVIC (min from first task)']):.0f} min; session length "
                  f"median {np.nanmedian(T7['session length (min)']):.0f} min\n")
    T7b = None
    if n_post >= 8:
        pp = mvic_pre_post(mfiles, smap)
        v = np.array([pp.get(p, np.nan) for p in P])
        rows = []
        for r in Y:
            rho, p, n = perm_spearman(v, RATES[r][:, 0])
            rows.append({"rating": r, "pre-post MVIC change vs personal session trend (Spearman)": rho,
                         "p (permutation)": p, "workers": n})
        T7b = pd.DataFrame(rows)
        md.append(IC.md_table(T7b) + "\n")
    elif len(T7):
        md.append("MVICs were recorded before the tasks only (or after the tasks for fewer than 8 workers), so they "
                  "cannot measure fatigue over the session.\n")

    # ---------------------------------------------------------------- verdict
    lines = []
    for nm in [k for k in sets if "+" not in k] + [c for c in ("heart rate", "blinks") if c not in sets]:
        if nm not in sets:
            n_ok = int((hr_ok if nm == "heart rate" else bl_ok).sum())
            lines.append(f"- **{nm}: not recoverable** from these recordings ({n_ok} of {len(keys)} trials).")
            verdicts[nm] = False
            continue
        e = T3e[(T3e["candidate"] == nm)] if len(T3e) else pd.DataFrame()
        sig_e = e[(e["Δ"] >= 0.02) & (e["p"] < 0.05)] if len(e) else e
        c5 = T5[(T5["candidate"] == nm) & (T5["model"] == f"context + {nm}")] if len(T5) else pd.DataFrame()
        sig5 = c5[(c5["Δ"] >= 0.02) & (c5["p"] < 0.05)] if len(c5) else c5
        hurt = False
        if len(T5) and EE is not None:
            inc = T5[(T5["candidate"] == nm) & (T5["model"] == f"context + EEG + EMG + {nm}")]["Δ"]
            hurt = bool(len(inc)) and float(inc.max()) <= 0
        t3 = T3[(T3["candidate"] == nm)] if len(T3) else pd.DataFrame()
        sig3 = t3[t3["p (Holm, per candidate)"] < 0.05] if len(t3) else t3
        t4 = T4[T4["candidate"] == nm] if len(T4) else pd.DataFrame()
        rw = float(t4["r_within_worker"].max()) if len(t4) else np.nan
        worth = (len(sig_e) > 0 or len(sig5) > 0 or len(sig3) > 0 or (np.isfinite(rw) and rw >= 0.30)) and not hurt
        verdicts[nm] = worth
        best_e = float(e["Δ"].max()) if len(e) else np.nan
        best5 = float(c5["Δ"].max()) if len(c5) else np.nan
        lines.append(f"- **{nm}: {'worth adding' if worth else 'not worth adding'}** "
                     f"({int(sets[nm][1].sum())} trials recovered; best gain from the estimated personal term "
                     f"{best_e:+.3f}; context + {nm} vs context {best5:+.3f}; personal-difficulty r {rw:.2f}; "
                     f"significant person-level associations {len(sig3)}"
                     + ("; lowers EEG + EMG" if hurt else "") + ").")
    if T6 is not None and len(T6):
        sig6 = T6[T6["p (Holm)"] < 0.05]
        verdicts["worker characteristics"] = len(sig6) > 0
        lines.append(f"- **worker characteristics: {'worth adding' if len(sig6) else 'no association'}** "
                     f"({len(sig6)} significant after Holm).")
    if T7b is not None:
        ok7 = bool((T7b["p (permutation)"] < 0.05).any())
        verdicts["pre-post MVIC"] = ok7
        lines.append(f"- **pre-post MVIC: {'tracks the personal session trend' if ok7 else 'no association'}**.")
    rule = ("Rule: a candidate is worth adding if it is recovered in enough trials AND (the personal term it "
            "estimates gains >= +0.02 with p < 0.05, OR context + candidate gains >= +0.02 with p < 0.05, OR a "
            "person-level association survives Holm, OR personal-difficulty r >= 0.30) AND it does not lower "
            "EEG + EMG.")
    md.insert(1, "## Verdict\n\n" + "\n".join(lines) + "\n\n" + rule + "\n")
    G1 = pd.DataFrame(G)
    G1.to_csv(out / "C0_gap.csv", index=False)
    try:
        figure(G1, F, d, out)
    except Exception as ex_:
        log.warning("figure skipped: %s", ex_)
    (out / "hidden_signals.md").write_text("\n".join(md), encoding="utf-8")
    pd.Series(verdicts).to_json(out / "verdict.json")
    log.info("written %s", out / "hidden_signals.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
