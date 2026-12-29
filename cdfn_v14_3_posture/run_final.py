"""Stage 5: TEEM, its ablations and the window-length analysis.

TEEM (Task-aware EEG-EMG Model)
  input            EEG (14 electrodes) and EMG (10 muscles) features from windows of 1, 2, ..., 10 s; within each of
                   5 parts of task progress, the mean and SD of the window features; task context (activity,
                   exoskeleton, time in session, repetition)
  1 multi-scale    every window length is a token; scale attention learns, per muscle/electrode and progress part,
    encoder        which window lengths carry the information
  2 channel tokens feature projection + learned muscle/electrode identity
  3 temporal       convolution over the progress parts; level and end-start change (within-trial dynamics)
  4 within-sensor  self-attention among muscles and among electrodes
  5 task-aware     FiLM: the task context re-weights every muscle/electrode token
  6 cross-modal    two-way cross-modal attention (EEG <-> EMG) + brain x muscle bilinear term
  7 marker path    fatigue markers (run_signal_index), re-selected inside every fold without the held-out participant
  8 accumulation   session memory: m_t = a_t m_(t-1) + (1 - a_t) u_t, a_t = exp(-gap_t / tau), tau learned per unit
  9 context path   linear task baseline + gated signal path
  10 training      joint VAS + Borg; pairwise ranking within participant (Eq. 8) + within-activity ranking +
                   time-on-task ranking + activity recognition (auxiliary) + participant adversary (gradient
                   reversal); modality dropout 20%; AdamW; weight averaging (EMA); early stopping on 5
                   inner-validation participants; ensemble of --seeds networks with different inner splits
Ablations: each component removed once (Table 3), signals only, task context only, single sensors.
Window lengths: the model with a single window length, 1 ... 10 s.
Baselines: read from baselines_plain/scores_plain.csv (stage 3).

Stage 0 of this script repairs Sensor 8 (recorded at 2148 Hz, see run_preprocessing); stage 1 computes the window
features. Both and every training are cached in --out-dir, so a rerun continues where it stopped. With
--reuse-trials, unaffected trials are copied from an earlier run's cache instead of being recomputed (optional).

Outputs (--out-dir, default ./final_v2): scores_final.csv (held-out scores of every model), folds/ (one file per
configuration x held-out participant x seed), final_results.md, data_report_final.md, tables and figures.
Run:  python -m cdfn_v14_3_posture.run_final --raw-root "Raw Dataset"
      Options: --seeds 10 --seeds-ablation 5 --seeds-window 3 --jobs N --only proposed,context_only,signals_only
"""
from __future__ import annotations

import argparse
import logging
import os
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import raw_trials as RT
from . import run_fusion_v5 as R5
from . import run_pipeline_v7 as R7
from . import run_signal_index as RSI
from . import run_signal_indicators as SI

log = logging.getLogger("run_final")
SCALES = list(range(1, 11))                         # window lengths (s)
N_SEG = 5
RATINGS = ["VAS", "Borg"]
FULL = dict(emg=True, eeg=True, ctx=True, film=True, cross=True, marker=True, memory=True, scales=SCALES, aux=True)
ABL = {
    "proposed": {},
    "no_eeg": dict(eeg=False, cross=False),
    "no_emg": dict(emg=False, cross=False),
    "no_cross": dict(cross=False),
    "no_film": dict(film=False),
    "no_memory": dict(memory=False),
    "no_marker": dict(marker=False),
    "no_multiscale": dict(scales=[8]),
    "no_aux": dict(aux=False),
    "signals_only": dict(ctx=False, film=False),
    "context_only": dict(emg=False, eeg=False, cross=False, film=False, marker=False),
}
WIN = {f"win_{w}s": dict(scales=[w]) for w in SCALES}
LABEL = {"proposed": "TEEM (proposed)", "no_eeg": "without EEG", "no_emg": "without EMG",
         "no_cross": "without cross-modal attention (concatenation)", "no_film": "without task-aware FiLM",
         "no_memory": "without fatigue accumulation memory", "no_marker": "without marker path",
         "no_multiscale": "single 8-s window instead of multi-scale", "no_aux": "without auxiliary objectives",
         "signals_only": "signals only (no task context)", "context_only": "task context only (no signals)"}
BASE_ROWS = [("mlp_eeg", "EEG only (MLP)", "Basic models"), ("mlp_emg", "EMG only (MLP)", None),
             ("mlp_early", "Early fusion", None), ("mlp_late", "Late fusion", None),
             ("tryon_cnn", "(Tryon and Trejos 2021)", "Published EEG–EMG fusion models"),
             ("frfnet", "(Cao et al. 2026)", None), ("mehmood_dt", "(Mehmood et al. 2023)", None)]
CFG = dict(d=32, heads=2, dropout=0.2, lr=2e-3, wd=1e-2, steps=600, patience=80, val_workers=5, batch_workers=6,
           moddrop=0.2, mem=16, ema=0.98, w_within=0.5, w_work=0.3, w_act=0.2, w_adv=0.1)


# ================================================================== stage 0: EMG sensors recorded at another rate
ODD_MIN_COV, GAP_PAD = 0.2, 0.1


def _odd_info(path):
    """Header of a task EMG file -> EMG sensors in loader column order, the main rate (first EMG column, which
    raw_trials.load_emg applies to every column) and the sensors recorded at another rate (Sensor 8, mode 40)."""
    from . import run_imu_check as IC
    h = IC.trigno_header(Path(path))
    if h is None:
        return None
    emg = [sn for sn in h["sensors"] if "EMG" in sn["cols"] and "EMG" in sn["fs"]]
    if not emg or "EMG_t" not in emg[0]["cols"]:
        return None
    fm = emg[0]["fs"]["EMG"]
    odd = [(k, sn) for k, sn in enumerate(emg) if abs(sn["fs"]["EMG"] - fm) > 1e-3 * fm and "EMG_t" in sn["cols"]]
    return dict(date=h["date"], ncols=h["ncols"], fm=fm, tcol=emg[0]["cols"]["EMG_t"], odd=odd)


def _odd_group(args):
    """One recording (participant x Date/Time header). The task files were cut from it by ROW number, so each file holds
    a different time slice of the odd-rate sensor (every sample carries its own timestamp). Pool the slices of all
    the recording's task files, then cut each affected trial's own window (first to last time of the main EMG
    column) by timestamp."""
    from . import run_imu_check as IC
    files, trials, odir = args
    pools = {}
    for path, inf in files:
        cols = []
        for _, sn in inf["odd"]:
            cols += [sn["cols"]["EMG_t"], sn["cols"]["EMG"]]
        try:
            df = pd.read_csv(path, header=None, skiprows=IC.DATA_LINE, usecols=cols, engine="c", low_memory=False)
        except Exception:
            continue
        for _, sn in inf["odd"]:
            t = pd.to_numeric(df[sn["cols"]["EMG_t"]], errors="coerce").to_numpy(float)
            x = pd.to_numeric(df[sn["cols"]["EMG"]], errors="coerce").to_numpy(float)
            ok = np.isfinite(t) & np.isfinite(x)
            pools.setdefault(sn["serial"] or sn["label"], []).append((t[ok], x[ok]))
    merged = {}
    for key, lst in pools.items():
        t = np.concatenate([a for a, _ in lst])
        x = np.concatenate([b for _, b in lst])
        t, u = np.unique(t, return_index=True)
        merged[key] = (t, x[u])
    res = []
    for i, path, inf in trials:
        try:
            first, last = IC.first_last_rows(Path(path), inf["ncols"])
            T0, T1 = float(first[inf["tcol"]]), float(last[inf["tcol"]])
        except Exception:
            T0, T1 = 0.0, -1.0                                            # window unknown: sensor masked below
        cols, cov = {}, {}
        for k, sn in inf["odd"]:
            t, x = merged.get(sn["serial"] or sn["label"], (np.zeros(0), np.zeros(0)))
            m = (t >= T0) & (t <= T1)
            fs = sn["fs"]["EMG"]
            cov[k] = float(m.sum() / max((T1 - T0) * fs, 1.0))
            cols[k] = (t[m], x[m], fs, cov[k])
        f = Path(odir) / f"{i:04d}.pkl"
        pickle.dump({"T0": T0, "T1": T1, "fm": inf["fm"], "cols": cols}, open(f, "wb"))
        res.append((i, str(f), cov))
    return res


def odd_rate_stage(paths, s, out: Path, jobs):
    """Find the trials whose task EMG file has a sensor at another rate and recover that sensor's own samples for
    the trial window. Returns {trial index: salvage file} and a report line."""
    odir = out / "odd_rate"
    odir.mkdir(parents=True, exist_ok=True)
    info = {}
    for i, (_, e) in enumerate(paths):
        if e:
            q = _odd_info(e)
            if q is not None:
                info[i] = q
    hit = [i for i, q in info.items() if q["odd"]]
    if not hit:
        return {}, "no task EMG file has a sensor at another EMG rate"
    groups = {}
    for i, q in info.items():
        groups.setdefault((str(s[i]), q["date"]), []).append(i)
    todo, done = [], {}
    for (w, date), idx in groups.items():
        aff = [i for i in idx if info[i]["odd"]]
        if not aff:
            continue
        need = [i for i in aff if not (odir / f"{i:04d}.pkl").exists()]
        for i in aff:
            if i not in need:
                done[i] = str(odir / f"{i:04d}.pkl")
        if need:
            files = [(str(paths[i][1]), info[i]) for i in idx if info[i]["odd"]]
            todo.append((files, [(i, str(paths[i][1]), info[i]) for i in need], str(odir)))
    log.info("stage 0: %d trials have an EMG sensor at another rate (%d recordings to pool)", len(hit), len(todo))
    if todo:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            for res in ex.map(_odd_group, todo):
                for i, f, _ in res:
                    if f:
                        done[i] = f
    for i in hit:                                                         # never leave the wrong segment in place
        if i not in done:
            f = odir / f"{i:04d}.pkl"
            pickle.dump({"T0": 0.0, "T1": -1.0, "fm": info[i]["fm"],
                         "cols": {k: (np.zeros(0), np.zeros(0), sn["fs"]["EMG"], 0.0) for k, sn in info[i]["odd"]}},
                        open(f, "wb"))
            done[i] = str(f)
    cov = []
    for i in hit:
        if i in done:
            q = pickle.load(open(done[i], "rb"))
            cov += [c[3] for c in q["cols"].values()]
        else:
            cov.append(0.0)
    cov = np.array(cov)
    rates = sorted({f"{sn['fs']['EMG']:.0f} Hz" for i in hit for _, sn in info[i]["odd"]})
    labs = sorted({sn["label"] for i in hit for _, sn in info[i]["odd"]})
    line = (f"EMG sensors recorded at another rate ({', '.join(labs)}; {', '.join(rates)}; main rate "
            f"{info[hit[0]]['fm']:.0f} Hz): {len(hit)} trials. Their task segments were cut by row and hold a different "
            f"time span, so each was recovered by timestamp from the pooled task files of its recording and resampled "
            f"to the main rate: fully recovered (>= 95% of samples) {int((cov >= 0.95).sum())}, partly "
            f"({ODD_MIN_COV:.0%}-95%; windows inside gaps masked) {int(((cov >= ODD_MIN_COV) & (cov < 0.95)).sum())}, "
            f"not recoverable (sensor masked for the trial) {int((cov < ODD_MIN_COV).sum())}.")
    return done, line


def _apply_odd(Xm, fm, odd_file):
    """Replace the odd-rate columns of Xm [T, C] (as read by raw_trials.load_emg, all treated as fm) by each
    sensor's own samples in the trial window, low-passed and interpolated onto the main time grid; returns Xm and a
    gap mask [T, C] (True where the sensor has no samples, or a contiguous run is too short)."""
    from scipy import signal
    q = pickle.load(open(odd_file, "rb"))
    n = len(Xm)
    tm = q["T0"] + np.arange(n) / fm
    gap = np.zeros(Xm.shape, bool)
    for k, (t, x, fs, cov) in q["cols"].items():
        k = int(k)
        y, covered = np.zeros(n), np.zeros(n, bool)
        if cov >= ODD_MIN_COV and len(t) > 10:
            cut = np.where(np.diff(t) > 3.0 / fs)[0] + 1
            for ta, xa in zip(np.split(t, cut), np.split(x, cut)):
                if len(ta) < max(int(0.5 * fs), 16):
                    continue
                xa = xa - xa.mean()
                if fs > fm:                                               # anti-alias before resampling
                    xa = signal.sosfiltfilt(signal.butter(4, 0.45 * fm, fs=fs, output="sos"), xa)
                sel = (tm >= ta[0]) & (tm <= ta[-1])
                y[sel] = np.interp(tm[sel], ta, xa)
                covered |= sel
        Xm[:, k] = y
        gap[:, k] = ~covered
    return Xm, gap


# ================================================================== stage 1: window features from the raw files
def _windows(Y, fs, w):
    n = int(round(w * fs))
    if len(Y) < n:
        return [(0, len(Y))]
    return [(a, a + n) for a in range(0, len(Y) - n + 1, n)]


def _bin(feats, centres, F):
    """feats [nw, C, F] at relative centres -> [5, C, 2F] (mean, SD per progress part), mask [5]."""
    C = feats.shape[1]
    out = np.full((N_SEG, C, 2 * F), np.nan, np.float32)
    msk = np.zeros(N_SEG, bool)
    b = np.minimum((centres * N_SEG).astype(int), N_SEG - 1)
    for k in range(N_SEG):
        v = feats[b == k]
        v = v[np.isfinite(v).any((1, 2))] if len(v) else v
        if len(v):
            out[k, :, :F] = np.nanmean(v, 0)
            out[k, :, F:] = np.nanstd(v, 0) if len(v) > 1 else 0.0
            msk[k] = True
    return out, msk


def trial_windows(eeg_path, emg_path, odd_file=None):
    from scipy import signal
    try:
        Xe, cq, fe = R7.load_eeg_cq(Path(eeg_path))
        m = RT.load_emg(Path(emg_path))
        if m is None:
            return {"error": "EMG unreadable"}
        Xm, _, fm = m
        Xm = np.nan_to_num(np.asarray(Xm, float))
        gap = None
        if odd_file:                                    # sensor at another rate: own samples, cut by timestamp
            Xm, gap = _apply_odd(Xm, fm, odd_file)
        dur = min(len(Xe) / fe, len(Xm) / fm)
        if dur < 2.0 or Xm.shape[1] != 10:
            return {"error": "shorter than 2 s or not 10 EMG channels"}
        Xe, cq, Xm = Xe[:int(dur * fe)], cq[:int(dur * fe)], Xm[:int(dur * fm)]
        if gap is not None:
            from scipy.ndimage import binary_dilation
            gap = binary_dilation(gap[:len(Xm)], structure=np.ones((2 * int(GAP_PAD * fm) + 1, 1), bool))
        Ye, info = R7.clean_eeg(Xe, cq, fe)
        Xm = Xm - Xm.mean(0, keepdims=True)
        Xm = signal.sosfiltfilt(signal.butter(4, [20.0, min(450.0, 0.45 * fm)], btype="band", fs=fm, output="sos"), Xm, axis=0)
        if fm > 130:
            b, a = signal.iirnotch(60.0, 30.0, fs=fm)
            Xm = signal.filtfilt(b, a, Xm, axis=0)
        _, env_all = R5._emg_part(Xm, fm)
        if gap is not None and gap.any():                               # rest threshold from covered samples only
            nw_, nh_ = max(int(0.25 * fm), 8), max(int(0.05 * fm), 1)
            st_ = np.arange(0, max(len(Xm) - nw_, 0) + 1, nh_)[:len(env_all)]
            cs_ = np.vstack([np.zeros((1, gap.shape[1])), np.cumsum(gap, 0)])
            fg = (cs_[np.minimum(st_ + nw_, len(gap))] - cs_[st_]) > 0
            env_all = np.where(fg, np.nan, env_all)
            floor = 2.0 * np.nanpercentile(np.where(np.isfinite(env_all).any(0), env_all, 0.0), 5, 0)
        else:
            floor = 2.0 * np.percentile(env_all, 5, 0)                 # rest threshold of this trial
        good = np.isfinite(Ye).all(0)
        E, M, mE, mM, nwin = [], [], [], [], []
        for w in SCALES:
            we = _windows(Ye, fe, w)
            ptp = np.array([np.ptp(Ye[a:b][:, good], 0) if good.any() else np.zeros(1) for a, b in we])
            lim = np.maximum(250.0, 5 * np.median(ptp, 0))
            fe_l = []
            for (a, b), p in zip(we, ptp):
                if good.any() and (p > lim).any():
                    fe_l.append(np.full((14, 14), np.nan, np.float32))      # artifact window
                else:
                    fe_l.append(R7.eeg_part_features(Ye[a:b], fe)[0])
            ce = np.array([(a + b) / 2 / len(Ye) for a, b in we])
            e, me_ = _bin(np.stack(fe_l), ce, 14)
            wm = _windows(Xm, fm, w)
            fm_l = []
            for a, b in wm:
                F, env = R5._emg_part(Xm[a:b], fm)
                F[:, 4] = (env < floor[None, :]).mean(0)
                if gap is not None:
                    F[gap[a:b].any(0)] = np.nan                         # odd-rate sensor without samples here
                fm_l.append(F)
            cm = np.array([(a + b) / 2 / len(Xm) for a, b in wm])
            g, mm_ = _bin(np.stack(fm_l), cm, 8)
            E.append(e)
            M.append(g)
            mE.append(me_)
            mM.append(mm_)
            nwin.append(len(we))
        return {"eeg": np.stack(E), "emg": np.stack(M), "mE": np.stack(mE), "mM": np.stack(mM),
                "eeg_usable": bool(info["usable"]), "dur": dur, "nwin": nwin}
    except Exception as ex:
        return {"error": f"{type(ex).__name__}: {ex}"}


def _tw(p):
    return trial_windows(*p)


def extract(keys, s, args, out: Path, jobs):
    cache = out / "window_features.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if list(z["keys"]) == [str(k) for k in keys]:
            log.info("window features loaded from %s", cache)
            return {k: z[k] for k in z.files}
    tdir = out / "trials"
    tdir.mkdir(exist_ok=True)
    paths, miss = R5.locate(keys, s, Path(args.manifest), Path(args.raw_root))
    odd, odd_line = odd_rate_stage(paths, s, out, jobs)
    log.info(odd_line)
    hit = {i for i in range(len(keys)) if paths[i][1] and (_odd_info(paths[i][1]) or {}).get("odd")}
    reuse = Path(getattr(args, "reuse_trials", "") or "")
    n_reused = 0
    if str(reuse) not in ("", ".") and reuse.is_dir() and (reuse.parent / "window_features.npz").exists():
        old = np.load(reuse.parent / "window_features.npz", allow_pickle=True)
        if list(old["keys"]) == [str(k) for k in keys]:                # same trials in the same order
            import shutil
            for i in range(len(keys)):
                src, dst = reuse / f"{i:04d}.pkl", tdir / f"{i:04d}.pkl"
                if i not in hit and src.exists() and not dst.exists():
                    shutil.copyfile(src, dst)                           # unaffected trial: same code path, same result
                    n_reused += 1
        else:
            log.warning("%s lists other trials: nothing reused", reuse.parent / "window_features.npz")
    if n_reused:
        log.info("reused %d unaffected trials from %s", n_reused, reuse)
    todo = [(i, (p[0], p[1], odd.get(i))) for i, p in enumerate(paths) if p[0] is not None and p[1] is not None
            and not (tdir / f"{i:04d}.pkl").exists()]
    log.info("window features: %d trials to read (%d cached, %d without raw files)", len(todo),
             sum((tdir / f"{i:04d}.pkl").exists() for i in range(len(keys))), miss)
    t0 = time.time()
    if todo:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            for n, (i, r) in enumerate(zip([i for i, _ in todo], ex.map(_tw, [p for _, p in todo], chunksize=2)), 1):
                pickle.dump(r, open(tdir / f"{i:04d}.pkl", "wb"))
                if n % 50 == 0 or n == len(todo):
                    el = (time.time() - t0) / 60
                    log.info("read %d/%d trials (%.0f min, ~%.0f min left)", n, len(todo), el, el / n * (len(todo) - n))
    S = len(SCALES)
    eeg = np.full((len(keys), S, N_SEG, 14, 28), np.nan, np.float32)
    emg = np.full((len(keys), S, N_SEG, 10, 16), np.nan, np.float32)
    mE = np.zeros((len(keys), S, N_SEG), bool)
    mM = np.zeros((len(keys), S, N_SEG), bool)
    ok, eeg_ok, dur = np.zeros(len(keys), bool), np.zeros(len(keys), bool), np.full(len(keys), np.nan)
    nwin = np.zeros((len(keys), S), int)
    errs = []
    for i in range(len(keys)):
        f = tdir / f"{i:04d}.pkl"
        if not f.exists():
            continue
        r = pickle.load(open(f, "rb"))
        if "error" in r:
            errs.append((keys[i], r["error"]))
            continue
        eeg[i], emg[i], mE[i], mM[i] = r["eeg"], r["emg"], r["mE"], r["mM"]
        ok[i], eeg_ok[i], dur[i], nwin[i] = True, r["eeg_usable"], r["dur"], r["nwin"]
    np.savez(cache, keys=np.array([str(k) for k in keys]), eeg=eeg, emg=emg, mE=mE, mM=mM, ok=ok, eeg_ok=eeg_ok,
             dur=dur, nwin=nwin)
    with open(out / "data_report_final.md", "w", encoding="utf-8") as fh:
        fh.write(f"# Window features\n\n{odd_line}\n\ntrials read: {int(ok.sum())} of {len(keys)}; usable EEG: {int(eeg_ok.sum())}; "
                 f"task duration median {np.nanmedian(dur):.1f} s (range {np.nanmin(dur):.1f}-{np.nanmax(dur):.1f})\n\n"
                 "| window (s) | " + " | ".join(str(w) for w in SCALES) + " |\n|---|" + "---|" * S + "\n"
                 "| median windows per trial | " + " | ".join(f"{np.median(nwin[ok, j]):.0f}" for j in range(S)) + " |\n"
                 "| EEG windows kept (artifact-free part bins) | " + " | ".join(f"{mE[ok, j].mean():.0%}" for j in range(S)) + " |\n")
        if errs:
            fh.write(f"\nUnreadable trials ({len(errs)}): " + "; ".join(f"{k} ({e})" for k, e in errs[:15]) + "\n")
    return dict(keys=keys, eeg=eeg, emg=emg, mE=mE, mM=mM, ok=ok, eeg_ok=eeg_ok, dur=dur, nwin=nwin)


def prepare_tensors(D, Wf, v7_dir: Path):
    """Channel order to sensor order (emg_channel_order.csv), within-participant z per scale x channel x feature,
    masks [n, S, 5, C]."""
    s = D["s"]
    emg, eeg = Wf["emg"].copy(), Wf["eeg"].copy()
    f = v7_dir / "emg_channel_order.csv"
    if f.exists():
        for _, r in pd.read_csv(f).iterrows():
            toks = str(r["task column order (sensor numbers)"]).split()
            nums = [int(t) if t.isdigit() else None for t in toks]
            if len(nums) == 10 and sorted(n for n in nums if n) == list(range(1, 11)):
                perm = [nums.index(k) for k in range(1, 11)]
                i = s == str(r["worker"])
                emg[i] = emg[i][:, :, :, perm, :]
    eeg[~(Wf["ok"] & Wf["eeg_ok"])] = np.nan
    emg[~Wf["ok"]] = np.nan

    def z(A):
        for p in np.unique(s):
            i = s == p
            mu = np.nanmean(A[i], (0, 2))                                 # [S, C, F]
            sd = np.nanstd(A[i], (0, 2))
            A[i] = (A[i] - mu[None, :, None]) / np.where(sd > 1e-9, sd, 1.0)[None, :, None]
        m = np.isfinite(A).all(-1)
        return np.nan_to_num(A).astype(np.float32), m
    D["EMGw"], D["mEMGw"] = z(emg)
    D["EEGw"], D["mEEGw"] = z(eeg)
    reps = D["rep"].astype(np.float32)
    D["CTX"] = np.c_[np.eye(len(D["acts"]))[D["a_idx"]], D["exo"], (D["tmin"] - D["tmin"].mean()) / D["tmin"].std(),
                     (reps - 2) / 1.0].astype(np.float32)
    # session order and gaps (minutes) for the accumulation memory
    prev_gap = np.zeros(len(s), np.float32)
    order = {}
    for p in np.unique(s):
        i = np.where(s == p)[0]
        o = i[np.argsort(D["tmin"][i], kind="stable")]
        order[p] = o
        g = np.diff(D["tmin"][o], prepend=np.nan)
        prev_gap[o] = np.nan_to_num(g, nan=-1.0)
    D["order"], D["gap"] = order, prev_gap
    return D


# ================================================================== model
def _torch():
    import torch
    return torch


def build(n_act, n_ctx, n_mark, n_workers, cfg, var):
    torch = _torch()
    nn = torch.nn
    d, h, dr = cfg["d"], cfg["heads"], cfg["dropout"]
    S = len(var["scales"])

    class GradRev(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x.view_as(x)

        @staticmethod
        def backward(ctx, g):
            return -g

    class Modality(nn.Module):
        def __init__(self, C, F):
            super().__init__()
            self.proj = nn.Sequential(nn.Linear(F, d), nn.GELU(), nn.Linear(d, d))
            self.chan = nn.Parameter(torch.randn(C, d) * 0.1)
            self.scale = nn.Parameter(torch.randn(S, d) * 0.1)
            self.sq = nn.Linear(d, 1)                                     # scale attention
            self.tconv = nn.Conv1d(d, d, 3, padding=1, groups=d)
            self.mix = nn.Linear(2 * d, d)
            self.att = nn.MultiheadAttention(d, h, dropout=dr, batch_first=True)
            self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
            self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dr), nn.Linear(2 * d, d))
            self.drop = nn.Dropout(dr)

        def forward(self, x, m):                                          # x [B, S, P, C, F], m [B, S, P, C]
            B, S_, P, C, _ = x.shape
            t = self.proj(x) + self.chan[None, None, None] + self.scale[None, :, None, None]
            a = self.sq(t).squeeze(-1).masked_fill(~m, -1e4)              # [B, S, P, C]
            w = torch.softmax(a, 1) * m.any(1, keepdim=True)
            t = (w[..., None] * t).sum(1)                                 # [B, P, C, d]
            mpc = m.any(1)                                                # [B, P, C]
            t = self.drop(t) * mpc[..., None]
            t = t.permute(0, 2, 3, 1).reshape(B * C, d, P)
            t = (t + self.tconv(t)).reshape(B, C, d, P)
            wp = mpc.permute(0, 2, 1)[:, :, None, :].float()
            lvl = (t * wp).sum(-1) / wp.sum(-1).clamp(min=1)
            idx = torch.arange(P)
            first = torch.where(mpc.permute(0, 2, 1), idx, P).min(-1).values.clamp(max=P - 1)
            last = torch.where(mpc.permute(0, 2, 1), idx, -1).max(-1).values.clamp(min=0)
            g = lambda k: torch.gather(t, 3, k[:, :, None, None].expand(B, C, d, 1)).squeeze(-1)
            tok = self.mix(torch.cat([lvl, g(last) - g(first)], -1))      # level + within-trial change
            cm = mpc.any(1)
            safe = cm | ~cm.any(1, keepdim=True)
            tok = tok * cm[..., None]
            a2, _ = self.att(tok, tok, tok, key_padding_mask=~safe)
            tok = self.n1(tok + a2)
            return self.n2(tok + self.ff(tok)), cm

    class Pool(nn.Module):
        def __init__(self):
            super().__init__()
            self.q = nn.Linear(d, 1)

        def forward(self, tok, cm):
            a = self.q(tok).squeeze(-1).masked_fill(~cm, -1e4)
            return (torch.softmax(a, -1)[..., None] * tok).sum(1)

    class TEEM(nn.Module):
        def __init__(self):
            super().__init__()
            self.v = var
            ue, ug = var["emg"], var["eeg"]
            if ue:
                self.me, self.pe, self.pe0 = Modality(10, 16), Pool(), Pool()
            if ug:
                self.mg, self.pg, self.pg0 = Modality(14, 28), Pool(), Pool()
            if var["cross"]:
                self.xa_eg = nn.MultiheadAttention(d, h, dropout=dr, batch_first=True)
                self.xa_ge = nn.MultiheadAttention(d, h, dropout=dr, batch_first=True)
                self.ng, self.ne = nn.LayerNorm(d), nn.LayerNorm(d)
            if var["ctx"]:
                self.cenc = nn.Sequential(nn.Linear(n_ctx, d), nn.GELU(), nn.Linear(d, d))
                self.clin = nn.Linear(n_ctx, 3)
                if var["film"]:
                    for nm in ("fe", "fg"):
                        lin = nn.Linear(d, 2 * d)
                        nn.init.zeros_(lin.weight)
                        nn.init.zeros_(lin.bias)
                        setattr(self, nm, lin)
            n_sig = ue + ug
            mark = var["marker"] and n_mark > 0
            k = d * (n_sig + (1 if var["cross"] else 0) + (1 if var["ctx"] else 0)) + (n_mark if mark else 0)
            self.body = nn.Sequential(nn.Linear(max(k, 1), 2 * d), nn.GELU(), nn.Dropout(dr), nn.Linear(2 * d, d), nn.GELU())
            if var["memory"]:
                M = cfg["mem"]
                self.mu = nn.Linear(d, M)
                self.log_tau = nn.Parameter(torch.log(torch.linspace(5.0, 60.0, M)))   # minutes
                self.mo = nn.Linear(M, d)
            self.head = nn.Linear(d, 3)                                   # VAS, Borg, work
            self.gate = nn.Parameter(torch.zeros(3)) if var["ctx"] and n_sig else None
            self.act = nn.Linear(d * n_sig, n_act) if n_sig else None
            self.adv = nn.Linear(d, n_workers)
            self.n_act, self.mark = n_act, mark

        def forward(self, xe, me, xg, mg, cv, mk, seq=None, de=None, dg=None):
            v = self.v
            B = cv.shape[0]
            raw, parts = [], []
            if v["emg"]:
                te, ce = self.me(xe, me)
                h0 = self.pe0(te, ce)
                raw.append(h0 if de is None else h0 * (~de)[:, None])
            if v["eeg"]:
                tg, cg = self.mg(xg, mg)
                h0 = self.pg0(tg, cg)
                raw.append(h0 if dg is None else h0 * (~dg)[:, None])
            logit = self.act(torch.cat(raw, -1)) if self.act is not None else torch.zeros(B, self.n_act)
            if v["ctx"]:
                c = self.cenc(cv)
                if v["film"]:
                    if v["emg"]:
                        g, b = self.fe(c).chunk(2, -1)
                        te = te * (1 + g[:, None]) + b[:, None]
                    if v["eeg"]:
                        g, b = self.fg(c).chunk(2, -1)
                        tg = tg * (1 + g[:, None]) + b[:, None]
            if v["cross"]:
                ce2 = ce if de is None else ce & ~de[:, None]
                cg2 = cg if dg is None else cg & ~dg[:, None]
                se, sg = ce2 | ~ce2.any(1, keepdim=True), cg2 | ~cg2.any(1, keepdim=True)
                ag, _ = self.xa_eg(tg, te, te, key_padding_mask=~se)
                ae, _ = self.xa_ge(te, tg, tg, key_padding_mask=~sg)
                tg = self.ng(tg + ag * ce2.any(1, keepdim=True)[..., None])
                te = self.ne(te + ae * cg2.any(1, keepdim=True)[..., None])
            if v["emg"]:
                he = self.pe(te, ce)
                parts.append(he if de is None else he * (~de)[:, None])
            if v["eeg"]:
                hg = self.pg(tg, cg)
                parts.append(hg if dg is None else hg * (~dg)[:, None])
            if v["cross"]:
                parts.append(parts[0] * parts[1])
            if v["ctx"]:
                parts.append(c)
            if self.mark:
                parts.append(mk)
            z = self.body(torch.cat(parts, -1) if parts else torch.zeros(B, 1))
            if v["memory"] and seq is not None:
                z = z + self.mo(self._memory(self.mu(z), seq))
            o = self.head(z)
            if v["ctx"]:
                base = self.clin(cv)
                o = base + (torch.nn.functional.softplus(self.gate + 1.0) * o if self.gate is not None else o)
            return o, logit, self.adv(GradRev.apply(z))

        def _memory(self, u, seq):
            """seq = (idx [W, L] local rows, -1 = pad; gap [W, L] minutes since previous trial, <0 = first)."""
            idx, gap = seq
            W, L = idx.shape
            tau = torch.exp(self.log_tau)
            m = torch.zeros(W, u.shape[1])
            states = []
            for l in range(L):
                valid = idx[:, l] >= 0
                ul = u[idx[:, l].clamp(min=0)]
                a = torch.where((gap[:, l] >= 0)[:, None], torch.exp(-gap[:, l].clamp(min=0)[:, None] / tau), torch.zeros(1))
                mn = a * m + (1 - a) * ul
                m = torch.where(valid[:, None], mn, m)
                states.append(m)
            st = torch.stack(states, 1)                                   # [W, L, M]
            out = torch.zeros_like(u)
            flat = idx.reshape(-1)
            keep = flat >= 0
            return out.index_copy(0, flat[keep], st.reshape(-1, u.shape[1])[keep])

    return TEEM()


# ================================================================== training
def _pairs(y, s, cell, rows, thr):
    return RSI.pairs(y, s, cell, rows, thr)


def train_one(D, MK, tr_workers, seed, var, cfg):
    torch = _torch()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    s = D["s"]
    W = np.array(sorted(tr_workers))
    val_w = rng.choice(W, cfg["val_workers"], replace=False)
    fit_w = np.array([w for w in W if w not in set(val_w)])
    widx = {w: i for i, w in enumerate(W)}
    si = [SCALES.index(w) for w in var["scales"]]
    T = torch.as_tensor
    XE, ME = T(D["EMGw"][:, si]), T(D["mEMGw"][:, si])
    XG, MG = T(D["EEGw"][:, si]), T(D["mEEGw"][:, si])
    CV, MKt = T(D["CTX"]), T(MK.astype(np.float32))
    ACT = T(D["a_idx"]).long()
    WK = T(np.array([widx.get(w, 0) for w in s])).long()
    thr = {r: SI.GAP * float(np.nanstd(D["Y"][r])) for r in RATINGS}
    allc = np.array(s, dtype=object)
    has_sig = var["emg"] or var["eeg"]
    both = var["emg"] and var["eeg"]
    net = build(len(D["acts"]), CV.shape[1], MK.shape[1], len(W), cfg, var)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    ema = {k: v.detach().clone() for k, v in net.state_dict().items()}
    sp = torch.nn.functional.softplus

    def batch(workers):
        rows = np.concatenate([D["order"][w] for w in workers])          # session order inside each participant
        pos = {g: i for i, g in enumerate(rows)}
        L = max(len(D["order"][w]) for w in workers)
        idx = -np.ones((len(workers), L), int)
        gap = -np.ones((len(workers), L), np.float32)
        for a, w in enumerate(workers):
            o = D["order"][w]
            idx[a, :len(o)] = [pos[g] for g in o]
            gap[a, :len(o)] = D["gap"][o]
        return rows, pos, (T(idx), T(gap))

    def lp(rows, pos, y, cell, th):
        a, b = _pairs(y, s, cell, rows, th)
        return np.array([pos[x] for x in a], int), np.array([pos[x] for x in b], int)

    def fwd(rows, seq, de=None, dg=None):
        i = T(rows)
        return net(XE[i], ME[i], XG[i], MG[i], CV[i], MKt[i], seq, de, dg)

    vrows, vpos, vseq = batch(list(val_w))
    VP = {r: lp(vrows, vpos, D["Y"][r], allc, thr[r]) for r in RATINGS}
    best, best_state, wait = -1.0, None, 0
    nb = min(cfg["batch_workers"], len(fit_w))
    for step in range(cfg["steps"]):
        net.train()
        ws = list(rng.choice(fit_w, nb, replace=False))
        rows, pos, seq = batch(ws)
        u = torch.rand(len(rows))
        de = (u < cfg["moddrop"] / 2) if both else None
        dg = ((u >= cfg["moddrop"] / 2) & (u < cfg["moddrop"])) if both else None
        o, logit, adv = fwd(rows, seq, de, dg)
        loss = 0.0
        for j, r in enumerate(RATINGS):
            a, b = lp(rows, pos, D["Y"][r], allc, thr[r])
            if len(a):
                loss = loss + sp(-(o[a, j] - o[b, j])).mean()
            if var["aux"]:
                a, b = lp(rows, pos, D["Y"][r], D["cellT"], thr[r])
                if len(a):
                    loss = loss + cfg["w_within"] * sp(-(o[a, j] - o[b, j])).mean()
        if var["aux"]:
            a, b = lp(rows, pos, D["rep"], D["cellR"], 0.5)
            if len(a):
                loss = loss + cfg["w_work"] * sp(-(o[a, 2] - o[b, 2])).mean()
            it = T(rows)
            if has_sig:
                loss = loss + cfg["w_act"] * torch.nn.functional.cross_entropy(logit, ACT[it])
            loss = loss + cfg["w_adv"] * torch.nn.functional.cross_entropy(adv, WK[it])
        if not torch.is_tensor(loss) or not torch.isfinite(loss):
            continue
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for k_, v_ in net.state_dict().items():
                if v_.dtype.is_floating_point:
                    ema[k_].mul_(cfg["ema"]).add_(v_.detach(), alpha=1 - cfg["ema"])
                else:
                    ema[k_].copy_(v_)
        if step % 10 == 9:
            cur = {k_: v_.clone() for k_, v_ in net.state_dict().items()}
            net.load_state_dict(ema)
            net.eval()
            with torch.no_grad():
                ov = fwd(vrows, vseq)[0].numpy()
            net.load_state_dict(cur)
            crit = np.mean([np.mean(ov[VP[r][0], j] > ov[VP[r][1], j]) for j, r in enumerate(RATINGS) if len(VP[r][0])])
            if crit > best + 1e-4:
                best, wait = crit, 0
                best_state = {k_: v_.clone() for k_, v_ in ema.items()}
            else:
                wait += 10
                if wait >= cfg["patience"]:
                    break
    net.load_state_dict(best_state if best_state is not None else ema)
    net.eval()
    return net, best


def predict(net, D, workers):
    torch = _torch()
    out = {}
    with torch.no_grad():
        for w in workers:
            rows = D["order"][w]
            pos = {g: i for i, g in enumerate(rows)}
            seq = (torch.as_tensor(np.array([[pos[g] for g in rows]])), torch.as_tensor(D["gap"][rows][None]))
            si = [SCALES.index(x) for x in net.v["scales"]]
            T = torch.as_tensor
            o, lg, _ = net(T(D["EMGw"][rows][:, si]), T(D["mEMGw"][rows][:, si]), T(D["EEGw"][rows][:, si]),
                           T(D["mEEGw"][rows][:, si]), T(D["CTX"][rows]), T(_G["MK"][w][rows].astype(np.float32)), seq)
            out[w] = (rows, o.numpy(), torch.softmax(lg, -1).numpy())
    return out


_G = {}


def _init(D, MK):
    _torch().set_num_threads(1)
    _G.update(D=D, MK=MK)


def _task(v, var, p, seed):
    D, MK = _G["D"], _G["MK"]
    t0 = time.time()
    W = [w for w in np.unique(D["s"]) if w != p]
    net, best = train_one(D, MK[p], W, int(seed), var, CFG)
    rows, o, pa = predict(net, D, [p])[p]
    return v, p, seed, rows, o, pa, best, time.time() - t0


def _valid(f):
    if not f.exists():
        return False
    try:
        q = pickle.load(open(f, "rb"))
        return bool(np.isfinite(q["o"]).all())
    except Exception:
        return False


# ================================================================== evaluation
def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for k, i in enumerate(o):
        run = max(run, min(1.0, (len(p) - k) * p[i]))
        adj[i] = run
    return adj


def auroc(sc, y, s, cell=None):
    return SI.per_subject(np.asarray(sc, float), y, s, cell=cell)


def ci(v):
    lo, hi = SI.boot_ci(v)
    return f"{v.mean():.3f} [{lo:.3f}, {hi:.3f}]"


def ensemble(out, v, n, s, seeds):
    acc, pa, cnt = np.zeros((n, 3)), None, np.zeros(n)
    k = 0
    for p in np.unique(s):
        for sd in seeds:
            f = out / "folds" / f"{v}__{p}__{sd}.pkl"
            if _valid(f):
                q = pickle.load(open(f, "rb"))
                o = q["o"]
                acc[q["rows"]] += (o - o.mean(0)) / (o.std(0) + 1e-9)
                if pa is None:
                    pa = np.zeros((n, q["pa"].shape[1]))
                pa[q["rows"]] += q["pa"]
                cnt[q["rows"]] += 1
                k += 1
    if (cnt == 0).any():
        return None, None, k
    return acc / cnt[:, None], pa, k


# ================================================================== main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser("run_final")
    ap.add_argument("--channel-dir", default="./channel_fusion")
    ap.add_argument("--v7-dir", default="./pipeline_v7")
    ap.add_argument("--manifest", default="cdfn_v9_data/v9_manifest.csv")
    ap.add_argument("--raw-root", default="Raw Dataset")
    ap.add_argument("--plain", default="./baselines_plain/scores_plain.csv")
    ap.add_argument("--out-dir", default="./final_v2")
    ap.add_argument("--reuse-trials", default="./final/trials",
                    help="per-trial window features of the previous run; trials without an odd-rate EMG sensor are "
                         "copied (identical code path), the others are recomputed")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--seeds-ablation", type=int, default=5)
    ap.add_argument("--seeds-window", type=int, default=3)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--jobs", type=int, default=0)
    ap.add_argument("--only", default="", help="comma list of runs (default: all); e.g. proposed")
    ap.add_argument("--data-only", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, datefmt="%H:%M:%S", format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    out = Path(args.out_dir)
    (out / "folds").mkdir(parents=True, exist_ok=True)
    jobs = args.jobs if args.jobs > 0 else max((os.cpu_count() or 2) - 1, 1)
    D = RSI.prepare(Path(args.channel_dir), Path(args.v7_dir))           # labels, cells, context, v7 group features
    s, n = D["s"], len(D["s"])
    keys = D["d"]["trial_key"].astype(str).to_numpy()
    Wf = extract(keys, s, args, out, jobs)
    if args.data_only:
        return 0
    D = prepare_tensors(D, Wf, Path(args.v7_dir))
    _, _, sel_store = RSI.marker_scores(D, args.k)                        # markers chosen without each participant
    MK = RSI.marker_inputs(D, sel_store, args.k)
    runs = {}
    for v, ch in ABL.items():
        runs[v] = (dict(FULL, **ch), args.seeds if v == "proposed" else args.seeds_ablation)
    for v, ch in WIN.items():
        runs[v] = (dict(FULL, **ch), args.seeds_window)
    if args.only:
        runs = {v: runs[v] for v in args.only.split(",") if v in runs}
    seeds_of = {v: [1337 + i for i in range(k)] for v, (_, k) in runs.items()}
    todo = [(v, runs[v][0], p, sd) for v in runs for sd in seeds_of[v] for p in np.unique(s)
            if not _valid(out / "folds" / f"{v}__{p}__{sd}.pkl")]
    log.info("%d runs, %d trainings to do on %d processes", len(runs), len(todo), jobs)
    if todo:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor, as_completed
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=jobs, mp_context=mp.get_context("spawn"), initializer=_init,
                                 initargs=(D, MK)) as ex:
            futs = [ex.submit(_task, *t) for t in todo]
            for k_, fu in enumerate(as_completed(futs), 1):
                v, p, sd, rows, o, pa, best, sec = fu.result()
                pickle.dump({"rows": rows, "o": o, "pa": pa, "best": best}, open(out / "folds" / f"{v}__{p}__{sd}.pkl", "wb"))
                if k_ % 25 == 0 or k_ == len(todo):
                    el = (time.time() - t0) / 60
                    log.info("%d/%d trainings, %.0f min, ~%.0f min left", k_, len(todo), el, el / k_ * (len(todo) - k_))

    # ---------------------------------------------------------------- scores
    Y = D["Y"]
    S, PA, NM = {}, {}, {}
    for v in runs:
        sc, pa, k = ensemble(out, v, n, s, seeds_of[v])
        if sc is not None:
            S[v], PA[v], NM[v] = sc[:, :2], pa, k
    ref = {}
    d = D["d"]
    if "score__ctx_logged__VAS" in d:
        ref["ctx_logged"] = np.c_[d["score__ctx_logged__VAS"], d["score__ctx_logged__Borg"]]
    plain = Path(args.plain)
    if plain.exists():
        q = pd.read_csv(plain)
        if (q["trial_key"].astype(str).to_numpy() == keys).all():
            for m, _, _ in BASE_ROWS:
                if f"score__{m}__VAS" in q:
                    ref[m] = np.c_[q[f"score__{m}__VAS"], q[f"score__{m}__Borg"]]
        else:
            log.warning("%s lists the trials in a different order: baselines skipped", plain)
    else:
        log.warning("%s not found: baselines skipped", plain)
    sdf = pd.DataFrame({"participant": s, "trial_key": keys, "y_VAS": Y["VAS"], "y_Borg": Y["Borg"]})
    for v, sc in {**ref, **S}.items():
        sdf[f"score__{v}__VAS"], sdf[f"score__{v}__Borg"] = sc[:, 0], sc[:, 1]
    sdf.to_csv(out / "scores_final.csv", index=False)
    if "proposed" not in S:
        log.warning("proposed model not complete")
        return 0
    PW = {v: {r: auroc(sc[:, j], Y[r], s) for j, r in enumerate(RATINGS)} for v, sc in {**ref, **S}.items()}
    PT = {v: {r: auroc(sc[:, j], Y[r], s, D["cellT"]) for j, r in enumerate(RATINGS)} for v, sc in {**ref, **S}.items()}
    md = ["# Final results (TEEM)\n",
          f"AUROC = within-participant pairwise AUROC (Eq. 10; pairs >= {SI.GAP} SD), leave-one-participant-out, mean "
          f"over {len(np.unique(s))} workers [95% bootstrap CI]. Within-activity = Eq. 10 restricted to pairs of the same activity. "
          "Δ = proposed − model (per worker); p = Wilcoxon signed-rank, Holm-corrected over the baselines.\n"]

    def comp(a, b, r, src):
        x, y_ = src[a][r], src[b][r]
        k = x.index.intersection(y_.index)
        dd = x[k] - y_[k]
        return dd.mean(), int((dd > 0).sum()), len(k), SI.wil(dd.to_numpy())

    # Table 2
    rows = []
    for m, lab, grp in BASE_ROWS + [("ctx_logged", "Task context only (no signals)", "Reference"),
                                    ("proposed", LABEL["proposed"], "Proposed")]:
        if m not in PW:
            continue
        row = {"group": grp or "", "model": lab}
        for r in RATINGS:
            row[f"{r} AUROC"] = ci(PW[m][r])
            row[f"{r} within-activity"] = f"{PT[m][r].mean():.3f}"
            if m != "proposed":
                dm, nb, nn_, p = comp("proposed", m, r, PW)
                row[f"{r} Δ"], row[f"{r} better"], row[f"{r} p"] = f"{dm:+.3f}", f"{nb}/{nn_}", p
        rows.append(row)
    T2 = pd.DataFrame(rows)
    for r in RATINGS:
        k = T2[f"{r} p"].notna() & T2["model"].isin([b for _, b, _ in BASE_ROWS])
        if k.any():
            T2.loc[k, f"{r} p (Holm)"] = holm(T2.loc[k, f"{r} p"].astype(float))
        T2[f"{r} p"] = T2[f"{r} p"].map(lambda x: SI.fmt_p(x) if isinstance(x, float) and np.isfinite(x) else "")
        if f"{r} p (Holm)" in T2:
            T2[f"{r} p (Holm)"] = T2[f"{r} p (Holm)"].map(lambda x: SI.fmt_p(x) if isinstance(x, float) and np.isfinite(x) else "")
    T2 = T2.fillna("")
    T2.to_csv(out / "table2_final.csv", index=False)
    md.append("## Table 2. Proposed model and baselines\n\nBaselines as published (signals only), retrained on the same "
              f"labels and folds. Proposed: ensemble of {NM.get('proposed', 0) // len(np.unique(s))} networks per held-out worker.\n\n"
              + SI.md_table(T2) + "\n")
    # Table 3 ablations
    rows = []
    for v in ABL:
        if v not in PW:
            continue
        row = {"model": LABEL[v]}
        for r in RATINGS:
            row[f"{r} AUROC"] = ci(PW[v][r])
            row[f"{r} within-activity"] = f"{PT[v][r].mean():.3f}"
            if v != "proposed":
                dm, nb, nn_, p = comp("proposed", v, r, PW)
                row[f"{r} Δ (proposed − variant)"], row[f"{r} better"], row[f"{r} p"] = f"{dm:+.3f}", f"{nb}/{nn_}", SI.fmt_p(p)
        rows.append(row)
    T3 = pd.DataFrame(rows).fillna("")
    T3.to_csv(out / "table3_ablation.csv", index=False)
    md.append("\n## Table 3. Ablation (one component removed at a time)\n\nAblation variants: ensembles of "
              f"{args.seeds_ablation} networks.\n\n" + SI.md_table(T3) + "\n")
    # Table 4 windows
    rows, curve = [], {r: [] for r in RATINGS}
    for w in SCALES:
        v = f"win_{w}s"
        if v not in PW:
            continue
        row = {"window (s)": w}
        for r in RATINGS:
            row[f"{r} AUROC"] = ci(PW[v][r])
            row[f"{r} within-activity"] = f"{PT[v][r].mean():.3f}"
            curve[r].append((w, PW[v][r].mean(), *SI.boot_ci(PW[v][r])))
        rows.append(row)
    row = {"window (s)": "multi-scale (1-10, proposed)"}
    for r in RATINGS:
        row[f"{r} AUROC"] = ci(PW["proposed"][r])
        row[f"{r} within-activity"] = f"{PT['proposed'][r].mean():.3f}"
    rows.append(row)
    T4 = pd.DataFrame(rows)
    T4.to_csv(out / "table4_windows.csv", index=False)
    md.append("\n## Table 4. Window length\n\nThe proposed model with a single window length (ensembles of "
              f"{args.seeds_window} networks) and with all lengths (multi-scale). Figure: fig_windows.png.\n\n"
              + SI.md_table(T4) + "\n")
    # window figure
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        if all(len(curve[r]) for r in RATINGS):
            fig, axes = plt.subplots(1, 2, figsize=(9, 3.3), sharey=True)
            for ax, r in zip(axes, RATINGS):
                c = np.array(curve[r])
                ax.fill_between(c[:, 0], c[:, 2], c[:, 3], color="#3b6fb6", alpha=0.15, lw=0)
                ax.plot(c[:, 0], c[:, 1], "-o", color="#3b6fb6", lw=2, ms=4, label="single window")
                ax.axhline(PW["proposed"][r].mean(), color="#c0392b", lw=1.5, ls="--", label="multi-scale (proposed)")
                if "ctx_logged" in PW:
                    ax.axhline(PW["ctx_logged"][r].mean(), color="#777", lw=1, ls=":", label="task context only")
                ax.set_xticks(SCALES)
                ax.set_xlabel("window length (s)", fontsize=9)
                ax.set_title(r, fontsize=10, loc="left")
                ax.spines[["top", "right"]].set_visible(False)
                ax.tick_params(labelsize=8)
            axes[0].set_ylabel("AUROC (Eq. 10)", fontsize=9)
            axes[1].legend(fontsize=8, frameon=False, loc="lower right")
            fig.tight_layout()
            fig.savefig(out / "fig_windows.png", dpi=200)
            plt.close(fig)
    except Exception as ex:
        log.warning("figure failed: %s", ex)
    # extras: task recognition, learned memory time constants are inside the nets (not saved); modality contribution
    if "proposed" in PA and PA["proposed"] is not None:
        acc = (PA["proposed"].argmax(1) == D["a_idx"]).mean()
        md.append(f"\nActivity recognised from the signals by the proposed network's auxiliary head (held-out "
                  f"workers): {acc:.3f} (chance {1 / len(D['acts']):.3f}).\n")
    (out / "final_results.md").write_text("\n".join(md), encoding="utf-8")
    log.info("written %s", out / "final_results.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
