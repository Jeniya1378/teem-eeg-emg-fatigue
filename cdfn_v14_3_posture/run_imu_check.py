"""Audit of the Delsys task files and their IMU channels (not a pipeline stage).

Stage 5 uses its Trigno header readers (trigno_header, first_last_rows, DATA_LINE) for the Sensor 8 repair.
"""
from __future__ import annotations

import argparse
import logging
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger("run_imu_check")
MUSCLE_OF_SENSOR = {1: "Left ES L", 2: "Right ES L", 3: "Left ES T", 4: "Right ES T", 5: "Left Ant D",
                    6: "Left Post D", 7: "Right Ant D", 8: "Right Post D", 9: "Left Biceps", 10: "Right Biceps"}
IMU_FEATS = ["ang_x_mean", "ang_y_mean", "ang_z_mean", "ang_x_sd", "ang_y_sd", "ang_z_sd", "log_acc_rms",
             "log_acc_p90", "log_jerk_rms", "log_gyro_rms", "log_gyro_p90", "move_freq", "moving_share",
             "intensity_change"]
FEAT_TEXT = {"ang_x_mean": "angle to x axis (posture)", "ang_y_mean": "angle to y axis (posture)",
             "ang_z_mean": "angle to z axis (posture)", "ang_x_sd": "angle variability x", "ang_y_sd": "angle variability y",
             "ang_z_sd": "angle variability z", "log_acc_rms": "movement intensity", "log_acc_p90": "peak movement",
             "log_jerk_rms": "jerk (smoothness)", "log_gyro_rms": "angular velocity", "log_gyro_p90": "peak angular velocity",
             "move_freq": "movement frequency", "moving_share": "share of time moving",
             "intensity_change": "intensity change start to end"}
HEAD_LINES, DATA_LINE = 8, 8


# ================================================================== Trigno header parsing
def _split(line):
    return [c.strip() for c in line.rstrip("\r\n").split(",")]


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def trigno_header(path: Path):
    """Parse lines 0-7 of a Trigno Discover CSV: date, collection length, and per sensor its columns and rates."""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        lines = [f.readline() for _ in range(HEAD_LINES)]
    if not lines[0] or "trigno" not in lines[0].lower():
        return None
    head = [_split(x) for x in lines]
    date = head[1][1] if len(head[1]) > 1 else ""
    length = _num(head[2][1]) if len(head[2]) > 1 else None
    names, modes, sig, rates = head[3], head[4], head[5], head[6]
    n = len(sig)
    names = names + [""] * (n - len(names))
    modes = modes + [""] * (n - len(modes))
    rates = rates + [""] * (n - len(rates))
    sensors, cur = [], None
    for j in range(n):
        if names[j]:
            cur = {"label": names[j], "mode": modes[j], "cols": {}, "fs": {}}
            sensors.append(cur)
        if cur is None:
            continue
        s = sig[j]
        is_t = bool(re.search(r"time series", s, re.IGNORECASE))
        m = re.match(r"^(EMG|ACC|GYRO)\s*([XYZ1-9])?", s, re.IGNORECASE)
        if not m:
            continue
        kind = m.group(1).upper()
        axis = (m.group(2) or "").upper()
        key = f"{kind}{axis if kind != 'EMG' else ''}{'_t' if is_t else ''}"
        cur["cols"][key] = j
        r = re.search(r"([\d.]+)\s*Hz", rates[j])
        if r and not is_t:
            cur["fs"][kind] = float(r.group(1))
    for sn in sensors:
        num = re.search(r"sensor\s*(\d+)", sn["label"], re.IGNORECASE)
        ser = re.search(r"\((\d+)\)", sn["label"])
        sn["number"] = int(num.group(1)) if num else None
        sn["serial"] = ser.group(1) if ser else None
        sn["has_imu"] = all(k in sn["cols"] for k in ("ACCX", "ACCY", "ACCZ"))
        sn["has_gyro"] = all(k in sn["cols"] for k in ("GYROX", "GYROY", "GYROZ"))
    return {"date": date, "length": length, "sensors": sensors, "ncols": n}


def first_last_rows(path: Path, ncols: int):
    """First data row and the last data row whose first column is filled (read from the file tail)."""
    with open(path, "rb") as f:
        for _ in range(DATA_LINE):
            f.readline()
        first = _split(f.readline().decode("utf-8", "replace"))
        f.seek(0, os.SEEK_END)
        size = f.tell()
        back = min(size, 1 << 20)
        f.seek(size - back)
        tail = f.read().decode("utf-8", "replace").splitlines()
    last = None
    for line in reversed(tail[1:] if back < size else tail):
        parts = _split(line)
        if parts and _num(parts[0]) is not None:
            last = parts
            break
    return first, last


def serial_map_of(headers):
    mp = {}
    for h in headers:
        for sn in h["sensors"]:
            if sn["number"] is not None and sn["serial"]:
                mp.setdefault(sn["serial"], sn["number"])
    return mp


def sensor_number(sn, smap):
    return sn["number"] if sn["number"] is not None else smap.get(sn["serial"])


# ================================================================== stage A: audit
def audit(paths, keys, out: Path):
    rows, headers = [], {}
    for k, p in zip(keys, paths):
        if p is None or not Path(p).exists():
            rows.append({"trial_key": k, "status": "missing"})
            continue
        h = trigno_header(Path(p))
        if h is None:
            rows.append({"trial_key": k, "status": "not a Trigno CSV"})
            continue
        headers[k] = h
        first, last = first_last_rows(Path(p), h["ncols"])
        ref = h["sensors"][0]
        t0 = _num(first[ref["cols"].get("EMG_t", 0)]) if first else None
        t1 = _num(last[ref["cols"].get("EMG_t", 0)]) if last else None
        fs_ref = ref["fs"].get("EMG")
        mixed, misal, imu_off, imu_empty, imu_any = [], [], [], 0, 0
        for sn in h["sensors"]:
            fe = sn["fs"].get("EMG")
            if fe and fs_ref and abs(fe - fs_ref) > 1:
                mixed.append(f"{sn['label']} {fe:.0f} Hz")
            et = _num(first[sn["cols"]["EMG_t"]]) if "EMG_t" in sn["cols"] and sn["cols"]["EMG_t"] < len(first) else None
            if et is not None and t0 is not None and abs(et - t0) > 0.5:
                misal.append(f"{sn['label']} starts {et:.1f} s")
            if sn["has_imu"]:
                imu_any += 1
                at = _num(first[sn["cols"]["ACCX_t"]]) if "ACCX_t" in sn["cols"] and sn["cols"]["ACCX_t"] < len(first) else None
                if at is None:
                    imu_empty += 1
                elif t0 is not None and abs(at - t0) > 1.0:
                    imu_off.append(at)
        rows.append({"trial_key": k, "status": "ok", "date": h["date"], "collection_s": h["length"],
                     "emg_start_s": t0, "emg_end_s": t1, "emg_fs": fs_ref, "sensors": len(h["sensors"]),
                     "sensors_with_imu": imu_any, "imu_empty_sensors": imu_empty,
                     "imu_start_s": float(np.median(imu_off)) if imu_off else None,
                     "imu_misaligned": bool(imu_off), "other_rate_sensors": "; ".join(mixed),
                     "misaligned_emg_sensors": "; ".join(misal)})
    A = pd.DataFrame(rows)
    A.to_csv(out / "audit_task_files.csv", index=False)
    return A, headers


# ================================================================== stage B: originals
def find_originals(root: Path, task_paths: set, cache: Path):
    if cache.exists():
        return pd.read_csv(cache)
    rows = []
    for p in root.rglob("*.csv"):
        if str(p.resolve()) in task_paths:
            continue
        try:
            with open(p, "r", encoding="utf-8", errors="replace") as f:
                if "trigno" not in f.readline().lower():
                    continue
            h = trigno_header(p)
            if h is None:
                continue
            first, _ = first_last_rows(p, h["ncols"])
            ref = h["sensors"][0]
            t0 = _num(first[ref["cols"].get("EMG_t", 0)]) if first else None
            rows.append({"path": str(p), "date": h["date"], "collection_s": h["length"], "first_emg_s": t0,
                         "imu_sensors": sum(s["has_imu"] for s in h["sensors"])})
        except Exception as ex:                                   # an unreadable file must not stop the scan
            log.debug("skip %s: %s", p, ex)
    O = pd.DataFrame(rows, columns=["path", "date", "collection_s", "first_emg_s", "imu_sensors"])
    O = O[(O["first_emg_s"].fillna(99) < 1.0)] if len(O) else O       # an original starts at the recording start
    O.to_csv(cache, index=False)
    return O


def match_originals(A, O):
    """task trial -> original path (same Date/Time header, collection long enough)."""
    m = {}
    byd = {d: g for d, g in O.groupby("date")} if len(O) else {}
    for r in A.itertuples():
        if r.status != "ok" or r.date not in byd:
            continue
        g = byd[r.date]
        g = g[g["collection_s"].fillna(0) >= (r.emg_end_s or 0) - 0.5]
        if len(g):
            m[r.trial_key] = g.sort_values("collection_s", ascending=False)["path"].iloc[0]
    return m


# ================================================================== stage C: IMU features
def imu_features(acc, gyr, fs):
    """acc [T, 3] in g, gyr [T, 3] in deg/s (or None) -> 14 features (see IMU_FEATS)."""
    from scipy import signal
    out = np.full(len(IMU_FEATS), np.nan)
    ok = np.isfinite(acc).all(1)
    acc = acc[ok]
    if len(acc) < max(int(2 * fs), 16):
        return out
    eps = 1e-9
    sos = signal.butter(2, min(0.5 / (fs / 2), 0.99), btype="low", output="sos")
    g = signal.sosfiltfilt(sos, acc, axis=0)
    u = g / (np.linalg.norm(g, axis=1, keepdims=True) + eps)
    ang = np.degrees(np.arccos(np.clip(u, -1, 1)))                  # angle between gravity and each sensor axis
    dyn = acc - g
    mag = np.linalg.norm(dyn, axis=1)
    jerk = np.linalg.norm(np.diff(dyn, axis=0), axis=1) * fs
    out[0:3] = ang.mean(0)
    out[3:6] = ang.std(0)
    out[6] = np.log10(np.sqrt(np.mean(mag ** 2)) + eps)
    out[7] = np.log10(np.percentile(mag, 90) + eps)
    out[8] = np.log10(np.sqrt(np.mean(jerk ** 2)) + eps)
    f, P = signal.welch(mag - mag.mean(), fs=fs, nperseg=int(min(len(mag), 10 * fs)))
    band = (f >= 0.2) & (f <= 5.0)
    out[11] = f[band][np.argmax(P[band])] if band.any() else np.nan
    q = max(len(mag) // 5, 1)
    out[13] = np.log10(np.sqrt(np.mean(mag[-q:] ** 2)) + eps) - np.log10(np.sqrt(np.mean(mag[:q] ** 2)) + eps)
    if gyr is not None:
        gyr = gyr[ok[:len(gyr)]] if len(gyr) == len(ok) else gyr
        gyr = gyr[np.isfinite(gyr).all(1)]
        if len(gyr) > 4:
            gm = np.linalg.norm(gyr, axis=1)
            out[9] = np.log10(np.sqrt(np.mean(gm ** 2)) + eps)
            out[10] = np.log10(np.percentile(gm, 90) + eps)
            out[12] = float(np.mean(gm > 20.0))
    return out


def _one_original(args):
    """Read the IMU columns of one original export once, cut every trial that belongs to it by time."""
    opath, trials, smap = args
    try:
        h = trigno_header(Path(opath))
        imu_s = [s for s in h["sensors"] if s["has_imu"]]
        if not imu_s:
            return {k: ("no IMU sensors in the original", None) for k, _, _ in trials}
        cols = sorted({s["cols"][c] for s in imu_s for c in
                       ("ACCX_t", "ACCX", "ACCY", "ACCZ", "GYROX_t", "GYROX", "GYROY", "GYROZ") if c in s["cols"]})
        fs_imu = max(s["fs"].get("ACC", 148.1481) for s in imu_s)
        nrows = int((h["length"] or 4000) * fs_imu) + 100            # IMU rows end long before the EMG rows
        df = pd.read_csv(opath, header=None, skiprows=DATA_LINE, usecols=cols, nrows=nrows, engine="c",
                         low_memory=False, on_bad_lines="skip")
        V = {c: pd.to_numeric(df[c], errors="coerce").to_numpy(float) for c in cols}
        res = {}
        for key, t0, t1 in trials:
            F = np.full((10, len(IMU_FEATS)), np.nan)
            for s in imu_s:
                num = sensor_number(s, smap)
                if num is None or not 1 <= num <= 10:
                    continue
                ta = V[s["cols"]["ACCX_t"]]
                k = (ta >= t0) & (ta <= t1)
                acc = np.c_[V[s["cols"]["ACCX"]][k], V[s["cols"]["ACCY"]][k], V[s["cols"]["ACCZ"]][k]]
                gyr = None
                if s["has_gyro"]:
                    tg = V[s["cols"]["GYROX_t"]] if "GYROX_t" in s["cols"] else ta
                    kg = (tg >= t0) & (tg <= t1)
                    gyr = np.c_[V[s["cols"]["GYROX"]][kg], V[s["cols"]["GYROY"]][kg], V[s["cols"]["GYROZ"]][kg]]
                F[num - 1] = imu_features(acc, gyr, s["fs"].get("ACC", fs_imu))
            res[key] = ("ok", F)
        return res
    except Exception as ex:
        return {k: (f"{type(ex).__name__}: {ex}", None) for k, _, _ in trials}


def extract_imu(A, match, smap, keys, out: Path, jobs):
    cache = out / "imu_features.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if list(z["keys"]) == list(keys):
            return z["imu"], z["ok"]
    win = {r.trial_key: (r.emg_start_s, r.emg_end_s) for r in A.itertuples() if r.status == "ok"}
    groups = {}
    for k, o in match.items():
        t0, t1 = win[k]
        if t0 is not None and t1 is not None:
            groups.setdefault(o, []).append((k, t0, t1))
    todo = [(o, tr, smap) for o, tr in groups.items()]
    log.info("IMU: %d originals hold %d trials", len(todo), sum(len(t) for _, t, _ in todo))
    R = {}
    t0 = time.time()
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        for n, res in enumerate(ex.map(_one_original, todo), 1):
            R.update(res)
            if n % 20 == 0 or n == len(todo):
                log.info("read %d/%d originals (%.1f min)", n, len(todo), (time.time() - t0) / 60)
    imu = np.full((len(keys), 10, len(IMU_FEATS)), np.nan, np.float32)
    ok = np.zeros(len(keys), bool)
    errs = {}
    for i, k in enumerate(keys):
        st, F = R.get(k, ("no original matched", None))
        if F is not None:
            imu[i], ok[i] = F, np.isfinite(F).any()
        else:
            errs[st] = errs.get(st, 0) + 1
    np.savez(cache, keys=np.array(list(keys)), imu=imu, ok=ok)
    if errs:
        log.info("trials without IMU features: %s", errs)
    return imu, ok


# ================================================================== stage C': salvage from the task files themselves
def _imu_columns(h):
    imu_s = [s for s in h["sensors"] if s["has_imu"]]
    cols = sorted({s["cols"][c] for s in imu_s for c in
                   ("ACCX_t", "ACCX", "ACCY", "ACCZ", "GYROX_t", "GYROX", "GYROY", "GYROZ") if c in s["cols"]})
    return imu_s, cols


def _salvage_recording(args):
    """All task files cut from ONE recording hold different time slices of its IMU (each row's IMU sample carries its
    own timestamp). Pool the slices, de-duplicate by time, and cut each trial's own window by timestamp."""
    files, trials, smap, min_cov = args
    try:
        streams = {}
        for p in files:
            h = trigno_header(Path(p))
            imu_s, cols = _imu_columns(h)
            if not cols:
                continue
            df = pd.read_csv(p, header=None, skiprows=DATA_LINE, usecols=cols, engine="c", low_memory=False,
                             on_bad_lines="skip")
            V = {c: pd.to_numeric(df[c], errors="coerce").to_numpy(float) for c in cols}
            for s in imu_s:
                num = sensor_number(s, smap)
                if num is None or not 1 <= num <= 10:
                    continue
                st = streams.setdefault(num, {"ta": [], "a": [], "tg": [], "g": [], "fs": s["fs"].get("ACC", 148.1481)})
                ta = V[s["cols"]["ACCX_t"]]
                A3 = np.c_[V[s["cols"]["ACCX"]], V[s["cols"]["ACCY"]], V[s["cols"]["ACCZ"]]]
                k = np.isfinite(ta) & np.isfinite(A3).all(1)
                st["ta"].append(ta[k])
                st["a"].append(A3[k])
                if s["has_gyro"]:
                    tg = V[s["cols"]["GYROX_t"]] if "GYROX_t" in s["cols"] else ta
                    G3 = np.c_[V[s["cols"]["GYROX"]], V[s["cols"]["GYROY"]], V[s["cols"]["GYROZ"]]]
                    kg = np.isfinite(tg) & np.isfinite(G3).all(1)
                    st["tg"].append(tg[kg])
                    st["g"].append(G3[kg])
        for st in streams.values():                                    # sort and de-duplicate by timestamp
            for tk, vk in (("ta", "a"), ("tg", "g")):
                if st[tk]:
                    t = np.concatenate(st[tk])
                    v = np.concatenate(st[vk])
                    t, i = np.unique(t, return_index=True)
                    st[tk], st[vk] = t, v[i]
                else:
                    st[tk], st[vk] = np.zeros(0), np.zeros((0, 3))
        res = {}
        for key, t0, t1 in trials:
            F = np.full((10, len(IMU_FEATS)), np.nan)
            cov = np.zeros(10)
            for num, st in streams.items():
                k = (st["ta"] >= t0) & (st["ta"] <= t1)
                cov[num - 1] = k.sum() / max((t1 - t0) * st["fs"], 1.0)
                if cov[num - 1] < min_cov:
                    continue
                kg = (st["tg"] >= t0) & (st["tg"] <= t1)
                F[num - 1] = imu_features(st["a"][k], st["g"][kg] if kg.any() else None, st["fs"])
            res[key] = ("ok" if np.isfinite(F).any() else "IMU window not covered", F, cov)
        return res
    except Exception as ex:
        return {k: (f"{type(ex).__name__}: {ex}", None, np.zeros(10)) for k, _, _ in trials}


def salvage_imu(A, emg_paths, keys, s, smap, out: Path, jobs, min_cov=0.8):
    cache = out / "imu_features_salvaged.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if list(z["keys"]) == list(keys):
            return z["imu"], z["ok"], z["cov"]
    path_of = dict(zip(keys, emg_paths))
    part = dict(zip(keys, s))
    groups = {}
    for r in A.itertuples():
        if r.status != "ok" or r.emg_start_s is None or not np.isfinite(r.emg_start_s):
            continue
        g = groups.setdefault((part[r.trial_key], r.date), {"files": [], "trials": []})
        g["trials"].append((r.trial_key, float(r.emg_start_s), float(r.emg_end_s)))
        if (r.sensors_with_imu or 0) > 0 and (r.imu_empty_sensors or 0) < (r.sensors_with_imu or 0):
            g["files"].append(path_of[r.trial_key])
    todo = [(g["files"], g["trials"], smap, min_cov) for g in groups.values() if g["files"]]
    log.info("salvage: %d recordings, %d of them hold IMU slices in their task files (%d files to read)",
             len(groups), len(todo), sum(len(t[0]) for t in todo))
    R = {}
    t0 = time.time()
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        for n, res in enumerate(ex.map(_salvage_recording, todo), 1):
            R.update(res)
            if n % 20 == 0 or n == len(todo):
                log.info("pooled %d/%d recordings (%.1f min)", n, len(todo), (time.time() - t0) / 60)
    imu = np.full((len(keys), 10, len(IMU_FEATS)), np.nan, np.float32)
    cov = np.zeros((len(keys), 10), np.float32)
    ok = np.zeros(len(keys), bool)
    for i, k in enumerate(keys):
        st, F, c = R.get(k, ("no IMU slices in this recording", None, np.zeros(10)))
        cov[i] = c
        if F is not None:
            imu[i], ok[i] = F, np.isfinite(F).any()
    np.savez(cache, keys=np.array(list(keys)), imu=imu, ok=ok, cov=cov)
    return imu, ok, cov


# ================================================================== stage D: tests
def zw(X, s):
    X = np.array(X, float)
    for p in np.unique(s):
        i = s == p
        mu, sd = np.nanmean(X[i], 0), np.nanstd(X[i], 0)
        X[i] = (X[i] - mu) / np.where(sd > 1e-9, sd, 1.0)
    return np.nan_to_num(X)


def auroc(sc, y, s, cell=None, gap=0.6, minp=3):
    thr = gap * np.nanstd(y)
    out = {}
    for p in np.unique(s):
        idx = np.where(s == p)[0]
        groups = [idx] if cell is None else [idx[cell[idx] == c] for c in np.unique(cell[idx])]
        h = []
        for i in groups:
            a, b = np.nonzero(y[i][:, None] - y[i][None, :] >= thr)
            h += list((sc[i][a] > sc[i][b]) + 0.5 * (sc[i][a] == sc[i][b]))
        if len(h) >= minp:
            out[p] = float(np.mean(h))
    return pd.Series(out, dtype=float)


def wil(d):
    from scipy.stats import wilcoxon
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    return float(wilcoxon(d).pvalue) if len(d) >= 5 and np.any(d != 0) else 1.0


def _top_k(Xtr, ytr, k):
    """Indices of the k features most correlated (absolute) with the target, on training rows only."""
    xc = Xtr - Xtr.mean(0)
    yc = ytr - ytr.mean()
    r = np.abs(xc.T @ yc) / (np.sqrt((xc ** 2).sum(0) * (yc ** 2).sum()) + 1e-12)
    return np.argsort(-np.nan_to_num(r))[:k]


def difficulty_test(X, y, s, cell, t, k_top=None):
    """Cell level (participant x activity x exoskeleton): predict each participant's deviation from the population cell mean
    of the rating from their deviation of the features (ridge, leave one participant out). k_top: keep only the k
    features most correlated with the deviation, chosen on the training participants of each fold (no leakage)."""
    from sklearn.linear_model import RidgeCV
    key = pd.Series(s).astype(str) + "#" + pd.Series(cell).astype(str)
    cells = key.unique()
    ym = pd.Series(y).groupby(key.values).mean().loc[cells].to_numpy()
    Xm = pd.DataFrame(X).groupby(key.values).mean().loc[cells].to_numpy()
    cs = np.array([k.split("#")[0] for k in cells])
    cc = np.array([k.split("#", 1)[1] for k in cells])
    pred, pop = np.zeros(len(cells)), np.zeros(len(cells))
    for p in np.unique(cs):
        tr, te = cs != p, cs == p
        pm = pd.Series(ym[tr]).groupby(cc[tr]).mean()
        pop[te] = [pm.get(c, 0.0) for c in cc[te]]
        poptr = np.array([pm.get(c, 0.0) for c in cc[tr]])
        xm = pd.DataFrame(Xm[tr]).groupby(cc[tr]).mean()
        Xtr = Xm[tr] - xm.loc[cc[tr]].to_numpy()
        Xte = Xm[te] - xm.reindex(cc[te]).fillna(0).to_numpy()
        if k_top:
            j = _top_k(Xtr, ym[tr] - poptr, k_top)
            Xtr, Xte = Xtr[:, j], Xte[:, j]
        m = RidgeCV(alphas=np.logspace(-1, 5, 25)).fit(Xtr, ym[tr] - poptr)
        pred[te] = m.predict(Xte)
    dev = ym - pop
    r_pool = float(np.corrcoef(pred, dev)[0, 1]) if np.std(pred) > 0 else 0.0
    rw = [np.corrcoef(pred[cs == p], dev[cs == p])[0, 1] for p in np.unique(cs)
          if np.std(pred[cs == p]) > 0 and np.std(dev[cs == p]) > 0]
    tz = (t - t.mean()) / (t.std() + 1e-9)
    mp = dict(zip(cells, pop + pred))
    mp0 = dict(zip(cells, pop))
    sc = np.array([mp[k] for k in key]) + 1e-3 * tz
    sc0 = np.array([mp0[k] for k in key]) + 1e-3 * tz
    return dict(r_pooled=r_pool, r_within_worker=float(np.nanmean(rw)) if rw else np.nan,
                auroc_population=auroc(sc0, y, s).mean(), auroc_with_features=auroc(sc, y, s).mean())


def neighbour_test(X, y, s, cell, t, k=5):
    P = np.unique(s)
    cells = sorted(set(cell))
    M = np.full((len(P), len(cells), X.shape[1]), np.nan)
    R = np.full((len(P), len(cells)), np.nan)
    for a, p in enumerate(P):
        for b, c in enumerate(cells):
            q = (s == p) & (cell == c)
            if q.any():
                M[a, b] = np.nanmean(X[q], 0)
                R[a, b] = y[q].mean()
    M = np.nan_to_num(M - np.nanmean(M, 1, keepdims=True)).reshape(len(P), -1)
    sc, sc0 = np.zeros(len(y)), np.zeros(len(y))
    for a, p in enumerate(P):
        o = [i for i in range(len(P)) if i != a]
        sim = M[o] @ M[a] / (np.linalg.norm(M[o], axis=1) * np.linalg.norm(M[a]) + 1e-9)
        nb = np.array(o)[np.argsort(-sim)[:k]]
        pred, pop = np.nanmean(R[nb], 0), np.nanmean(R[o], 0)
        q = s == p
        sc[q] = [pred[cells.index(c)] for c in cell[q]]
        sc0[q] = [pop[cells.index(c)] for c in cell[q]]
    tz = (t - t.mean()) / (t.std() + 1e-9)
    return auroc(np.nan_to_num(sc) + 1e-3 * tz, y, s).mean(), auroc(np.nan_to_num(sc0) + 1e-3 * tz, y, s).mean()


def loso_rank(X, y, s, n_fixed=None, k_top=None):
    """Leave one participant out ridge on within-participant z features; alpha by inner group CV. With n_fixed and k_top: the
    first n_fixed columns (context) are always kept and only the k_top other columns most correlated with what the
    context leaves unexplained are added, chosen on the training participants of each fold."""
    from sklearn.linear_model import LinearRegression, RidgeCV
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler
    out = np.zeros(len(y))
    for p in np.unique(s):
        tr, te = np.where(s != p)[0], np.where(s == p)[0]
        cols = np.arange(X.shape[1])
        if k_top and n_fixed is not None:
            res = y[tr] - LinearRegression().fit(X[tr, :n_fixed], y[tr]).predict(X[tr, :n_fixed])
            j = _top_k(X[tr, n_fixed:], res, k_top) + n_fixed
            cols = np.r_[np.arange(n_fixed), j]
        Xs = X[:, cols]
        sc = StandardScaler().fit(Xs[tr])
        folds = list(GroupKFold(n_splits=min(5, len(np.unique(s[tr])))).split(tr, groups=s[tr]))
        m = RidgeCV(alphas=np.logspace(-1, 5, 25), cv=folds).fit(sc.transform(Xs[tr]), y[tr])
        out[te] = m.predict(sc.transform(Xs[te]))
    return out


def md_table(df):
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * df.shape[1]]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if (isinstance(v, float) and not np.isfinite(v)) else
                                      (f"{v:.3f}" if isinstance(v, float) else str(v)) for v in r) + " |")
    return "\n".join(lines)


# ================================================================== main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser("run_imu_check")
    ap.add_argument("--channel-dir", default="./channel_fusion")
    ap.add_argument("--manifest", default="cdfn_v9_data/v9_manifest.csv")
    ap.add_argument("--raw-root", default="Raw Dataset")
    ap.add_argument("--originals-root", default="", help="folder holding the full-length Trigno exports (default: --raw-root)")
    ap.add_argument("--v7-dir", default="./pipeline_v7")
    ap.add_argument("--out-dir", default="./imu_check")
    ap.add_argument("--jobs", type=int, default=0)
    ap.add_argument("--audit-only", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, datefmt="%H:%M:%S", format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    jobs = args.jobs if args.jobs > 0 else max((os.cpu_count() or 2) - 1, 1)
    from . import run_fusion_v5 as R5
    d = pd.read_csv(Path(args.channel_dir) / "scores_channel.csv")
    keys = d["trial_key"].astype(str).tolist()
    s = d["participant"].astype(str).to_numpy()
    paths, _ = R5.locate(keys, s, Path(args.manifest), Path(args.raw_root))
    emg_paths = [p[1] for p in paths]
    md = ["# IMU check: can movement reveal personal task difficulty?\n"]

    # ---------------------------------------------------------------- A audit
    log.info("A audit of %d task EMG files", len(keys))
    A, headers = audit(emg_paths, keys, out)
    ok = A["status"] == "ok"
    n_ok = int(ok.sum())
    n_imu_mis = int(A.loc[ok, "imu_misaligned"].fillna(False).astype(bool).sum())
    n_imu_none = int((A.loc[ok, "sensors_with_imu"].fillna(0) == 0).sum())
    n_imu_blank = int(((A.loc[ok, "sensors_with_imu"].fillna(0) > 0)
                       & (A.loc[ok, "imu_empty_sensors"].fillna(0) >= A.loc[ok, "sensors_with_imu"].fillna(0))).sum())
    n_rate = int((A.loc[ok, "other_rate_sensors"].fillna("") != "").sum())
    n_emis = int((A.loc[ok, "misaligned_emg_sensors"].fillna("") != "").sum())
    rate_list = A.loc[ok, "other_rate_sensors"].fillna("").str.split("; ").explode()
    rate_counts = rate_list[rate_list != ""].str.replace(r"\s+\d+ Hz$", "", regex=True).value_counts()
    md.append("## A. Audit of the task EMG files\n")
    md.append(f"- task EMG files read: {n_ok} of {len(keys)}")
    md.append(f"- files whose IMU columns are from a different time than the task EMG (cut by rows): **{n_imu_mis}**")
    md.append(f"- files whose IMU columns are blank (the row cut fell past the end of the IMU data): **{n_imu_blank}**")
    md.append(f"- files with no IMU columns at all: {n_imu_none}")
    md.append(f"- files with a sensor at a different EMG rate: **{n_rate}** "
              f"({', '.join(f'{k}: {v}' for k, v in rate_counts.head(5).items()) or 'none'})")
    md.append(f"- files where a sensor's EMG starts at a different time (misaligned segment): **{n_emis}**\n")
    if n_rate:
        md.append("The current EMG loader applies the first sensor's rate to every muscle, so the sensors listed above have "
                  "their frequency features computed at the wrong rate and their segment cut from a different time. They "
                  "need re-extraction from the originals by timestamp with each sensor's own rate.\n")

    # ---------------------------------------------------------------- B originals
    root = Path(args.originals_root or args.raw_root)
    log.info("B searching %s for the original full-length Trigno exports", root)
    task_set = {str(Path(p).resolve()) for p in emg_paths if p}
    import hashlib
    tag = hashlib.md5(str(root.resolve()).encode()).hexdigest()[:8]               # one cache per searched folder
    O = find_originals(root, task_set, out / f"originals_found_{tag}.csv")
    match = match_originals(A, O)
    pd.DataFrame({"trial_key": list(match.keys()), "original": list(match.values())}).to_csv(
        out / "original_matches.csv", index=False)
    md.append("## B. Original full-length recordings\n")
    md.append(f"- Trigno exports starting at the recording start found under `{root}`: {len(O)}")
    if len(O):
        par = pd.Series([Path(p).parent.name for p in O["path"]]).value_counts().head(4)
        n_mvic = int(pd.Series(O["path"]).str.contains("mvic", case=False).sum())
        md.append(f"  - {n_mvic} of them have 'MVIC' in their path; most common folders: "
                  + ", ".join(f"{k} ({v})" for k, v in par.items()))
    md.append(f"- recordings the task files come from (distinct Date/Time headers): "
              f"{A.loc[ok, 'date'].nunique()}")
    md.append(f"- task trials matched to an original (same Date/Time header, long enough): **{len(match)} of {n_ok}**\n")
    if not match:
        md.append("No original task recordings were found (the exports found are other recordings, such as the MVIC "
                  "tests). If the full Trigno exports exist elsewhere, point `--originals-root` at that folder and rerun. "
                  "Meanwhile the IMU is recovered from the task files themselves (Section C).\n")
    (out / "imu_check.md").write_text("\n".join(md), encoding="utf-8")
    if args.audit_only:
        log.info("written %s", out / "imu_check.md")
        return 0

    # ---------------------------------------------------------------- C features
    smap = serial_map_of(headers.values())
    md.append("## C. IMU features\n")
    if match:
        imu, iok = extract_imu(A, match, smap, keys, out, jobs)
        md.append("Source: the original full-length exports, cut by each task's time window.\n")
    else:
        imu, iok, cov = salvage_imu(A, emg_paths, keys, s, smap, out, jobs)
        per_w = pd.Series(iok).groupby(s).sum()
        md.append("Source: recovered from the task files. All task files cut from one recording hold different time "
                  "slices of its IMU (each IMU row carries its own timestamp); the slices are pooled per recording and "
                  "each trial's own window is cut by timestamp. A sensor counts only if at least 80% of its samples in "
                  "the window are present.\n")
        md.append(f"- workers with at least one recovered trial: {int((per_w > 0).sum())} of {len(per_w)}; recovered "
                  f"trials per worker: median {int(per_w.median())}, range {int(per_w.min())}-{int(per_w.max())}")
        by_act = pd.Series(iok).groupby(d["activity"].astype(str).to_numpy()).mean()
        md.append("- share recovered by activity: " + ", ".join(f"{a} {v:.0%}" for a, v in by_act.items()))
    md.append(f"- trials with IMU features: **{int(iok.sum())} of {len(keys)}**; sensors with IMU per trial (median): "
              f"{int(np.median(np.isfinite(imu[iok][:, :, 0]).sum(1))) if iok.any() else 0}\n")
    n_w = len(np.unique(s[iok]))
    if iok.sum() < 60 or n_w < 10:
        md.append(f"Too little IMU recovered for the tests ({int(iok.sum())} trials, {n_w} workers). The original "
                  "full-length Trigno exports are needed.\n")
        (out / "imu_check.md").write_text("\n".join(md), encoding="utf-8")
        log.info("written %s", out / "imu_check.md")
        return 0

    # ---------------------------------------------------------------- D tests (trials with IMU only)
    sub = np.where(iok)[0]
    md.append(f"All tests below use the {len(sub)} trials with IMU features ({n_w} workers); context, EEG and EMG are "
              "evaluated on the same trials, so the comparisons are like for like.\n")
    s_all = s
    s = s_all[sub]
    act = d["activity"].astype(str).to_numpy()[sub]
    exo = d["exo"].astype(str).to_numpy()[sub]
    t = d["start_min"].to_numpy(float)[sub]
    cell = np.array([f"{a}|{b}" for a, b in zip(act, exo)])
    cellT = np.array([f"{p}|{a}" for p, a in zip(s, act)])
    cellR = np.array([f"{p}|{a}|{b}" for p, a, b in zip(s, act, exo)])
    Y = {"VAS": d["y_VAS"].to_numpy(float)[sub], "Borg": d["y_Borg"].to_numpy(float)[sub]}
    I = imu[sub].reshape(len(sub), -1).astype(float)
    keep = np.isfinite(I).mean(0) > 0.5
    I = zw(I[:, keep], s)
    inames = [(MUSCLE_OF_SENSOR[k + 1], f) for k in range(10) for f in IMU_FEATS]
    inames = [n for n, k in zip(inames, keep) if k]
    sets = {"IMU": I}
    try:                                                          # EEG and EMG from pipeline_v7, if present
        from . import run_signal_indicators as SI
        D = SI.load(Path(args.channel_dir), Path(args.v7_dir))
        XG, nG = SI.features(D)["level_group"]
        emg_m = np.array([n[0] == "EMG" for n in nG])
        sets["EMG"] = zw(XG[sub][:, emg_m], s)
        sets["EEG"] = zw(XG[sub][:, ~emg_m], s)
        sets["EMG+EEG"] = np.c_[sets["EMG"], sets["EEG"]]
        sets["IMU+EMG+EEG"] = np.c_[I, sets["EMG"], sets["EEG"]]
    except Exception as ex:
        log.warning("pipeline_v7 features not used (%s): IMU tested alone", ex)
    rows = []
    for r in Y:
        for nm, X in sets.items():
            for how, k in (("all features", None), ("top 5 per fold", 5)):
                q = difficulty_test(X, Y[r], s, cell, t, k_top=k)
                rows.append({"rating": r, "signals": nm, "features": how, **q})
    T1 = pd.DataFrame(rows)
    # which single IMU features carry personal difficulty (cell-level deviation correlation, all participants; descriptive)
    key = pd.Series(s).astype(str) + "#" + pd.Series(cell).astype(str)
    cells_ = key.unique()
    cc_ = np.array([k.split("#", 1)[1] for k in cells_])
    Im = pd.DataFrame(I).groupby(key.values).mean().loc[cells_].to_numpy()
    Idev = Im - pd.DataFrame(Im).groupby(cc_).transform("mean").to_numpy()
    feat_rows = []
    for r in Y:
        ym_ = pd.Series(Y[r]).groupby(key.values).mean().loc[cells_].to_numpy()
        ydev = ym_ - pd.Series(ym_).groupby(cc_).transform("mean").to_numpy()
        for j, nm in enumerate(inames):
            v = Idev[:, j]
            if np.std(v) > 0:
                feat_rows.append({"rating": r, "sensor": nm[0], "feature": FEAT_TEXT.get(nm[1], nm[1]),
                                  "r with personal difficulty": float(np.corrcoef(v, ydev)[0, 1])})
    TF = pd.DataFrame(feat_rows)
    TF.to_csv(out / "D1_imu_feature_correlations.csv", index=False)
    T1.to_csv(out / "D1_personal_difficulty.csv", index=False)
    md.append("## D1. Do the signals reveal how hard each task is for each worker? (key test)\n\nCell = worker x activity x "
              "exoskeleton. r = correlation between the predicted and the actual deviation of the worker's mean rating from "
              "the population mean of that cell, on held-out workers. EEG/EMG earlier: r <= 0.16. AUROC = ranking with the "
              "population cell means, then with the predicted personal deviation added. 'top 5 per fold' keeps the 5 "
              "features most related to personal difficulty, chosen without the held-out worker.\n\n" + md_table(T1) + "\n")
    if len(TF):
        topf = TF.reindex(TF["r with personal difficulty"].abs().sort_values(ascending=False).index).head(10)
        md.append("Single IMU features most related to personal difficulty (descriptive, all workers):\n\n"
                  + md_table(topf) + "\n")
    rows = []
    for r in Y:
        nb, pop = neighbour_test(I, Y[r], s, cell, t)
        rows.append({"rating": r, "similar-movement workers (k=5)": nb, "population average": pop})
    T2 = pd.DataFrame(rows)
    md.append("## D2. Do workers who move alike rate tasks alike?\n\n" + md_table(T2) + "\n")
    acts = sorted(set(act))
    A1 = np.eye(len(acts))[[acts.index(a) for a in act]]
    e1 = (exo == "with").astype(float)
    C = np.c_[A1, e1, A1 * e1[:, None], (t - t.mean()) / (t.std() + 1e-9)]
    nC = C.shape[1]
    combos = {"context": (C, None), "context + IMU": (np.c_[C, I], None),
              "context + 10 selected IMU": (np.c_[C, I], 10)}
    if "EMG+EEG" in sets:
        combos["context + EMG + EEG"] = (np.c_[C, sets["EMG+EEG"]], None)
        combos["context + EMG + EEG + IMU"] = (np.c_[C, sets["IMU+EMG+EEG"]], None)
        combos["context + 10 selected (EMG, EEG, IMU)"] = (np.c_[C, sets["IMU+EMG+EEG"]], 10)
    rows, PW = [], {}
    for r in Y:
        for nm, (X, k) in combos.items():
            sc = loso_rank(X, Y[r], s, n_fixed=nC if k else None, k_top=k)
            a_all, a_T = auroc(sc, Y[r], s), auroc(sc, Y[r], s, cellT)
            PW[(r, nm)] = (a_all, a_T)
            row = {"rating": r, "model": nm, "all pairs": a_all.mean(), "within activity": a_T.mean()}
            if nm != "context":
                b_all, b_T = PW[(r, "context")]
                k = a_all.index.intersection(b_all.index)
                row["Δ all pairs vs context"] = (a_all[k] - b_all[k]).mean()
                row["better / workers"] = f"{int(((a_all[k] - b_all[k]) > 0).sum())}/{len(k)}"
                row["p"] = wil((a_all[k] - b_all[k]).to_numpy())
            rows.append(row)
    T3 = pd.DataFrame(rows)
    T3.to_csv(out / "D3_ranking.csv", index=False)
    md.append("## D3. Ranking with IMU added (leave one worker out, ridge)\n\n" + md_table(T3) + "\n")
    try:
        from . import run_signal_indicators as SI
        rows = []
        for r in Y:
            for cname, cc in (("R", cellR), ("T", cellT)):
                df = SI.screen(I, [("IMU", n[0], n[1]) for n in inames], Y[r], s, cc)
                df["rating"], df["cell"] = r, cname
                rows.append(df)
        T4 = pd.concat(rows)
        T4.to_csv(out / "D4_within_task_imu_markers.csv", index=False)
        top = T4[T4["q"] < 0.05].sort_values("p").head(15).copy()
        top["feature"] = top["feature"].map(lambda f: FEAT_TEXT.get(f, f))
        md.append("## D4. IMU features that track fatigue within the same task (FDR 5%)\n\n"
                  + (md_table(top[["rating", "cell", "site", "feature", "mean_r", "same_sign", "workers", "q"]])
                     if len(top) else "none at FDR 5%") + "\n")
    except Exception as ex:
        log.warning("D4 skipped: %s", ex)

    # ---------------------------------------------------------------- verdict
    # verdict on IMU ITSELF: models that add only IMU to context, and what IMU adds on top of EEG + EMG
    best = T1[T1["signals"] == "IMU"]
    rw = float(best["r_within_worker"].max()) if len(best) else np.nan
    only = T3[T3["model"].isin(["context + IMU", "context + 10 selected IMU"])]
    sig = only[(only["Δ all pairs vs context"] >= 0.02) & (only["p"] < 0.05)]
    g = float(only["Δ all pairs vs context"].max()) if len(only) else np.nan
    inc = []
    for r in Y:
        a = T3[(T3["rating"] == r) & (T3["model"] == "context + EMG + EEG + IMU")]["all pairs"]
        b = T3[(T3["rating"] == r) & (T3["model"] == "context + EMG + EEG")]["all pairs"]
        if len(a) and len(b):
            inc.append(float(a.iloc[0] - b.iloc[0]))
    inc_txt = (f"; IMU added to EEG + EMG changes AUROC by {', '.join(f'{v:+.3f}' for v in inc)} (VAS, Borg)"
               if inc else "")
    worth = (rw >= 0.30 or len(sig) > 0) and (not inc or max(inc) > 0)
    verdict = ("**Worth building:** IMU reveals personal task difficulty" if worth else
               "**Not worth building:** IMU does not reveal personal task difficulty")
    md.insert(1, f"{verdict} (best within-worker r = {rw:.2f}; best gain of context + IMU over context = {g:+.3f}"
                 f"{inc_txt}). Rule: r >= 0.30, or a significant gain of at least +0.02 from IMU alone, and IMU must "
                 "not lower EEG + EMG.\n")
    (out / "imu_check.md").write_text("\n".join(md), encoding="utf-8")
    log.info("written %s", out / "imu_check.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
