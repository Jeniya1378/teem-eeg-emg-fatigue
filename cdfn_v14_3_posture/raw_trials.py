"""Readers for one trial's raw recordings (stages 4 and 5).

load_eeg: Emotiv EEG CSV (14 channels and contact quality). load_emg: Delsys Trigno EMG CSV, with the sensor labels
and Avanti serial numbers that identify each muscle. Native sampling rates, no filtering.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

log = logging.getLogger("raw_trials")
EMOTIV_14 = ["AF3", "F7", "F3", "FC5", "T7", "P7", "O1", "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"]


class _V9:
    RAW = {"eeg_time_column": "latency__desc", "default_eeg_fs": 128.0, "min_eeg_channels": 10,
           "emg_sensor_line": 3, "emg_signal_line": 5, "emg_data_start_line": 8,
           "default_emg_fs": 1259.259258457829}


V9 = _V9
CFG = {"montage": EMOTIV_14}


def find_eeg_columns(columns, montage: List[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for ch in montage:
        for c in columns:
            cs = str(c).strip()
            pats = [rf"^{re.escape(ch)}$", rf"^eeg[._\-\s]?{re.escape(ch)}$",
                    rf"^{re.escape(ch)}[._\-\s]?eeg$"]
            if any(re.match(p, cs, flags=re.IGNORECASE) for p in pats):
                out[ch] = c
                break
    return out


def infer_fs(t: np.ndarray, default: float) -> float:
    """Sampling rate from the time column's median step. Robust to dropped samples."""
    t = np.asarray(t, float)
    t = t[np.isfinite(t)]
    if len(t) < 10:
        return default
    d = np.diff(t)
    d = d[(d > 0) & np.isfinite(d)]
    if not len(d):
        return default
    step = float(np.median(d))
    return 1.0 / step if step > 0 else default


def load_eeg(path: Path, cfg: Dict) -> Optional[Tuple[np.ndarray, List[str], float]]:
    """Raw EEG CSV -> ([T, Ch], channel names, fs). No filtering of any kind."""
    R = V9.RAW
    try:
        df = pd.read_csv(path, low_memory=False)
    except Exception as e:
        log.debug("unreadable EEG csv %s: %s", path.name, type(e).__name__)
        return None
    colmap = find_eeg_columns(df.columns, cfg["montage"])
    if len(colmap) < R["min_eeg_channels"]:
        log.debug("%s: only %d of %d montage channels found", path.name, len(colmap),
                  len(cfg["montage"]))
        return None
    names = [ch for ch in cfg["montage"] if ch in colmap]
    X = df[[colmap[ch] for ch in names]].apply(pd.to_numeric, errors="coerce").to_numpy(float)

    tcol = next((c for c in df.columns
                 if str(c).strip().lower() == R["eeg_time_column"].lower()), None)
    fs = infer_fs(pd.to_numeric(df[tcol], errors="coerce").to_numpy(), R["default_eeg_fs"]) \
        if tcol is not None else R["default_eeg_fs"]
    return X, names, fs


def _forward_fill(vals: List[str]) -> List[str]:
    out, last = [], None
    for v in vals:
        v = (v or "").strip()
        if v:
            last = v
        out.append(last)
    return out


def _classify(sig: str) -> Tuple[str, Optional[str]]:
    """Delsys signal labels: 'EMG 1 (mV)', 'ACC X Time Series (s)', 'GYRO Z (deg/s)'.

    Checking only for the word "time" cannot tell an EMG value column from an ACC or GYRO
    value column — both are simply not-time — which silently turns every IMU channel into
    an extra EMG channel and makes the channel count depend on which sensors happened to be
    in IMU mode. So the measurement TYPE is matched, not just the word.
    """
    s = (sig or "").strip()
    is_time = bool(re.search(r"\btime\b", s, flags=re.IGNORECASE))
    if re.match(r"^emg\b", s, flags=re.IGNORECASE):
        return ("emg_time" if is_time else "emg_value"), None
    m = re.match(r"^acc\s*([xyz])\b", s, flags=re.IGNORECASE)
    if m:
        return ("acc_time" if is_time else "acc_value"), m.group(1).upper()
    return "other", None


def _sensor_number(label: str) -> Optional[int]:
    m = re.search(r"(\d+)", str(label or ""))
    return int(m.group(1)) if m else None


def load_emg_v9(path: Path, cfg: Dict) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
    """Raw Delsys EMG CSV -> ([T, C] EMG, [T, 3] accelerometer or empty, fs).

    The accelerometer channels are kept, not discarded. They are a synchronised, physical
    measurement of movement — which makes them the only independent check on whether the
    head sensor's 0.5-3 Hz "motion" family is really measuring motion.
    """
    R = V9.RAW
    try:
        head_lines = []
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for _ in range(R["emg_data_start_line"]):
                line = f.readline()
                if not line:
                    break
                head_lines.append([c.strip() for c in line.rstrip("\n").split(",")])
        if len(head_lines) <= R["emg_signal_line"]:
            return None

        sensors = head_lines[R["emg_sensor_line"]]
        sigs = head_lines[R["emg_signal_line"]]
        n = max(len(sensors), len(sigs))
        if n < 4:
            return None
        sensors = _forward_fill(sensors + [""] * (n - len(sensors)))
        sigs = sigs + [""] * (n - len(sigs))

        used, names = set(), []
        for sensor, sig in zip(sensors, sigs):
            kind, axis = _classify(sig)
            if kind == "other":
                names.append(f"_drop_{len(names)}")
                continue
            if kind == "emg_time":
                base = "Time"
            elif kind == "emg_value":
                base = f"EMG_{_sensor_number(sensor) or len(used) + 1}"
            elif kind == "acc_time":
                base = "ACC_Time"
            else:
                base = f"ACC_{_sensor_number(sensor) or len(used) + 1}_{axis}"
            nm, k = base, 2
            while nm in used:
                nm = f"{base}_{k}"
                k += 1
            used.add(nm)
            names.append(nm)

        df = pd.read_csv(path, header=None, sep=",", skiprows=R["emg_data_start_line"],
                         engine="python", names=names, on_bad_lines="skip")
    except Exception as e:
        log.debug("unreadable EMG csv %s: %s", path.name, type(e).__name__)
        return None

    emg_cols = [c for c in df.columns if str(c).startswith("EMG_")]
    if not emg_cols:
        return None
    E = df[emg_cols].apply(pd.to_numeric, errors="coerce").to_numpy(float)

    fs = R["default_emg_fs"]
    if "Time" in df.columns:
        fs = infer_fs(pd.to_numeric(df["Time"], errors="coerce").to_numpy(),
                      R["default_emg_fs"])

    # accelerometer: RMS-combine each sensor's three axes, then average across sensors, so
    # the reference is one trace regardless of how many sensors were in IMU mode
    acc_cols = [c for c in df.columns if re.match(r"^ACC_\d+_[XYZ]$", str(c))]
    A = np.zeros((len(df), 0))
    if acc_cols:
        ids = sorted({str(c).split("_")[1] for c in acc_cols})
        mags = []
        for sid in ids:
            ax = [c for c in acc_cols if str(c).split("_")[1] == sid]
            if len(ax) < 2:
                continue
            V = df[ax].apply(pd.to_numeric, errors="coerce").to_numpy(float)
            # Not every trial had a sensor in IMU mode: the ACC columns exist in the header
            # but are entirely empty. Averaging those yields an all-NaN trace, so a sensor
            # with no finite samples is skipped rather than contributing NaN — an
            # accelerometer channel that is silently NaN is worse than one that is absent.
            if not np.isfinite(V).any():
                continue
            mags.append(np.sqrt(np.nanmean(V ** 2, axis=1)))
        if mags:
            A = np.nanmean(np.column_stack(mags), axis=1, keepdims=True)
            if not np.isfinite(A).any():
                A = np.zeros((len(df), 0))
    return E, A, fs




# =========================================================================== EMG (Delsys), column-exact reader
def _split(line):
    return [c.strip() for c in line.rstrip("\r\n").split(",")]


def load_emg(path: Path, cfg: Dict = None) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
    """Delsys Trigno CSV -> ([T, C] EMG in mV, empty accelerometer, fs).

    Reads EMG columns by POSITION: in Trigno Discover exports every sensor's columns are labelled 'EMG 1 Time Series
    (s), EMG 1 (mV), ACC X ..., GYRO ...', so labels repeat across sensors, and IMU columns (148 Hz) end before the
    EMG columns (1259 Hz). Reading by column names (load_emg_v9) can then return a time column or one sensor
    repeated. Here: the value column of every 'EMG ... (mV)' label is taken by index; the sampling rate is read from
    the header row of that column."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            head = [_split(f.readline()) for _ in range(8)]
        sig = head[5]
        idx = [j for j, s in enumerate(sig) if re.match(r"^EMG\b.*\((mV|V|uV)\)\s*$", s, flags=re.IGNORECASE)
               and "time" not in s.lower()]
        if not idx:
            return None
        fs = None
        for j in idx:
            m = re.search(r"([\d.]+)\s*Hz", head[6][j] if j < len(head[6]) else "")
            if m:
                fs = float(m.group(1))
                break
        df = pd.read_csv(path, header=None, skiprows=8, usecols=idx, engine="c", low_memory=False,
                         on_bad_lines="skip")
        E = df[idx].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        ok = np.isfinite(E).all(1)
        last = np.where(ok)[0].max() + 1 if ok.any() else 0                     # EMG columns end together
        E = E[:last]
        if fs is None:
            tcol = idx[0] - 1
            t = pd.read_csv(path, header=None, skiprows=8, usecols=[tcol], engine="c")[tcol].to_numpy(float)
            fs = infer_fs(t[:last], 1259.259258457829)
        return E, np.zeros((len(E), 0)), float(fs)
    except Exception as e:
        log.debug("unreadable EMG csv %s: %s", Path(path).name, type(e).__name__)
        return None


def emg_sensor_labels(path: Path):
    """Sensor label of each EMG value column read by load_emg, in the same order."""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        head = [_split(f.readline()) for _ in range(8)]
    sensors, sig = head[3], head[5]
    n = max(len(sensors), len(sig))
    sensors = _forward_fill(sensors + [""] * (n - len(sensors)))
    return [sensors[j] for j, s in enumerate(sig) if re.match(r"^EMG\b.*\((mV|V|uV)\)\s*$", s, flags=re.IGNORECASE)
            and "time" not in s.lower()]
