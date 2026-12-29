"""Stage 0a: raw recordings to windowed trials and the trial manifest.

Reads, for each participant folder under --raw-root:
    <participant>/EEG_dataset/*.csv             Emotiv EEG exports (14 channels, ~128 Hz)
    <participant>/EMG_dataset/*.csv             Delsys Trigno EMG/IMU exports (~1259 Hz)
    <participant>/merged_survey_responses.csv   survey ratings per trial (vas_value, borg_cr10)
Activity, exoskeleton condition and trial number are read from the file name, and each recording is matched to
its survey row by these three. Recordings are cut into 8-s windows without overlap. No filtering, notch, rejection, interpolation or
resampling is applied here: the windows keep the raw signals at their native sampling rates, and all conditioning
is done in the later stages.

Output (--out-dir, default ./cdfn_v9_data): v9_manifest.csv (one row per trial: participant, trial, activity,
exoskeleton condition, ratings, source files) and windows/*.npz.
Run:  python -m cdfn_v9.ingest --raw-root "Raw Dataset" --out-dir cdfn_v9_data
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from . import config as V9

log = logging.getLogger("cdfn_v9.ingest")


# =========================================================================== filenames
def _norm(text: str) -> str:
    t = str(text).lower()
    for tok in V9.RAW["filename_tokens_to_remove"]:
        t = t.replace(tok, " ")
    return re.sub(r"[^a-z0-9]+", " ", t).strip()


def keyword_label(text: str, keyword_map: Dict[str, List[str]], default: str = "na") -> str:
    t = _norm(text)
    best, best_len = default, 0
    for label, keys in keyword_map.items():
        for k in keys:
            kk = _norm(k)
            if kk and kk in t and len(kk) > best_len:
                best, best_len = label, len(kk)
    return best


def detect_trial(path: Path) -> Optional[str]:
    """Trial number from the filename. `trial 3`, `t3`, `_3_` all resolve to 3."""
    s = _norm(path.stem)
    for pat in (r"\btrial\s*(\d+)\b", r"\bt\s*(\d+)\b", r"\b(\d+)\b"):
        m = re.search(pat, s)
        if m:
            return str(int(m.group(1)))
    return None


def trial_key(path: Path) -> Tuple[str, str, str]:
    """(posture, condition, trial) — the key EEG and EMG files are matched on."""
    stem = path.stem
    return (keyword_label(stem, V9.RAW["posture_keywords"]),
            keyword_label(stem, V9.RAW["condition_keywords"]),
            detect_trial(path) or "?")


# =========================================================================== EEG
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


# =========================================================================== EMG (Delsys)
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


def load_emg(path: Path, cfg: Dict) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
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


# =========================================================================== windowing
def window(X: np.ndarray, fs: float, sec: float, overlap: float = 0.0
           ) -> np.ndarray:
    """[T, C] -> [W, n, C]. Trailing partial window is dropped, never zero-padded.

    Zero-padding a partial window would put a discontinuity into every spectral estimate of
    the last window in each trial, and the last window is systematically the most fatigued
    one — so the artifact would correlate with the target.
    """
    n = int(round(sec * fs))
    if n < 8 or len(X) < n:
        return np.zeros((0, n, X.shape[1]))
    step = max(1, int(round(n * (1.0 - overlap))))
    starts = range(0, len(X) - n + 1, step)
    return np.stack([X[s:s + n] for s in starts], axis=0)


# =========================================================================== survey
def load_survey(path: Path, participant: str) -> pd.DataFrame:
    """merged_survey_responses.csv -> one row per (posture, condition, trial)."""
    R = V9.RAW
    try:
        s = pd.read_csv(path)
    except Exception as e:
        log.warning("survey unreadable for %s (%s)", participant, type(e).__name__)
        return pd.DataFrame()
    tcol = next((c for c in s.columns
                 if str(c).strip().lower() == R["survey_trial_column"]), None)
    scol = next((c for c in s.columns
                 if str(c).strip().lower() == R["survey_session_column"]), None)
    if tcol is None:
        log.warning("survey for %s has no '%s' column", participant,
                    R["survey_trial_column"])
        return pd.DataFrame()
    out = pd.DataFrame({"trial": s[tcol].astype(str).map(lambda v: str(int(float(v)))
                                                         if str(v).strip().replace(".", "").isdigit()
                                                         else str(v).strip())})
    sess = s[scol].astype(str) if scol is not None else pd.Series([""] * len(s))
    out["posture"] = [keyword_label(v, R["posture_keywords"]) for v in sess]
    out["condition"] = [keyword_label(v, R["condition_keywords"]) for v in sess]
    for col in R["survey_score_columns"]:
        c = next((c for c in s.columns if str(c).strip().lower() == col), None)
        out[col] = pd.to_numeric(s[c], errors="coerce") if c is not None else np.nan
    # duplicate (posture, condition, trial) rows are averaged rather than one being taken
    # arbitrarily; duplicates are real in these exports
    g = out.groupby(["posture", "condition", "trial"], as_index=False).mean(numeric_only=True)
    g["participant"] = participant
    return g


# =========================================================================== driver
def ingest(raw_root: Path, out_dir: Path, cfg: Dict, participants: Optional[List[str]] = None,
           overwrite: bool = False) -> Tuple[pd.DataFrame, Dict]:
    """Raw dataset tree -> windowed npz files and the trial manifest (v9_manifest.csv).

    Layout expected under `raw_root`:

        <participant>/EEG_dataset/*.csv
                     /EMG_dataset/*.csv
                     /merged_survey_responses.csv
    """
    R = V9.RAW
    raw_root = Path(raw_root)
    npz_dir = Path(out_dir) / "windows"
    npz_dir.mkdir(parents=True, exist_ok=True)

    if not raw_root.exists():
        raise FileNotFoundError(f"raw dataset root does not exist: {raw_root}")

    subs = sorted([d for d in raw_root.iterdir() if d.is_dir()],
                  key=lambda p: p.name)
    if participants:
        want = {p.lower() for p in participants}
        subs = [d for d in subs if d.name.lower() in want]
    if not subs:
        raise FileNotFoundError(f"no participant directories under {raw_root}")

    rows: List[Dict] = []
    report = {"raw_root": str(raw_root), "n_participants": len(subs),
              "per_participant": [], "n_eeg_files": 0, "n_emg_files": 0,
              "n_matched": 0, "n_written": 0, "unmatched_eeg": 0, "unmatched_emg": 0,
              "no_survey_score": 0, "too_short": 0,
              "conditioning_applied": "NONE — windowing only; all filtering is deferred "
                                      "to cdfn_v9.preprocess so it is a declared policy "
                                      "rather than baked into the data"}

    for sd in subs:
        pid = sd.name
        eeg_dir, emg_dir = sd / R["eeg_subdir"], sd / R["emg_subdir"]
        if not eeg_dir.exists() or not emg_dir.exists():
            log.warning("%s: missing %s or %s — skipped", pid, R["eeg_subdir"],
                        R["emg_subdir"])
            continue
        eeg_files = sorted(eeg_dir.glob("*.csv"))
        emg_files = sorted(emg_dir.glob("*.csv"))
        survey = load_survey(sd / R["survey_file"], pid)
        report["n_eeg_files"] += len(eeg_files)
        report["n_emg_files"] += len(emg_files)

        emg_by_key = {}
        for f in emg_files:
            emg_by_key.setdefault(trial_key(f), []).append(f)

        n_ok = 0
        n_unmatched = 0
        for ef in eeg_files:
            key = trial_key(ef)
            posture, condition, trial = key
            cand = emg_by_key.get(key)
            if not cand:
                n_unmatched += 1
                continue
            mf = cand[0]

            dest = npz_dir / f"{pid}__{posture}__{condition}__t{trial}.npz"
            if dest.exists() and not overwrite:
                pass
            else:
                eeg = load_eeg(ef, cfg)
                emg = load_emg(mf, cfg)
                if eeg is None or emg is None:
                    continue
                Xe, names, fs_e = eeg
                Xm, Acc, fs_m = emg
                sec = float(R["window_sec"])
                We = window(Xe, fs_e, sec, R["window_overlap"])
                Wm = window(Xm, fs_m, sec, R["window_overlap"])
                Wa = window(Acc, fs_m, sec, R["window_overlap"]) if Acc.shape[1] else None
                # the two modalities are cut independently and can disagree by a window at
                # the tail; truncate to the common count so window k means the same
                # 8 seconds in both
                W = min(len(We), len(Wm))
                if W < R["min_windows_per_trial"]:
                    report["too_short"] += 1
                    continue
                We, Wm = We[:W], Wm[:W]
                if Wa is not None:
                    Wa = Wa[:W]
                payload = {"eeg": We.astype(np.float32), "emg": Wm.astype(np.float32),
                           "ch_names": np.array(names), "fs_eeg": float(fs_e),
                           "fs_emg": float(fs_m),
                           "eeg_file": str(ef), "emg_file": str(mf)}
                if Wa is not None:
                    payload["acc"] = Wa.astype(np.float32)
                np.savez_compressed(dest, **payload)
                report["n_written"] += 1

            sc = {}
            if len(survey):
                m = survey[(survey["trial"].astype(str) == str(trial))
                           & (survey["posture"] == posture)
                           & (survey["condition"] == condition)]
                if not len(m):     # fall back to trial number alone
                    m = survey[survey["trial"].astype(str) == str(trial)]
                if len(m):
                    sc = m.iloc[0].to_dict()
            borg = sc.get("borg_cr10", np.nan)
            vas = sc.get("vas_value", np.nan)
            if not (np.isfinite(pd.to_numeric(borg, errors="coerce"))
                    and np.isfinite(pd.to_numeric(vas, errors="coerce"))):
                report["no_survey_score"] += 1

            rows.append({"participant": pid, "trial": trial, "posture": posture,
                         "condition": condition, "borg_cr10": borg, "vas_value": vas,
                         "nrs_stress": sc.get("nrs_stress", np.nan),
                         "npz_file": str(dest.resolve()),
                         "eeg_source": str(ef.name), "emg_source": str(mf.name)})
            n_ok += 1

        report["unmatched_eeg"] += n_unmatched
        report["per_participant"].append(
            {"participant": pid, "n_eeg": len(eeg_files), "n_emg": len(emg_files),
             "n_matched": n_ok, "n_unmatched_eeg": n_unmatched,
             "n_survey_rows": int(len(survey))})
        log.info("%s: %d EEG / %d EMG files -> %d matched trials (%d unmatched)",
                 pid, len(eeg_files), len(emg_files), n_ok, n_unmatched)

    man = pd.DataFrame(rows)
    report["n_matched"] = int(len(man))
    if len(man):
        man = man[man["npz_file"].map(lambda p: Path(p).exists())].reset_index(drop=True)
        path = Path(out_dir) / "v9_manifest.csv"
        man.to_csv(path, index=False)
        report["manifest"] = str(path.resolve())
        log.info("ingest complete: %d trials, %d subjects -> %s",
                 len(man), man["participant"].nunique(), path)
    else:
        log.error("ingest produced no trials — check the raw layout and filename patterns")
    return man, report


def main(argv=None) -> int:
    import argparse
    import json

    ap = argparse.ArgumentParser("cdfn_v9.ingest",
                                 description="Raw recordings -> windowed trials. No "
                                             "filtering, no rejection, no resampling.")
    ap.add_argument("--raw-root", required=True,
                    help=r'e.g. "C:\...\Preprocessing Fusion - v3\Raw Dataset"')
    ap.add_argument("--out-dir", default="./cdfn_v9_data")
    ap.add_argument("--participants", default=None, help="comma-separated subset")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")

    cfg = V9.make_config()
    parts = [p.strip() for p in a.participants.split(",")] if a.participants else None
    man, rep = ingest(Path(a.raw_root), Path(a.out_dir), cfg, parts, a.overwrite)
    (Path(a.out_dir) / "ingest_report.json").write_text(
        json.dumps(rep, indent=2, default=str), encoding="utf-8")

    print("\n" + "=" * 100)
    print("CDFN v9 ingest — raw -> windows. NO filtering applied at this stage.")
    print("=" * 100)
    print(f"participants     {rep['n_participants']}")
    print(f"EEG / EMG files  {rep['n_eeg_files']} / {rep['n_emg_files']}")
    print(f"matched trials   {rep['n_matched']}   (npz written this run: {rep['n_written']})")
    print(f"unmatched EEG    {rep['unmatched_eeg']}")
    print(f"too short        {rep['too_short']}  (< {V9.RAW['min_windows_per_trial']} windows)")
    print(f"no survey score  {rep['no_survey_score']}")
    if len(man):
        print(f"manifest         {rep.get('manifest')}")
        print(f"subjects         {man['participant'].nunique()}")
    print("=" * 100)
    return 0 if len(man) else 2


if __name__ == "__main__":
    raise SystemExit(main())
