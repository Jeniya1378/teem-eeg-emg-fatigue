"""EMG window features (amplitude: RMS, MAV, waveform length; spectral: mean and median frequency),
summarised per trial."""
from __future__ import annotations

import logging
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.signal import welch

from .. import preprocess as PP

log = logging.getLogger("cdfn_v9.features.emg")

SUMMARIES = ("mean", "slope", "early_late", "var", "lag1")


def _psd(x: np.ndarray, fs: float):
    f, p = welch(x, fs=fs, nperseg=int(min(256, len(x))))
    return f, p + 1e-20


def window_features(win: np.ndarray, fs: float) -> Dict[str, np.ndarray]:
    """One window -> per-channel arrays. win: [T, C]."""
    T, C = win.shape
    rms = np.sqrt((win ** 2).mean(0))
    mav = np.abs(win).mean(0)
    wl = np.abs(np.diff(win, axis=0)).sum(0)
    zcr = (np.abs(np.diff(np.sign(win), axis=0)) > 0).sum(0) / max(T - 1, 1)
    ssc = np.zeros(C)
    mdf = np.zeros(C); mnf = np.zeros(C); svar = np.zeros(C); dimob = np.zeros(C)
    for c in range(C):
        d = np.diff(win[:, c])
        ssc[c] = float((d[:-1] * d[1:] < 0).sum()) / max(T - 2, 1)
        f, p = _psd(win[:, c], fs)
        tot = p.sum()
        cum = np.cumsum(p)
        mdf[c] = f[min(int(np.searchsorted(cum, tot / 2.0)), len(f) - 1)] if tot > 0 else 0.0
        mnf[c] = float((f * p).sum() / tot) if tot > 0 else 0.0
        svar[c] = float((((f - mnf[c]) ** 2) * p).sum() / tot) if tot > 0 else 0.0
        # Hjorth mobility: sqrt(var(dx)/var(x)) — a cheap, robust spectral-centroid proxy
        dimob[c] = float(np.sqrt(np.var(d) / (np.var(win[:, c]) + 1e-20)))
    return {"emg_rms": np.log1p(rms), "emg_mav": np.log1p(mav), "emg_wl": np.log1p(wl),
            "emg_zcr": zcr, "emg_ssc": ssc, "emg_mdf": mdf, "emg_mnf": mnf,
            "emg_svar": np.log1p(svar), "emg_mobility": dimob}


def drift_features(win_raw: np.ndarray, fs: float) -> Dict[str, float]:
    """The negative-control block. Deliberately NOT fatigue physiology."""
    d = np.diff(win_raw, axis=0)
    f, p = welch(win_raw.mean(1), fs=fs, nperseg=int(min(256, len(win_raw))))
    low = p[(f < 1.0)].sum() if (f < 1.0).any() else 0.0
    return {"drift_lowfreq_power": float(np.log10(low + 1e-20)),
            "drift_dc_offset": float(np.abs(win_raw.mean(0)).mean()),
            "drift_impedance_proxy": float(np.log10(
                (d ** 2).mean() / ((win_raw ** 2).mean() + 1e-20) + 1e-20)),
            "drift_rms": float(np.log10(np.sqrt((win_raw ** 2).mean()) + 1e-20))}


def summarise_sequence(seq: np.ndarray, names: List[str]) -> Dict[str, float]:
    """Window sequence [W, F] -> trial features.

    `slope` and `early_late` are WITHIN-trial derivatives across the trial's own windows.
    They carry no session-position information by construction, which is what makes them
    safe: an across-session slope would be a clock feature wearing a physiology label.
    """
    W, F = seq.shape
    out: Dict[str, float] = {}
    x = np.arange(W, dtype=float)
    xc = x - x.mean()
    denom = float((xc ** 2).sum()) + 1e-12
    mean = np.nanmean(seq, 0)
    sl = (xc[:, None] * np.nan_to_num(seq - mean)).sum(0) / denom
    var = np.nanvar(seq, 0)
    el = seq[-1] - seq[0] if W > 1 else np.zeros(F)
    if W > 2:
        a = seq[:-1] - seq[:-1].mean(0)
        b = seq[1:] - seq[1:].mean(0)
        lag1 = (a * b).sum(0) / (np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0)) + 1e-12)
    else:
        lag1 = np.zeros(F)
    for k, nm in enumerate(names):
        out[f"{nm}__mean"] = float(mean[k])
        out[f"{nm}__slope"] = float(sl[k])
        out[f"{nm}__early_late"] = float(el[k])
        out[f"{nm}__var"] = float(var[k])
        out[f"{nm}__lag1"] = float(lag1[k])
    return out


def trial_features(emg_raw: np.ndarray, fs: float, cfg: Dict) -> Tuple[Dict, Dict, Dict]:
    """One trial -> (emg features, provenance, drift features). emg_raw: [W, T, C]."""
    cond, prov = PP.condition_emg(emg_raw, fs, cfg)
    W, T, C = cond.shape

    rows, names = [], None
    for w in range(W):
        d = window_features(cond[w], fs)
        env = PP.emg_envelope(cond[w], fs, cfg["pre"]["emg_envelope_lowpass_hz"])
        d["emg_env_mean"] = np.log1p(env.mean(0))
        d["emg_env_p90"] = np.log1p(np.percentile(env, 90, axis=0))
        if names is None:
            names = [f"{k}_c{c}" for k in d for c in range(C)]
        rows.append(np.concatenate([np.atleast_1d(v) for v in d.values()]))
    seq = np.vstack(rows)
    feats = summarise_sequence(seq, names)

    # co-activation across channels, trial scale: how synchronised the channels are
    if C > 1:
        env_all = np.vstack([PP.emg_envelope(cond[w], fs,
                                             cfg["pre"]["emg_envelope_lowpass_hz"])
                             for w in range(W)])
        cc = np.corrcoef(env_all.T)
        iu = np.triu_indices(C, 1)
        feats["emg_cocontraction_mean"] = float(np.nanmean(cc[iu]))
        feats["emg_cocontraction_min"] = float(np.nanmin(cc[iu]))

    drift = {}
    draw = np.asarray(emg_raw, float)
    dsum = [drift_features(draw[w], fs) for w in range(W)]
    for k in dsum[0]:
        v = np.array([d[k] for d in dsum], float)
        drift[f"{k}__mean"] = float(v.mean())
        drift[f"{k}__slope"] = float(np.polyfit(np.arange(len(v)), v, 1)[0]) if len(v) > 2 else 0.0
    return feats, {"emg": prov, "drift_keys": list(drift), **{"n_windows": W}}, drift


def extract(df: pd.DataFrame, provider, cfg: Dict, limit=None
            ) -> Dict:
    """EMG features for every readable trial.

    Returns {'X': frame, 'drift': frame, 'index': [...], 'provenance': [...], 'n_missing'}.
    Trials whose signal cannot be read are DROPPED and counted — never imputed.
    """
    work = df if limit is None else df.iloc[:limit]
    rows, drows, index, prov = [], [], [], []
    n_missing = 0
    for pos in range(len(work)):
        ix = work.index[pos]
        raw = provider(work.iloc[pos])
        if raw is None:
            n_missing += 1
            continue
        _eeg, emg, _names, _fs_eeg, fs = raw   # fs here is the EMG rate
        emg = np.asarray(emg, float)
        if emg.ndim != 3 or emg.shape[0] == 0:
            n_missing += 1
            continue
        try:
            f, p, d = trial_features(emg, float(fs), cfg)
        except Exception as e:
            log.debug("EMG trial %s failed: %s", ix, type(e).__name__)
            n_missing += 1
            continue
        rows.append(f); drows.append(d); index.append(ix)
        p["trial"] = int(ix) if np.issubdtype(type(ix), np.integer) else str(ix)
        prov.append(p)
        if (pos + 1) % 100 == 0:
            log.info("EMG features: %d/%d trials", pos + 1, len(work))

    X = pd.DataFrame(rows, index=index).astype(float)
    D = pd.DataFrame(drows, index=index).astype(float)
    X = X.loc[:, X.std(axis=0) > 0] if len(X) else X
    log.info("EMG features: %d trials x %d features (%d unreadable)",
             len(X), X.shape[1] if len(X) else 0, n_missing)
    return {"X": X, "drift": D, "index": index, "provenance": prov,
            "n_missing": n_missing}


# ------------------------------------------------------------------ ACC context column
def acc_context(df, provider, cfg, limit=None):
    """Per-trial accelerometer motion energy, for use as a PC-VCF conditioning variable.

    `ingest.py` keeps the Delsys ACC channels and calls them "the only independent check on
    whether the head sensor's 0.5-3 Hz motion family is really measuring motion", but
    nothing downstream ever reads them. They are a synchronised, physical measure of what
    the body was actually doing, which is a better conditioning variable than a 7-level
    posture label: EMG amplitude varies with movement INTENSITY, not only with joint
    configuration.

    Returns a Series aligned to df.index; trials with no IMU sensor get NaN, never zero —
    a silently-zero channel is worse than an absent one.
    """
    import numpy as np
    import pandas as pd
    work = df if limit is None else df.iloc[:limit]
    vals = {}
    for pos in range(len(work)):
        try:
            raw = provider(work.iloc[pos], want="acc")
        except Exception:
            raw = None
        if raw is None:
            vals[work.index[pos]] = np.nan
            continue
        a = np.asarray(raw, float)
        a = a[np.isfinite(a)]
        vals[work.index[pos]] = float(np.log1p(np.sqrt(np.mean(a ** 2)))) if a.size else np.nan
    return pd.Series(vals, name="acc_energy").reindex(df.index)
