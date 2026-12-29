"""Signal conditioning for the window-based features and the raw-signal baselines.

EEG: 0.3 Hz high-pass and a 50/60 Hz notch applied only when line noise is present; an optional conventional cleaning
arm. EMG: band-pass 20-450 Hz (clamped to the Nyquist frequency), notch and envelope.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, sosfiltfilt, welch

log = logging.getLogger("cdfn_v9.preprocess")


# =========================================================================== filters
def _sos_filter(x: np.ndarray, fs: float, band, btype: str, order: int = 2) -> np.ndarray:
    """Zero-phase filter along axis 0. Returns x unchanged if the band is unusable."""
    ny = fs / 2.0
    if btype == "band":
        lo, hi = band
        lo, hi = max(lo, 0.01), min(hi, ny * 0.98)
        if hi <= lo:
            return x
        wn = [lo / ny, hi / ny]
    else:
        w = max(float(band), 0.01) / ny
        if not (0 < w < 1):
            return x
        wn = w
    try:
        sos = butter(order, wn, btype=btype, output="sos")
        return sosfiltfilt(sos, x, axis=0)
    except Exception as e:
        log.debug("filter failed (%s) — returning unfiltered", type(e).__name__)
        return x


def highpass(x: np.ndarray, fs: float, hz: float) -> np.ndarray:
    return _sos_filter(x, fs, hz, "high")


def bandpass(x: np.ndarray, fs: float, band: Tuple[float, float]) -> np.ndarray:
    return _sos_filter(x, fs, band, "band")


def lowpass(x: np.ndarray, fs: float, hz: float) -> np.ndarray:
    return _sos_filter(x, fs, hz, "low")


def detect_line_freq(x: np.ndarray, fs: float, candidates=(50.0, 60.0),
                     min_ratio: float = 4.0) -> Optional[float]:
    """Return the line frequency only if its PSD peak really stands above the neighbourhood.

    Notching unconditionally puts a notch where there may be signal. On a 128 Hz recording
    a 60 Hz notch sits right at the top of the cranial-EMG band, so this matters.
    """
    if fs / 2.0 <= min(candidates):
        return None
    sig = x.mean(1) if x.ndim > 1 else x
    try:
        f, p = welch(sig, fs=fs, nperseg=int(min(1024, len(sig))))
    except Exception:
        return None
    best, best_ratio = None, 0.0
    for c in candidates:
        if c >= fs / 2.0:
            continue
        m = (f >= c - 1.5) & (f <= c + 1.5)
        nb = ((f >= c - 6) & (f < c - 2)) | ((f > c + 2) & (f <= c + 6))
        if m.any() and nb.any():
            r = float(p[m].max() / (np.median(p[nb]) + 1e-30))
            if r > best_ratio:
                best, best_ratio = c, r
    return best if best_ratio > min_ratio else None


def notch(x: np.ndarray, fs: float, freq: float, q: float = 30.0) -> np.ndarray:
    """Notch the fundamental and its harmonics up to just below Nyquist."""
    out, f = x, float(freq)
    while f < fs / 2.0 * 0.95:
        try:
            b, a = iirnotch(f / (fs / 2.0), q)
            out = filtfilt(b, a, out, axis=0)
        except Exception:
            break
        f += float(freq)
    return out


# =========================================================================== head path
def condition_head(eeg: np.ndarray, fs: float, cfg: Dict) -> Tuple[np.ndarray, Dict]:
    """Artifact-preserving conditioning. eeg: [W, T, Ch] -> same shape.

    Returns the signal and an exact per-trial record of what was done to it.
    """
    P = cfg["pre"]
    W, T, Ch = eeg.shape
    X = np.asarray(eeg, float)
    prov: Dict = {"highpass_hz": P["head_highpass_hz"], "notch_hz": None,
                  "n_nonfinite": int((~np.isfinite(X)).sum()), "flat_channels": [],
                  "removed": "nothing — no ICA, no ASR, no CAR, no amplitude rejection"}
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    flat = X.reshape(-1, Ch)
    prov["flat_channels"] = np.nonzero(flat.std(0) < P["flatline_std"])[0].tolist()

    flat = highpass(flat, fs, P["head_highpass_hz"])
    if P["head_notch"]:
        lf = detect_line_freq(flat, fs, P["line_freq_candidates"], P["notch_detect_ratio"])
        prov["notch_hz"] = lf
        if lf is not None:
            flat = notch(flat, fs, lf, P["notch_q"])
    return flat.reshape(W, T, Ch), prov


def apply_reference(X: np.ndarray, scheme: str) -> np.ndarray:
    """`raw` keeps the as-recorded reference; `car` subtracts the across-channel mean.

    The reference scheme is an EXPERIMENTAL FACTOR, not a preprocessing choice. If an
    effect vanishes under CAR the signal is global — sweat, impedance, motion, whole-head
    EMG — rather than cortical or local. Both are always computed and both are reported;
    reporting only the better one converts a finding into a selection artifact.
    """
    if scheme == "car":
        return X - X.mean(axis=-1, keepdims=True)
    return X


def conventional_rejection(X: np.ndarray, fs: float, cfg: Dict, seed: int = 0
                           ) -> Tuple[np.ndarray, Dict]:
    """What standard EEG hygiene would have done. Used for ONE comparison arm.

    Amplitude rejection plus ICA-style removal of the highest-kurtosis (blink-like)
    components. The expected result is that head-arm performance DROPS; the size of that
    drop is the measurement of how much usable signal the standard pipeline discards.
    """
    P = cfg["pre"]
    W = X.shape[0]
    keep = np.abs(X).max(axis=(1, 2)) <= P["reject_amplitude_uv"]
    if keep.sum() < 2:
        order = np.argsort(np.abs(X).max(axis=(1, 2)))[:2]
        keep = np.zeros(W, bool)
        keep[order] = True
    Y = X[keep]
    removed = 0
    try:
        from sklearn.decomposition import FastICA
        flat = Y.reshape(-1, Y.shape[-1])
        n = int(min(12, flat.shape[1]))
        ica = FastICA(n_components=n, random_state=seed, whiten="unit-variance",
                      max_iter=300)
        S = ica.fit_transform(flat)
        z = (S - S.mean(0)) / (S.std(0) + 1e-9)
        kurt = (z ** 4).mean(0)
        drop = np.argsort(-kurt)[:int(P["reject_ica_components"])]
        S[:, drop] = 0.0
        removed = len(drop)
        Y = (S @ ica.mixing_.T + flat.mean(0)).reshape(Y.shape)
    except Exception as e:
        log.debug("ICA-style removal skipped (%s)", type(e).__name__)
    return Y, {"windows_in": int(W), "windows_kept": int(len(Y)),
               "ica_components_removed": int(removed),
               "amp_threshold_uv": P["reject_amplitude_uv"]}


# =========================================================================== EMG path
def condition_emg(emg: np.ndarray, fs: float, cfg: Dict) -> Tuple[np.ndarray, Dict]:
    """Band-pass + conditional notch. emg: [W, T, C] -> same shape.

    The envelope is computed separately (`emg_envelope`) because the spectral features
    need the band-passed signal and the amplitude features need the envelope.
    """
    P = cfg["pre"]
    W, T, C = emg.shape
    X = np.nan_to_num(np.asarray(emg, float), nan=0.0, posinf=0.0, neginf=0.0)
    lo, hi = P["emg_band_hz"]
    hi_eff = min(hi, fs / 2.0 * 0.98)
    prov = {"band_hz": [lo, hi_eff], "band_requested": list(P["emg_band_hz"]),
            "nyquist_clamped": bool(hi_eff < hi), "notch_hz": None,
            "note": ("fs is too low for the textbook 20-450 Hz surface-EMG band; median "
                     "frequency estimates are compressed relative to a high-rate recording"
                     if hi_eff < hi else "")}
    flat = X.reshape(-1, C)
    flat = bandpass(flat, fs, (lo, hi_eff))
    if P["emg_notch"]:
        lf = detect_line_freq(flat, fs, P["line_freq_candidates"], P["notch_detect_ratio"])
        prov["notch_hz"] = lf
        if lf is not None:
            flat = notch(flat, fs, lf, P["notch_q"])
    return flat.reshape(W, T, C), prov


def emg_envelope(x: np.ndarray, fs: float, cutoff_hz: float = 5.0) -> np.ndarray:
    """Linear envelope: full-wave rectify then low-pass. x: [T, C] -> [T, C]."""
    return lowpass(np.abs(x), fs, cutoff_hz)


# =========================================================================== provenance
def summarise_provenance(records: List[Dict]) -> Dict:
    """One line per policy decision, aggregated over trials — so the report can state what
    was done to the data without anyone having to read the code."""
    if not records:
        return {}
    notch_used = [r.get("notch_hz") for r in records if r.get("notch_hz")]
    flats = [len(r.get("flat_channels", [])) for r in records]
    return {"n_trials": len(records),
            "notch_applied_fraction": round(len(notch_used) / max(len(records), 1), 4),
            "notch_freqs": sorted(set(notch_used)),
            "mean_flat_channels_per_trial": round(float(np.mean(flats)), 3) if flats else 0.0,
            "trials_with_any_flat_channel": int(sum(1 for f in flats if f > 0)),
            "n_nonfinite_total": int(sum(r.get("n_nonfinite", 0) for r in records))}
