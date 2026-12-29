"""EEG window features in named groups (band power and spectral fatigue markers, ocular/blink,
cranial EMG, motion, autonomic proxies), with the channel-integrity audit per trial."""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.signal import welch

from .. import integrity as INTEG, preprocess as PP

log = logging.getLogger("cdfn_v9.features.head")

GROUPS = ("cranial_emg", "ocular", "motion", "autonomic", "cortical", "fatigue_marker",
          "session_trend")


def _psd(win: np.ndarray, fs: float):
    """win: [T, Ch] -> (freqs, psd [Ch, F])."""
    f, p = welch(win, fs=fs, nperseg=int(min(512, len(win))), axis=0)
    return f, p.T + 1e-20


def _band(psd: np.ndarray, freqs: np.ndarray, lo: float, hi: float) -> np.ndarray:
    m = (freqs >= lo) & (freqs < hi)
    return psd[:, m].sum(1) if m.any() else np.zeros(psd.shape[0])


def _idx(names: List[str], want: List[str]) -> List[int]:
    up = [str(n).upper() for n in names]
    return [up.index(w) for w in want if w in up]


def window_features(win: np.ndarray, names: List[str], fs: float, cfg: Dict
                    ) -> Dict[str, float]:
    """One window -> the five window-scale groups. Ocular is trial-scale, see below."""
    B, S = cfg["bands"], cfg["sites"]
    freqs, psd = _psd(win, fs)
    total = psd.sum(1) + 1e-20
    out: Dict[str, float] = {}

    # ------------------------------------------------------------------ cranial EMG
    bp = _band(psd, freqs, *B["cranial_emg"])
    sites = _idx(names, S["cranial_emg"])
    out["cranial_emg_allch"] = float(np.log10(bp.mean() + 1e-20))
    out["cranial_emg_ratio"] = float((bp / total).mean())
    if sites:
        out["cranial_emg_temporal"] = float(np.log10(bp[sites].mean() + 1e-20))
        out["cranial_emg_temporal_ratio"] = float((bp[sites] / total[sites]).mean())

    # ------------------------------------------------------------------ motion
    bm = _band(psd, freqs, *B["motion"])
    out["motion_power"] = float(np.log10(bm.mean() + 1e-20))
    out["motion_ratio"] = float((bm / total).mean())
    m = (freqs >= B["motion"][0]) & (freqs < B["motion"][1])
    if m.any():
        sub = psd[:, m].mean(0)
        out["motion_dominant_hz"] = float(freqs[m][int(np.argmax(sub))])
        pn = sub / (sub.sum() + 1e-30)
        out["motion_band_entropy"] = float(-(pn * np.log(pn + 1e-30)).sum()
                                           / np.log(max(len(pn), 2)))
        out["motion_peak_prominence"] = float(sub.max() / (np.median(sub) + 1e-30))

    # ------------------------------------------------------------------ autonomic
    rms = np.sqrt((win ** 2).mean(0))
    d = np.diff(win, axis=0)
    out["autonomic_rms"] = float(np.log10(rms.mean() + 1e-20))
    out["autonomic_rms_chvar"] = float(np.log10(rms.var() + 1e-20))
    out["autonomic_dc_offset"] = float(np.abs(win.mean(0)).mean())
    out["autonomic_impedance_proxy"] = float(np.log10(
        (d ** 2).mean() / ((win ** 2).mean() + 1e-20) + 1e-20))

    # ------------------------------------------------------------------ cortical
    fr = _idx(names, S["frontal"])
    for band in ("theta", "alpha", "beta"):
        b = _band(psd, freqs, *B[band])
        out[f"cortical_{band}_rel"] = float((b / total).mean())
        if fr:
            out[f"cortical_{band}_frontal"] = float(np.log10(b[fr].mean() + 1e-20))
    ma = (freqs >= B["alpha"][0]) & (freqs <= B["alpha"][1])
    if ma.any():
        out["cortical_alpha_peak_hz"] = float(freqs[ma][int(np.argmax(psd[:, ma].mean(0)))])
    mf = (freqs >= 3.0) & (freqs <= 30.0)
    if mf.sum() > 4:
        try:
            sl, ic = np.polyfit(np.log10(freqs[mf]), np.log10(psd[:, mf].mean(0)), 1)
            out["cortical_aperiodic_exponent"] = float(-sl)
            out["cortical_aperiodic_offset"] = float(ic)
        except Exception:
            pass

    # ------------------------------------------------------------------ spectral fatigue markers
    post = _idx(names, S["posterior"])
    fl, frt = _idx(names, S["frontal_left"]), _idx(names, S["frontal_right"])
    a_all = _band(psd, freqs, *B["alpha"])
    t_all = _band(psd, freqs, *B["theta"])
    b_all = _band(psd, freqs, *B["beta"])
    lo_a = _band(psd, freqs, *B["low_alpha"])
    hi_a = _band(psd, freqs, *B["high_alpha"])

    if post:
        out["fatigue_marker_alpha_posterior"] = float(np.log10(a_all[post].mean() + 1e-20))
        out["fatigue_marker_alpha_posterior_rel"] = float((a_all[post] / total[post]).mean())
    out["fatigue_marker_alpha_lowhigh_ratio"] = float(
        np.log10((lo_a.mean() + 1e-20) / (hi_a.mean() + 1e-20)))
    if fr:
        out["fatigue_marker_theta_beta_frontal"] = float(
            np.log10((t_all[fr].mean() + 1e-20) / (b_all[fr].mean() + 1e-20)))
    out["fatigue_marker_theta_beta_global"] = float(
        np.log10((t_all.mean() + 1e-20) / (b_all.mean() + 1e-20)))
    out["fatigue_marker_theta_alpha"] = float(
        np.log10((t_all.mean() + 1e-20) / (a_all.mean() + 1e-20)))
    # (theta + alpha) / beta — the "fatigue index" of the driving-vigilance literature
    out["fatigue_marker_ta_over_b"] = float(
        np.log10((t_all.mean() + a_all.mean() + 1e-20) / (b_all.mean() + 1e-20)))
    if fl and frt:
        out["fatigue_marker_frontal_alpha_asym"] = float(
            np.log10(a_all[frt].mean() + 1e-20) - np.log10(a_all[fl].mean() + 1e-20))
    # ---- beta motor band (15-30 Hz). Distinguished from the generic `beta` band on
    # purpose: 13-15 Hz overlaps the sensorimotor mu rhythm and the upper alpha tail, so a
    # 13-30 Hz "beta" feature mixes motor drive with alpha attenuation and cannot be read
    # as either.
    b_motor = _band(psd, freqs, *B["beta_motor"])
    out["fatigue_marker_beta_motor"] = float(np.log10(b_motor.mean() + 1e-20))
    out["fatigue_marker_beta_motor_rel"] = float((b_motor / total).mean())
    if fr:
        out["fatigue_marker_beta_motor_frontal"] = float(
            np.log10(b_motor[fr].mean() + 1e-20))
    tmp = _idx(names, S["temporal"])
    if tmp:
        out["fatigue_marker_beta_motor_temporal"] = float(
            np.log10(b_motor[tmp].mean() + 1e-20))

    # ---- gamma (30-45 Hz). On a consumer headset this band is dominated by cranial EMG
    # rather than by cortical gamma, which is exactly why it is useful here and why it is
    # named as a fatigue marker rather than as a cortical one.
    gam = _band(psd, freqs, *B["gamma"])
    out["fatigue_marker_gamma"] = float(np.log10(gam.mean() + 1e-20))
    out["fatigue_marker_gamma_ratio"] = float((gam / total).mean())
    if tmp:
        out["fatigue_marker_gamma_temporal"] = float(np.log10(gam[tmp].mean() + 1e-20))

    # spectral entropy over 1-30 Hz: the spectrum flattens under fatigue
    ms = (freqs >= 1.0) & (freqs <= 30.0)
    if ms.sum() > 4:
        pn = psd[:, ms].mean(0)
        pn = pn / (pn.sum() + 1e-30)
        out["fatigue_marker_spectral_entropy"] = float(
            -(pn * np.log(pn + 1e-30)).sum() / np.log(max(len(pn), 2)))
    return out


# --------------------------------------------------------------------- ocular
def detect_blinks(x: np.ndarray, fs: float, cfg: Dict) -> Dict:
    """Blink detection on a band-passed ocular proxy, with a per-subject adaptive
    threshold at median + k*MAD.

    A fixed microvolt threshold is meaningless when the amplitude units of a consumer
    headset are uncertain, so the threshold adapts. Detection STATUS is returned so a
    failure is visible instead of silently producing a column of zeros.
    """
    B = cfg["bands"]["blink"]
    K = cfg["blink"]
    x = np.asarray(x, float)
    empty = {"count": 0, "amps": np.array([]), "durs": np.array([]),
             "peaks": np.array([], int)}
    if len(x) < int(0.5 * fs):
        return {**empty, "status": "too_short"}
    try:
        xf = PP.bandpass(x[:, None], fs, (B[0], min(B[1], fs / 2 * 0.95)))[:, 0]
    except Exception:
        xf = x - np.median(x)
    a = np.abs(xf - np.median(xf))
    mad = float(np.median(np.abs(a - np.median(a)))) * 1.4826
    thr = float(np.median(a) + K["mad_k"] * max(mad, 1e-12))
    above = a > thr
    if not above.any():
        return {**empty, "status": "no_suprathreshold_samples"}
    e = np.diff(above.astype(int))
    st = np.nonzero(e == 1)[0] + 1
    en = np.nonzero(e == -1)[0] + 1
    if above[0]:
        st = np.r_[0, st]
    if above[-1]:
        en = np.r_[en, len(a)]
    n = min(len(st), len(en))
    dmin, dmax = (int(v * fs / 1000.0) for v in K["duration_ms"])
    mind = int(K["min_interval_ms"] * fs / 1000.0)
    peaks, amps, durs = [], [], []
    last = -10 ** 9
    for s, e_ in zip(st[:n], en[:n]):
        if not (dmin <= e_ - s <= dmax):
            continue
        p = s + int(np.argmax(a[s:e_]))
        if p - last < mind:
            continue
        last = p
        peaks.append(p); amps.append(float(a[p])); durs.append((e_ - s) / fs)
    return {"count": len(peaks), "amps": np.array(amps), "durs": np.array(durs),
            "peaks": np.array(peaks, int), "status": "ok", "threshold": thr}


def trial_ocular(eeg: np.ndarray, names: List[str], fs: float, cfg: Dict) -> Dict[str, float]:
    """Ocular features at TRIAL scale — an 8 s window holds 1-3 blinks, which is not enough
    to estimate a rate from."""
    idx = _idx(names, cfg["sites"]["ocular"]) or list(range(min(4, eeg.shape[-1])))
    x = eeg[:, :, idx].mean(-1).reshape(-1)
    b = detect_blinks(x, fs, cfg)
    dur_s = len(x) / fs
    n = b["count"]
    out = {"ocular_blink_count": float(n),
           "ocular_blink_rate_per_min": float(n / max(dur_s, 1e-9) * 60.0),
           "ocular_blink_amp_mean": float(b["amps"].mean()) if n else 0.0,
           "ocular_blink_dur_mean": float(b["durs"].mean()) if n else 0.0}
    # Blink velocity. Amplitude alone confounds gain with dynamics; amplitude per
    # unit duration is the quantity the drowsiness literature actually reports.
    out["fatigue_marker_blink_velocity"] = float(
        (b["amps"] / (b["durs"] + 1e-9)).mean()) if n else 0.0
    out["fatigue_marker_blink_rate"] = out["ocular_blink_rate_per_min"]
    if n > 1:
        ibi = np.diff(b["peaks"]) / fs
        out["ocular_ibi_mean"] = float(ibi.mean())
        out["ocular_ibi_cv"] = float(ibi.std() / (ibi.mean() + 1e-9))
    else:
        out["ocular_ibi_mean"] = out["ocular_ibi_cv"] = 0.0
    out["_status"] = b["status"]
    return out


def within_trial_dynamics(seq: np.ndarray, cols: List[str]) -> Dict[str, float]:
    """Trial-scale dynamics across the trial's OWN windows. Clock-free by construction.

    `alpha_cv` is the coefficient of variation of alpha power across the windows of one
    trial: alpha becomes unstable before it drops, so its variability is an earlier marker
    than its level. It is a WITHIN-trial quantity, so it carries no session position.
    """
    out: Dict[str, float] = {}
    idx = {c: k for k, c in enumerate(cols)}
    for name, key in (("alpha_cv", "fatigue_marker_alpha_posterior"),
                      ("theta_cv", "cortical_theta_frontal"),
                      ("beta_motor_cv", "fatigue_marker_beta_motor")):
        k = idx.get(key)
        if k is None or seq.shape[0] < 2:
            continue
        v = seq[:, k]
        mu = float(np.nanmean(np.abs(v)))
        out[f"fatigue_marker_{name}"] = float(np.nanstd(v) / (mu + 1e-12))
    return out


def group_of(col: str) -> str:
    for g in GROUPS:
        if col.startswith(g):
            return g
    return "other"


def columns_for(frame: pd.DataFrame, group: str) -> List[str]:
    if group == "all":
        return list(frame.columns)
    return [c for c in frame.columns if c.startswith(group)]


# --------------------------------------------------------------------- driver
def extract(df: pd.DataFrame, provider, cfg: Dict, limit: Optional[int] = None,
            rejection_run: bool = False) -> Dict:
    """Per-trial, per-window head features under BOTH reference schemes.

    The full per-window sequence is retained because the within-trial view needs window
    ordering, and collapsing here would destroy it.
    """
    schemes = list(cfg["head_schemes"])
    work = df if limit is None else df.iloc[:limit]
    windows: Dict[str, Dict] = {s: {} for s in schemes}
    trial_rows: Dict[str, Dict] = {s: {} for s in schemes}
    cols: Optional[List[str]] = None
    prov, blink_status, meta_rows = [], [], []
    integrity_records: List[Dict] = []
    n_missing = 0

    for pos in range(len(work)):
        ix = work.index[pos]
        row = work.iloc[pos]
        raw = provider(row)
        if raw is None:
            n_missing += 1
            continue
        eeg, _emg, names, fs_trial, _fs_emg = raw
        eeg = np.asarray(eeg, float)
        if eeg.ndim != 3 or eeg.shape[0] == 0:
            n_missing += 1
            continue

        fs = float(fs_trial)
        cond, p = PP.condition_head(eeg, fs, cfg)

        # ---- Stage 1: channel integrity, audited BEFORE any regularisation could hide it
        if cfg.get("integrity", {}).get("enable", True):
            flat = cond.reshape(-1, cond.shape[-1])
            repaired, irec = INTEG.audit_trial(flat, fs, names, cfg)
            cond = repaired.reshape(cond.shape)
            irec["participant"] = str(row["participant"])
            integrity_records.append(irec)
            p["integrity"] = {k: irec[k] for k in
                              ("n_bad", "interpolated", "flagged", "rank_before_repair",
                               "rank_deficient") if k in irec}
        rej = None
        if rejection_run:
            cond, rej = PP.conventional_rejection(cond, fs, cfg)
            if len(cond) == 0:
                n_missing += 1
                continue
        p.update({"participant": str(row["participant"]), "n_windows": int(cond.shape[0]),
                  "rejection": rej})
        prov.append(p)

        for scheme in schemes:
            X = PP.apply_reference(cond, scheme)
            wm = []
            for w in range(X.shape[0]):
                d = window_features(X[w], names, fs, cfg)
                if cols is None:
                    cols = list(d.keys())
                wm.append([d.get(k, np.nan) for k in cols])
            seq = np.asarray(wm, np.float32)
            windows[scheme][ix] = seq
            oc = trial_ocular(X, names, fs, cfg)
            oc.update(within_trial_dynamics(seq, cols))
            blink_status.append({"trial": str(ix), "participant": str(row["participant"]),
                                 "scheme": scheme, "status": oc.pop("_status"),
                                 "count": oc["ocular_blink_count"]})
            trial_rows[scheme][ix] = oc

        meta_rows.append({"trial": ix, "participant": str(row["participant"]),
                          **sensor_metadata(cond, names, fs, cfg, p)})
        if (pos + 1) % 100 == 0:
            log.info("head features: %d/%d trials", pos + 1, len(work))

    keep = sorted(windows[schemes[0]].keys(), key=lambda k: list(work.index).index(k))
    out = {
        "window_cols": cols or [],
        "windows": windows,
        "trial_ocular": {s: pd.DataFrame([trial_rows[s].get(i, {}) for i in keep],
                                         index=keep) for s in schemes},
        "index": keep, "df": work.loc[keep],
        "provenance": prov, "provenance_summary": PP.summarise_provenance(prov),
        "blink_status": pd.DataFrame(blink_status),
        "metadata": pd.DataFrame(meta_rows).set_index("trial") if meta_rows
        else pd.DataFrame(),
        "n_missing": n_missing, "rejection_run": rejection_run,
        "integrity_records": integrity_records,
        "integrity": INTEG.summarise(integrity_records, cfg),
        "integrity_per_subject": INTEG.per_subject(
            integrity_records, [r.get("participant", "?") for r in integrity_records]),
    }
    n_ok = int((out["blink_status"]["status"] == "ok").sum()) if len(out["blink_status"]) else 0
    log.info("head features: %d trials, %d window features, %d unreadable | blink "
             "detection ok on %d/%d trial-scheme pairs", len(keep), len(cols or []),
             n_missing, n_ok, len(out["blink_status"]))
    return out


def sensor_metadata(cond: np.ndarray, names: List[str], fs: float, cfg: Dict,
                    prov: Dict) -> Dict[str, float]:
    """LABEL-FREE per-trial sensor descriptors, used by the unique-variance gate.

    These describe the RECORDING, not the physiology: how much alpha there is, how much
    motion, how noisy the contact is. They are available at deployment time for a subject
    with no labels, so the gate can be computed before the model's accuracy is known.
    """
    B, S = cfg["bands"], cfg["sites"]
    flat = cond.reshape(-1, cond.shape[-1])
    f, p = welch(flat, fs=fs, nperseg=int(min(512, len(flat))), axis=0)
    psd = p.T + 1e-20
    total = psd.sum(1) + 1e-20
    post = _idx(names, S["posterior"])
    fr = _idx(names, S["frontal"])
    a = _band(psd, f, *B["alpha"])
    t = _band(psd, f, *B["theta"])
    b = _band(psd, f, *B["beta"])
    mot = _band(psd, f, *B["motion"])
    d = np.diff(flat, axis=0)
    line = 0.0
    if prov.get("notch_hz"):
        lf = float(prov["notch_hz"])
        m = (f >= lf - 1.5) & (f <= lf + 1.5)
        line = float(psd[:, m].mean() / (psd.mean() + 1e-20)) if m.any() else 0.0
    return {
        "alpha_power_mean": float(np.log10((a[post] if post else a).mean() + 1e-20)),
        "alpha_power_rel": float(((a / total)[post] if post else a / total).mean()),
        "theta_beta_ratio": float(np.log10(((t[fr] if fr else t).mean() + 1e-20)
                                           / ((b[fr] if fr else b).mean() + 1e-20))),
        "motion_band_energy": float(np.log10(mot.mean() + 1e-20)),
        "signal_variance": float(np.log10(flat.var() + 1e-20)),
        "impedance_proxy": float(np.log10((d ** 2).mean()
                                          / ((flat ** 2).mean() + 1e-20) + 1e-20)),
        "flat_channel_rate": float(len(prov.get("flat_channels", []))
                                   / max(cond.shape[-1], 1)),
        "line_noise_ratio": float(line),
    }
