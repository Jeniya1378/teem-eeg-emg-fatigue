"""Expanded EEG-derived mental-fatigue marker.

Used by run_mental_fatigue for the composite mental target of the earlier SPAN version (not a TEEM target).
"""
from __future__ import annotations

import logging
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

log = logging.getLogger("cdfn_v9.central_v2")

COMPONENTS_V2: Dict[str, Dict] = {
    "frontal_theta":     {"prefixes": ("cortical_theta_frontal",
                                       "fatigue_marker_theta_beta_frontal",
                                       "fatigue_marker_frontal_theta"),
                          "weight": 0.20, "sign": +1},
    "theta_alpha_beta":  {"prefixes": ("fatigue_marker_theta_alpha_beta",
                                       "fatigue_marker_fatigue_index",
                                       "fatigue_marker_theta_beta_global"),
                          "weight": 0.20, "sign": +1},
    "posterior_alpha":   {"prefixes": ("fatigue_marker_posterior_alpha",
                                       "fatigue_marker_alpha_posterior"),
                          "weight": 0.15, "sign": +1},
    "alpha_peak_slow":   {"prefixes": ("cortical_alpha_peak_freq",
                                       "fatigue_marker_alpha_peak"),
                          "weight": 0.10, "sign": -1},
    "blink_rate":        {"prefixes": ("ocular_blink_rate_per_min",
                                       "fatigue_marker_blink_rate"),
                          "weight": 0.15, "sign": +1},
    "spectral_entropy":  {"prefixes": ("fatigue_marker_spectral_entropy",
                                       "cortical_spectral_entropy"),
                          "weight": 0.10, "sign": +1},
    "autonomic_arousal": {"prefixes": ("autonomic_impedance_proxy",),
                          "weight": 0.10, "sign": -1},
}

CONSTRUCTION_PREFIXES_V2: Tuple[str, ...] = tuple(
    p for c in COMPONENTS_V2.values() for p in c["prefixes"])


def _z(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, float)
    s = np.nanstd(v)
    return np.zeros_like(v) if s < 1e-12 else np.nan_to_num((v - np.nanmean(v)) / s)


def construction_columns_v2(frame: pd.DataFrame) -> List[str]:
    return [c for c in frame.columns
            if any(str(c).startswith(p) for p in CONSTRUCTION_PREFIXES_V2)]


def build_central_v2(frame: pd.DataFrame, subj: np.ndarray
                     ) -> Tuple[np.ndarray, Dict]:
    """Weighted sum of z-scored component means. Components with no matching column are
    skipped and the remaining weights renormalised, so a missing electrode site degrades
    the marker rather than silently zeroing a term."""
    parts, used, missing = [], {}, []
    for name, spec in COMPONENTS_V2.items():
        cols = [c for c in frame.columns
                if any(str(c).startswith(p) for p in spec["prefixes"])]
        if not cols:
            missing.append(name)
            continue
        block = np.nanmean(np.column_stack([_z(frame[c].to_numpy(float)) for c in cols]),
                           axis=1)
        parts.append(spec["sign"] * spec["weight"] * _z(block))
        used[name] = {"n_cols": len(cols), "weight": spec["weight"],
                      "sign": spec["sign"]}
    if not parts:
        raise ValueError("no central-fatigue components found in the head frame")
    total_w = sum(COMPONENTS_V2[n]["weight"] for n in used)
    y = np.sum(np.column_stack(parts), axis=1) / max(total_w, 1e-9)

    # rank and residualise within subject, as every other target is
    from .labels import iterative_residual, percentile_rank
    out = np.zeros(len(y))
    for s in np.unique(subj):
        m = subj == s
        rr = percentile_rank(y[m])
        rr, _ = iterative_residual(rr, np.arange(m.sum(), dtype=float))
        out[m] = rr
    rep = {"components_used": used, "components_missing": missing,
           "n_construction_columns": len(construction_columns_v2(frame))}
    log.info("central_v2: %d/%d components (%s) | %d construction columns excluded",
             len(used), len(COMPONENTS_V2), ", ".join(used), rep["n_construction_columns"])
    if missing:
        log.warning("central_v2: components with no matching column: %s", missing)
    return out, rep


def circularity_r2(frame: pd.DataFrame, y: np.ndarray) -> float:
    """R^2 of the ALLOWED head features on the finished target.

    Construction columns are removed first, so this measures what survives the exclusion —
    i.e. how much of the target the head arm can still reconstruct from what it is allowed
    to see. A high value means a head arm trained on this target is partly predicting its
    own inputs, and the absolute score cannot be read as evidence about the head sensor.
    """
    from sklearn.linear_model import RidgeCV
    drop = set(construction_columns_v2(frame))
    keep = [c for c in frame.columns if c not in drop]
    if len(keep) < 3:
        return float("nan")
    X = np.nan_to_num(frame[keep].to_numpy(float))
    X = (X - X.mean(0)) / (X.std(0) + 1e-8)
    yz = _z(y)
    try:
        m = RidgeCV(alphas=[1.0, 10.0, 100.0, 1000.0]).fit(X, yz)
        return float(1.0 - np.mean((yz - m.predict(X)) ** 2) / max(np.var(yz), 1e-12))
    except Exception:
        return float("nan")
