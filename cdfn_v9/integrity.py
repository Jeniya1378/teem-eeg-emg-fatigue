"""EEG channel-integrity audit per trial (flat, deviant and poorly correlated channels; limited
interpolation). Used by features.head."""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

log = logging.getLogger("cdfn_v9.integrity")


# =========================================================================== detection
def detect_bad_channels(X: np.ndarray, fs: float, names: List[str], cfg: Dict
                        ) -> Tuple[List[int], pd.DataFrame]:
    """Flag channels on three independent criteria. X: [T, Ch], un-referenced.

    Three criteria rather than one, because they fail differently:

      flat        a dead electrode, or one that lost contact entirely
      deviation   amplitude wildly out of family with the rest of the montage
      correlation a channel uncorrelated with every neighbour is measuring its own noise

    A high-frequency-noise criterion is deliberately NOT used. On this montage the 20-60 Hz
    band is the cranial-EMG feature family — flagging channels for having power there would
    reject exactly the electrodes carrying the signal.
    """
    I = cfg["integrity"]
    Ch = X.shape[1]
    sd = np.nanstd(X, axis=0)
    med_sd = float(np.nanmedian(sd))
    mad_sd = float(np.nanmedian(np.abs(sd - med_sd))) * 1.4826 + 1e-12

    with np.errstate(invalid="ignore"):
        C = np.corrcoef(np.nan_to_num(X).T)
    np.fill_diagonal(C, np.nan)
    max_corr = np.nanmax(np.abs(C), axis=1) if Ch > 1 else np.ones(Ch)

    # The correlation criterion is RELATIVE, not absolute. How strongly neighbouring
    # electrodes correlate depends on the reference scheme, the montage density and the
    # subject's own signal-to-noise; a fixed threshold flags every channel on a montage
    # that is simply less correlated overall, which is how a detector ends up rejecting an
    # entire cohort. A channel is suspect when it is an OUTLIER against the other channels
    # of the same recording, with the absolute floor kept only as a backstop for a channel
    # correlated with nothing at all.
    med_c = float(np.nanmedian(max_corr)) if Ch > 1 else 1.0
    mad_c = float(np.nanmedian(np.abs(max_corr - med_c))) * 1.4826 + 1e-12

    rows = []
    bad = []
    for c in range(Ch):
        flat = bool(sd[c] < I["flat_std"])
        dev = float(abs(sd[c] - med_sd) / mad_sd)
        deviant = bool(dev > I["deviation_mad"])
        rel_c = float((med_c - max_corr[c]) / mad_c) if np.isfinite(max_corr[c]) else 0.0
        uncorr = bool(np.isfinite(max_corr[c])
                      and rel_c > I["correlation_outlier_mad"]
                      and max_corr[c] < I["min_correlation"])
        is_bad = flat or deviant or uncorr
        if is_bad:
            bad.append(c)
        rows.append({"channel": names[c] if c < len(names) else str(c), "index": c,
                     "sd": round(float(sd[c]), 5), "deviation_mad": round(dev, 3),
                     "max_abs_corr": round(float(max_corr[c]), 4)
                     if np.isfinite(max_corr[c]) else np.nan,
                     "corr_outlier_mad": round(rel_c, 3),
                     "flat": flat, "deviant": deviant, "uncorrelated": uncorr,
                     "bad": is_bad})
    return bad, pd.DataFrame(rows)


# =========================================================================== rank audit
def eigen_audit(X: np.ndarray, cfg: Dict) -> Dict:
    """Eigenvalue spectrum of the RAW sample covariance — before any regularisation.

    Reports the pre- and post-regularisation minimum eigenvalue together. A large gap
    between them is the whole point: it is the amount of rank deficiency that shrinkage
    would have concealed.
    """
    I = cfg["integrity"]
    Xc = np.nan_to_num(X - np.nanmean(X, axis=0))
    n, Ch = Xc.shape
    if n < Ch + 2:
        return {"n_channels": Ch, "status": "too_few_samples"}
    S = (Xc.T @ Xc) / max(n - 1, 1)
    ev = np.linalg.eigvalsh(S)
    ev = np.sort(ev)[::-1]
    tot = float(ev.sum()) + 1e-30
    tol = float(ev.max()) * Ch * np.finfo(float).eps
    rank = int((ev > max(tol, I["rank_eigenvalue_floor"])).sum())

    # what OAS-style shrinkage would report instead
    shrunk = S + np.eye(Ch) * (float(np.trace(S)) / Ch) * I["shrinkage_alpha"]
    ev_s = np.sort(np.linalg.eigvalsh(shrunk))[::-1]

    # effective rank (participation ratio of the normalised spectrum): a continuous
    # measure that does not depend on where a hard threshold is placed
    p = ev / tot
    p = p[p > 0]
    eff = float(np.exp(-(p * np.log(p)).sum())) if len(p) else np.nan

    return {"n_channels": int(Ch),
            "rank_raw": rank,
            "rank_deficient": bool(rank < Ch),
            "effective_rank": round(eff, 3),
            "min_eigenvalue_raw": float(ev[-1]),
            "min_eigenvalue_after_shrinkage": float(ev_s[-1]),
            "condition_number_raw": float(ev[0] / (ev[-1] + 1e-300)),
            "condition_number_after_shrinkage": float(ev_s[0] / (ev_s[-1] + 1e-300)),
            "variance_in_top_half": round(float(ev[:max(Ch // 2, 1)].sum() / tot), 4),
            "status": "ok"}


# =========================================================================== repair
def interpolate(X: np.ndarray, bad: List[int], cfg: Dict, names: Optional[List[str]] = None
                ) -> Tuple[np.ndarray, Dict]:
    """Replace capped-count bad channels with the mean of their good neighbours.

    The cap is the point. Below it, repair is a reasonable convenience. Above it, the
    channel set stops being an independent measurement of anything, so the channels are
    LEFT AS THEY ARE and the trial is flagged — a flagged subject can be excluded or
    down-weighted downstream, whereas a silently rebuilt one cannot even be detected.
    """
    I = cfg["integrity"]
    Ch = X.shape[1]
    cap = int(np.floor(I["max_interp_fraction"] * Ch))
    info = {"n_channels": Ch, "n_bad": len(bad), "cap": cap,
            "bad_channels": [names[c] if names and c < len(names) else str(c)
                             for c in bad]}
    if not bad:
        info.update({"interpolated": 0, "flagged": False, "action": "none needed"})
        return X, info
    if len(bad) > cap:
        info.update({"interpolated": 0, "flagged": True,
                     "action": f"NOT interpolated — {len(bad)} bad channels exceeds the "
                               f"{I['max_interp_fraction']:.0%} cap ({cap}); the channels "
                               f"are left in place and the trial is flagged"})
        return X, info

    good = [c for c in range(Ch) if c not in bad]
    if len(good) < I["min_good_channels"]:
        info.update({"interpolated": 0, "flagged": True,
                     "action": f"NOT interpolated — only {len(good)} good channels remain"})
        return X, info
    Y = X.copy()
    for c in bad:
        Y[:, c] = np.nanmean(X[:, good], axis=1)
    info.update({"interpolated": len(bad), "flagged": False,
                 "action": f"interpolated {len(bad)}/{Ch} from the good-channel mean"})
    return Y, info


def audit_trial(X: np.ndarray, fs: float, names: List[str], cfg: Dict
                ) -> Tuple[np.ndarray, Dict]:
    """Full Stage 1 for one trial: detect -> audit rank -> capped repair -> re-audit.

    Returns the (possibly repaired) signal and one record. The rank audit runs BEFORE and
    AFTER repair, because interpolation is precisely the operation that destroys rank, and
    a single post-repair number would show a healthy matrix that repair had just broken.
    """
    bad, table = detect_bad_channels(X, fs, names, cfg)
    before = eigen_audit(X, cfg)
    Y, rep = interpolate(X, bad, cfg, names)
    after = eigen_audit(Y, cfg) if rep["interpolated"] else before
    rec = {**rep,
           "rank_before_repair": before.get("rank_raw"),
           "rank_after_repair": after.get("rank_raw"),
           "effective_rank_before": before.get("effective_rank"),
           "effective_rank_after": after.get("effective_rank"),
           "min_eigenvalue_raw": before.get("min_eigenvalue_raw"),
           "min_eigenvalue_after_shrinkage": before.get("min_eigenvalue_after_shrinkage"),
           "condition_number_raw": before.get("condition_number_raw"),
           "rank_deficient": before.get("rank_deficient")}
    return Y, rec


def summarise(records: List[Dict], cfg: Dict) -> Dict:
    """Cohort-level integrity, in the form the report prints."""
    if not records:
        return {}
    df = pd.DataFrame(records)
    out = {
        "n_trials": int(len(df)),
        "n_flagged_over_cap": int(df.get("flagged", pd.Series(dtype=bool)).sum()),
        "mean_bad_channels": round(float(df["n_bad"].mean()), 3) if "n_bad" in df else None,
        "mean_interpolated": round(float(df["interpolated"].mean()), 3)
        if "interpolated" in df else None,
        "n_rank_deficient": int(df.get("rank_deficient", pd.Series(dtype=bool)).sum()),
        "frac_rank_deficient": round(float(df.get("rank_deficient",
                                                  pd.Series(dtype=float)).mean()), 4)
        if "rank_deficient" in df else None,
    }
    if "min_eigenvalue_raw" in df and "min_eigenvalue_after_shrinkage" in df:
        out["median_min_eigenvalue_raw"] = float(df["min_eigenvalue_raw"].median())
        out["median_min_eigenvalue_after_shrinkage"] = float(
            df["min_eigenvalue_after_shrinkage"].median())
        out["shrinkage_conceals_factor"] = round(float(
            df["min_eigenvalue_after_shrinkage"].median()
            / (df["min_eigenvalue_raw"].median() + 1e-300)), 1)
    if "effective_rank_before" in df:
        out["median_effective_rank"] = round(float(df["effective_rank_before"].median()), 2)
    if out["n_flagged_over_cap"]:
        log.warning("channel integrity: %d/%d trials exceeded the %.0f%% interpolation cap "
                    "and were left unrepaired and FLAGGED", out["n_flagged_over_cap"],
                    out["n_trials"], cfg["integrity"]["max_interp_fraction"] * 100)
    if out.get("n_rank_deficient"):
        log.warning("channel integrity: %d/%d trials are RANK DEFICIENT on the raw "
                    "covariance spectrum (median effective rank %s of %s channels)",
                    out["n_rank_deficient"], out["n_trials"],
                    out.get("median_effective_rank"), df["n_channels"].median()
                    if "n_channels" in df else "?")
    return out


def per_subject(records: List[Dict], participants: List[str]) -> pd.DataFrame:
    """Integrity per subject — the granularity at which exclusion decisions get made."""
    if not records or len(records) != len(participants):
        return pd.DataFrame()
    df = pd.DataFrame(records)
    df["participant"] = participants
    agg = df.groupby("participant").agg(
        n_trials=("n_bad", "size"),
        mean_bad_channels=("n_bad", "mean"),
        mean_interpolated=("interpolated", "mean"),
        n_flagged=("flagged", "sum"),
        frac_rank_deficient=("rank_deficient", "mean"),
        median_effective_rank=("effective_rank_before", "median"),
    ).round(3).reset_index()
    return agg.sort_values("frac_rank_deficient", ascending=False)
