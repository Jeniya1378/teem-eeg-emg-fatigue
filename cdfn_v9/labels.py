"""Targets and training pairs of the earlier SPAN version.

Within-participant percentile ranks, removal of the monotone session trend, composite targets and pair sets.
TEEM uses only the raw ratings.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

log = logging.getLogger("cdfn_v9.labels")


# --------------------------------------------------------------------- primitives
def percentile_rank(v: np.ndarray, method: str = "average") -> np.ndarray:
    v = np.asarray(v, float)
    return rankdata(v, method=method) / max(1, len(v))


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    r = spearmanr(a, b).correlation
    return 0.0 if not np.isfinite(r) else float(r)


def _isotonic_residual(y: np.ndarray, x: np.ndarray, min_trials: int) -> np.ndarray:
    """y - E[y | x] under a monotone-nondecreasing fit; linear when trials are few."""
    if len(y) < min_trials or np.std(x) < 1e-9:
        if np.std(x) < 1e-9:
            return y - y.mean()
        b = np.polyfit(x, y, 1)
        return y - (b[0] * x + b[1])
    try:
        from sklearn.isotonic import IsotonicRegression
        iso = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(x, y)
        return y - iso.predict(x)
    except Exception:
        b = np.polyfit(x, y, 1)
        return y - (b[0] * x + b[1])


def _rank_linear_residual(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Remove the linear-on-ranks component, which kills the Spearman term directly."""
    if len(y) < 3 or np.std(x) < 1e-9:
        return y - y.mean()
    rx = rankdata(x).astype(float)
    rx = (rx - rx.mean()) / (rx.std() + 1e-12)
    return y - (np.dot(y - y.mean(), rx) / len(rx)) * rx


def iterative_residual(y: np.ndarray, trial_index: np.ndarray, max_iter: int = 10,
                       tol: float = 0.02, min_trials: int = 15) -> Tuple[np.ndarray, Dict]:
    """Alternate isotonic residualisation, a rank-linear correction, and a rank transform
    until |spearman(y, trial_index)| < tol.

    A single isotonic residual is not enough: it removes the monotone conditional mean but
    can leave a rank correlation large enough that the counter-temporal fraction stays well
    away from 0.5. The rank transform between iterations is monotone, so it preserves the
    Spearman statistic exactly and only re-standardises the scale.
    """
    before = _spearman(y, trial_index)
    cur = np.asarray(y, float).copy()
    n_iter = 0
    for it in range(max_iter):
        n_iter = it + 1
        cur = _isotonic_residual(cur, trial_index, min_trials)
        if abs(_spearman(cur, trial_index)) > tol:
            cur = _rank_linear_residual(cur, trial_index)
        cur = percentile_rank(cur) - 0.5
        if abs(_spearman(cur, trial_index)) < tol:
            break
    after = _spearman(cur, trial_index)
    return cur, {"spearman_before": round(before, 4), "spearman_after": round(after, 4),
                 "iterations": n_iter, "converged": bool(abs(after) < tol)}


def residualise_per_subject(v: np.ndarray, subj: np.ndarray, ti: np.ndarray, cfg: Dict
                            ) -> Tuple[np.ndarray, pd.DataFrame]:
    L = cfg["labels"]
    out = np.zeros(len(v), float)
    rows = []
    for s in pd.unique(subj):
        m = subj == s
        r, info = iterative_residual(v[m], ti[m], int(L["residual_max_iter"]),
                                     float(L["residual_spearman_tol"]),
                                     int(L["isotonic_min_trials"]))
        out[m] = r
        rows.append({"participant": str(s), "n_trials": int(m.sum()), **info})
    return out, pd.DataFrame(rows)


# --------------------------------------------------------------------- build
def build_targets(df: pd.DataFrame, cfg: Dict, head_frames: Optional[Dict] = None
                  ) -> Tuple[pd.DataFrame, Dict, Dict]:
    """Targets of the earlier SPAN version and their pair sets.

    Raw axes are per-subject percentile ranks of the two ratings; each is then given the
    SAME residualisation so the four are directly comparable.
    """
    L = cfg["labels"]
    subj = df["participant"].to_numpy()
    ti = df["trial_index"].to_numpy(float)
    n = len(df)

    rb, rv = np.zeros(n), np.zeros(n)
    for s in pd.unique(subj):
        m = subj == s
        rb[m] = percentile_rank(df.loc[m, "borg"].to_numpy(), L["rank_method"])
        rv[m] = percentile_rank(df.loc[m, "vas"].to_numpy(), L["rank_method"])

    raw = {"y_borg_resid": rb, "y_vas_resid": rv,
           "y_mean_resid": (rb + rv) / 2.0, "y_diff_resid": (rb - rv) / 2.0}

    Y, logs = {}, {}
    for name, v in raw.items():
        Y[name], logs[name] = residualise_per_subject(v, subj, ti, cfg)
    Ydf = pd.DataFrame(Y, index=df.index)

    # ---- the two arm-specific targets. `y_central_fatigue` is built from head features,
    # so the features that build it are excluded from the head arm downstream; see
    # `central_target.py` for the guard and the circularity measurement.
    central_report: Dict = {}
    if head_frames is not None and cfg["v9"].get("central_target_enable", True):
        from . import central_target as CT
        try:
            yc, central_report = CT.build(head_frames, df, cfg)
            Ydf["y_central_fatigue"] = yc
            comp, comp_rep = CT.composite(Ydf["y_borg_resid"].to_numpy(), yc, cfg)
            Ydf["y_composite"] = comp
            central_report["composite"] = comp_rep
            frame_full = head_frames[cfg["head_schemes"][0]]["raw"]
            central_report["circularity"] = CT.circularity_report(yc, frame_full, df)
        except Exception as e:
            log.error("y_central_fatigue could not be built (%s: %s) — the composite "
                      "target is unavailable and the run falls back to y_borg_resid",
                      type(e).__name__, e)

    # ---- TRACK B: posture-residualised targets. Registered here so that `pairs` below
    # picks them up from Ydf.columns and the whole pipeline runs them unchanged.
    if cfg["v9"].get("posture_free_targets", False):
        try:
            from .posture import add_posture_free_targets
            Ydf, pfree_rep = add_posture_free_targets(Ydf, df)
            log.info("Track B: posture-residualised targets %s",
                     [c for c in Ydf.columns if c.endswith("_pfree")])
        except Exception as e:
            pfree_rep = {"error": f"{type(e).__name__}: {e}"}
            log.error("posture-free targets could not be built: %s", pfree_rep["error"])
    else:
        pfree_rep = {}

    # ---- POSTURE AS A PARALLEL TARGET. One-vs-rest binary columns, so the entire model
    # zoo (fusion, gates, PC-VCF, oracles, controls) runs on them unchanged and lands on
    # the same ct_wsub_auroc scale as the fatigue table.
    if cfg["v9"].get("exo_target", False):
        try:
            from .posture import add_exo_target
            Ydf, exo_rep = add_exo_target(Ydf, df)
        except Exception as e:
            exo_rep = {"error": f"{type(e).__name__}: {e}"}
            log.error("exo target failed: %s", exo_rep["error"])
    else:
        exo_rep = {}

    if cfg["v9"].get("posture_targets", False):
        try:
            from .posture import add_posture_targets
            Ydf, post_rep = add_posture_targets(
                Ydf, df, only=cfg["v9"].get("posture_target_levels") or None)
        except Exception as e:
            post_rep = {"error": f"{type(e).__name__}: {e}"}
            log.error("posture parallel targets failed: %s", post_rep["error"])
    else:
        post_rep = {}

    pairs = {k: make_pairs(df, Ydf[k].to_numpy(),
                           float(L["margin_sd"]) * float(np.std(Ydf[k].to_numpy())))
             for k in Ydf.columns}

    report = {"n_trials": n, "n_subjects": int(df["participant"].nunique()),
              "sd": {k: round(float(np.std(Ydf[k])), 4) for k in Ydf.columns},
              "margin_sd": float(L["margin_sd"]),
              "residualisation": {k: v.to_dict("records") for k, v in logs.items()},
              "central_target": central_report, "posture_free": pfree_rep,
              "posture_targets": post_rep,
              "exo_target": exo_rep,
              "pairs": {}}

    for k, p in pairs.items():
        npairs = len(p["i"])
        tied = p["tied_index"]
        ct_all = float(p["counter_temporal"].mean()) if npairs else np.nan
        ct_untied = (float(p["counter_temporal"][~tied].mean())
                     if npairs and (~tied).any() else np.nan)
        lo, hi = L["ct_fraction_band"]
        report["pairs"][k] = {
            "n_pairs": int(npairs),
            "n_counter_temporal": int(p["counter_temporal"].sum()) if npairs else 0,
            "ct_fraction_all": round(ct_all, 4) if np.isfinite(ct_all) else None,
            "tied_index_fraction": round(float(tied.mean()), 4) if npairs else None,
            "ct_fraction_untied": round(ct_untied, 4) if np.isfinite(ct_untied) else None,
            "ct_fraction_ok": bool(np.isfinite(ct_untied) and lo <= ct_untied <= hi),
        }
        if not report["pairs"][k]["ct_fraction_ok"]:
            log.warning("target %s: counter-temporal fraction on untied pairs is %s, "
                        "outside [%.2f, %.2f] — trial index is not fully removed",
                        k, report["pairs"][k]["ct_fraction_untied"], lo, hi)

    log.info("targets: %s | primary %s | ct fraction (untied) %s",
             ", ".join(Ydf.columns), cfg["primary_target"],
             report["pairs"][cfg["primary_target"]]["ct_fraction_untied"])
    return Ydf, pairs, report


def make_pairs(df: pd.DataFrame, y: np.ndarray, margin_abs: float) -> Dict[str, np.ndarray]:
    """Within-subject oriented pairs; index `i` is the higher-rated trial. Never crosses
    subjects.

    `counter_temporal` is `trial_index[i] < trial_index[j]`, STRICTLY. A pair whose two
    trials share a trial number counts as NOT counter-temporal — that is the conservative
    choice, since a tied pair carries no temporal contrast in either direction, and the
    diagnostic fraction is therefore judged on untied pairs only.
    """
    ti = df["trial_index"].to_numpy(float)
    pos = {ix: k for k, ix in enumerate(df.index)}
    hi: List[int] = []
    lo: List[int] = []
    dy: List[float] = []
    ct: List[bool] = []
    tied: List[bool] = []
    for _, g in df.groupby("participant", sort=False):
        loc = np.array([pos[i] for i in g.index])
        yy, tt = y[loc], ti[loc]
        for a in range(len(loc)):
            d = yy[a] - yy[a + 1:]
            keep = np.abs(d) >= margin_abs
            if not keep.any():
                continue
            for off in np.nonzero(keep)[0]:
                b = a + 1 + off
                h, l = (loc[a], loc[b]) if d[off] > 0 else (loc[b], loc[a])
                hi.append(int(h)); lo.append(int(l)); dy.append(float(abs(d[off])))
                ct.append(bool(ti[h] < ti[l])); tied.append(bool(ti[h] == ti[l]))
    return {"i": np.array(hi, int), "j": np.array(lo, int), "dy": np.array(dy, float),
            "counter_temporal": np.array(ct, bool), "tied_index": np.array(tied, bool)}


def pair_subjects(df: pd.DataFrame, pairs: Dict) -> np.ndarray:
    """Subject label for each pair. Pairs never cross subjects, so `i` suffices."""
    subj = df["participant"].to_numpy()
    return subj[pairs["i"]] if len(pairs["i"]) else np.array([])
