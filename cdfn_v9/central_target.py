"""EEG-derived central-fatigue marker and its circularity check.

Used by labels.py to build the composite targets of the earlier SPAN version; TEEM does not use these targets.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

log = logging.getLogger("cdfn_v9.central_target")

# Column PREFIXES used to build the target. Any head feature whose name starts with one of
# these is excluded from the head arm's design matrix.
CONSTRUCTION_PREFIXES: Tuple[str, ...] = (
    "fatigue_marker_theta_beta_frontal",
    "fatigue_marker_frontal_theta",
    "cortical_theta_frontal",
    "ocular_blink_rate_per_min",
    "fatigue_marker_blink_rate",
    "autonomic_impedance_proxy",
)

# The three components and their weights. Equal-ish by design: a weighting tuned to make
# the head arm look good would be the same circularity in a different place.
COMPONENTS: Dict[str, Dict] = {
    "frontal_theta": {"prefixes": ("cortical_theta_frontal",
                                   "fatigue_marker_theta_beta_frontal"),
                      "weight": 0.4, "sign": +1,
                      "rationale": "frontal midline theta rises with sustained cognitive "
                                   "load and time on task"},
    "blink_rate": {"prefixes": ("ocular_blink_rate_per_min", "fatigue_marker_blink_rate"),
                   "weight": 0.35, "sign": +1,
                   "rationale": "blink rate rises with drowsiness and central fatigue"},
    "autonomic_arousal": {"prefixes": ("autonomic_impedance_proxy",),
                          "weight": 0.25, "sign": -1,
                          "rationale": "skin-contact impedance falls as sweating rises; "
                                       "the sign is negative so the component increases "
                                       "with arousal like the other two"},
}


def _z(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, float)
    s = np.nanstd(v)
    return np.zeros_like(v) if s < 1e-12 else np.nan_to_num((v - np.nanmean(v)) / s)


def construction_columns(frame: pd.DataFrame) -> List[str]:
    """Head-feature columns that go INTO the target and must come OUT of the arm."""
    return [c for c in frame.columns
            if any(str(c).startswith(p) for p in CONSTRUCTION_PREFIXES)]


def filter_construction_features(frame: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Drop the construction columns. Returns (filtered frame, dropped names).

    This is the guard. It runs on every head design matrix whenever a central or composite
    target is active, and the dropped list is written to the run manifest.
    """
    drop = construction_columns(frame)
    return (frame.drop(columns=drop) if drop else frame), drop


def build(frames: Dict[str, Dict[str, pd.DataFrame]], df: pd.DataFrame, cfg: Dict,
          scheme: Optional[str] = None, view: str = "raw"
          ) -> Tuple[np.ndarray, Dict]:
    """Construct `y_central_fatigue` from the head features, per subject.

    Built from the `raw` view under the `raw` reference by default: the target must not be
    detrended, because the DETRENDING is applied afterwards by the same machinery the other
    targets get, and detrending twice would leave nothing.
    """
    from .labels import residualise_per_subject

    scheme = scheme or cfg["head_schemes"][0]
    frame = frames[scheme][view]
    subj = df["participant"].to_numpy()
    ti = df["trial_index"].to_numpy(float)

    parts, used, missing = [], {}, []
    for name, spec in COMPONENTS.items():
        cols = [c for c in frame.columns
                if any(str(c).startswith(p) for p in spec["prefixes"])]
        if not cols:
            missing.append(name)
            continue
        # per subject, so a subject's own baseline theta level does not become the signal
        comp = np.zeros(len(df))
        block = frame[cols].to_numpy(float)
        for s in pd.unique(subj):
            m = subj == s
            comp[m] = np.nanmean(np.column_stack([_z(block[m, k])
                                                  for k in range(block.shape[1])]), axis=1)
        parts.append(spec["sign"] * spec["weight"] * comp)
        used[name] = cols

    if not parts:
        raise RuntimeError("y_central_fatigue needs at least one component and none of "
                           f"{list(COMPONENTS)} matched any head feature column")
    raw = np.sum(np.vstack(parts), axis=0)

    # the SAME residualisation the other targets get, so the four are comparable and the
    # counter-temporal metric means the same thing for all of them
    y, resid_log = residualise_per_subject(raw, subj, ti, cfg)

    report = {
        "components_used": {k: len(v) for k, v in used.items()},
        "components_missing": missing,
        "n_construction_columns": len(construction_columns(frame)),
        "construction_columns": construction_columns(frame)[:40],
        "built_from": {"scheme": scheme, "view": view},
        "residual_converged": int(resid_log["converged"].sum()) if len(resid_log) else 0,
        "residual_n_subjects": int(len(resid_log)),
    }
    if missing:
        log.warning("y_central_fatigue is missing component(s) %s — the target is built "
                    "from the remainder and is NOT the intended construct", missing)
    log.info("y_central_fatigue: components %s | %d construction columns will be excluded "
             "from the head arm", {k: len(v) for k, v in used.items()},
             report["n_construction_columns"])
    return y, report


def composite(y_borg: np.ndarray, y_central: np.ndarray, cfg: Dict
              ) -> Tuple[np.ndarray, Dict]:
    """`y_composite = w_borg * y_borg_resid + w_central * y_central_fatigue`.

    Both terms are z-scored first. Without that the weights are meaningless — the two
    targets are on different scales, and a 0.6/0.4 split of unequal variances is not a
    0.6/0.4 split of information.
    """
    w_b = float(cfg["v9"]["composite_w_borg"])
    w_c = float(cfg["v9"]["composite_w_central"])
    zb, zc = _z(y_borg), _z(y_central)
    y = w_b * zb + w_c * zc
    r = float(np.corrcoef(zb, zc)[0, 1]) if np.std(zb) > 0 and np.std(zc) > 0 else np.nan
    rep = {"w_borg": w_b, "w_central": w_c,
           "corr_borg_central": round(r, 4) if np.isfinite(r) else None,
           "note": ("the two components are near-independent, so the composite carries "
                    "information neither has alone" if np.isfinite(r) and abs(r) < 0.3 else
                    "the two components are correlated — the composite is close to a "
                    "rescaling of one of them, and the 0.6/0.4 split buys less than it "
                    "appears to")}
    log.info("y_composite: %.2f*borg + %.2f*central | corr(components) = %s",
             w_b, w_c, rep["corr_borg_central"])
    return y, rep


def circularity_report(y_central: np.ndarray, frame_full: pd.DataFrame,
                       df: pd.DataFrame) -> Dict:
    """How much of the target survives in the features the head arm is ALLOWED to use.

    Three numbers, and the third is the one that matters:

      r2_construction  R^2 of the target on the columns that BUILT it. Near 1 by
                       construction — printed only to confirm the target is what it claims.
      r2_allowed       R^2 on the columns the arm may use AFTER exclusion. This is the
                       residual circularity. Near 1 means the guard failed and any head-arm
                       result on this target is an identity function.
      r2_drop          how much the exclusion actually removed.
    """
    from sklearn.linear_model import RidgeCV

    def _r2(X: np.ndarray, y: np.ndarray, subj: np.ndarray) -> float:
        if X.shape[1] == 0:
            return 0.0
        # within-subject, because the arm is evaluated within subject
        vals = []
        for s in np.unique(subj):
            m = subj == s
            if m.sum() < 8:
                continue
            Xi = np.nan_to_num(X[m])
            Xi = (Xi - Xi.mean(0)) / (Xi.std(0) + 1e-8)
            yi = y[m] - y[m].mean()
            if np.std(yi) < 1e-12:
                continue
            try:
                mdl = RidgeCV(alphas=np.logspace(-1, 4, 11)).fit(Xi, yi)
                vals.append(float(mdl.score(Xi, yi)))
            except Exception:
                continue
        return float(np.mean(vals)) if vals else np.nan

    subj = df["participant"].to_numpy()
    cons = construction_columns(frame_full)
    allowed = [c for c in frame_full.columns if c not in set(cons)]
    r2_c = _r2(frame_full[cons].to_numpy(float), y_central, subj) if cons else np.nan
    r2_a = _r2(frame_full[allowed].to_numpy(float), y_central, subj) if allowed else np.nan

    verdict = ("SAFE — the allowed features explain little of the target directly"
               if np.isfinite(r2_a) and r2_a < 0.35 else
               "MARGINAL — the allowed features explain a substantial share of the target; "
               "read head-arm results on this target with that in mind"
               if np.isfinite(r2_a) and r2_a < 0.7 else
               "CIRCULAR — the allowed features nearly reconstruct the target. A head arm "
               "trained on it is predicting its own inputs and the result is meaningless.")
    out = {"r2_construction_columns": round(r2_c, 4) if np.isfinite(r2_c) else None,
           "r2_allowed_columns": round(r2_a, 4) if np.isfinite(r2_a) else None,
           "n_construction": len(cons), "n_allowed": len(allowed), "verdict": verdict}
    if not (np.isfinite(r2_a) and r2_a < 0.7):
        log.error("CIRCULARITY: y_central_fatigue is %.3f-explained by the features the "
                  "head arm is allowed to use. %s", r2_a if np.isfinite(r2_a) else -1,
                  verdict)
    else:
        log.info("circularity check: r2(allowed features -> y_central) = %.3f — %s",
                 r2_a, verdict.split(" — ")[0])
    return out
