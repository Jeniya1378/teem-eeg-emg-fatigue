"""Trial-level feature views (raw, session-detrended, within-trial) built from the window
features."""
from __future__ import annotations

import logging
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

log = logging.getLogger("cdfn_v9.features.views")


def view_raw(windows: Dict, index: List, cols: List[str]) -> pd.DataFrame:
    rows = []
    for ix in index:
        w = windows.get(ix)
        rows.append(np.full(len(cols), np.nan) if w is None or len(w) == 0
                    else np.nanmean(w, axis=0))
    return pd.DataFrame(np.vstack(rows) if rows else np.zeros((0, len(cols))),
                        index=index, columns=cols)


def view_withintrial(windows: Dict, index: List, cols: List[str], min_windows: int
                     ) -> Tuple[pd.DataFrame, int]:
    names = ([f"{c}__slope" for c in cols] + [f"{c}__firstlast" for c in cols]
             + [f"{c}__var" for c in cols])
    rows, short = [], 0
    for ix in index:
        w = windows.get(ix)
        if w is None or len(w) < min_windows:
            short += 1
            rows.append(np.full(len(names), np.nan))
            continue
        W = len(w)
        x = np.arange(W, dtype=float)
        xc = x - x.mean()
        denom = float((xc ** 2).sum()) + 1e-12
        wc = np.nan_to_num(w - np.nanmean(w, axis=0, keepdims=True))
        rows.append(np.concatenate([(xc[:, None] * wc).sum(0) / denom,
                                    w[-1] - w[0],
                                    np.nanvar(w, axis=0)]))
    return pd.DataFrame(np.vstack(rows) if rows else np.zeros((0, len(names))),
                        index=index, columns=names), short


def view_detrended(raw: pd.DataFrame, df: pd.DataFrame, cfg: Dict) -> pd.DataFrame:
    """Per subject, per feature: residualise against trial index with the same machinery
    the target used. A fresh frame is returned rather than assigning in place, because the
    raw frame mixes float32 window features with the float64 trial-scale ocular block."""
    from ..labels import iterative_residual
    L = cfg["labels"]
    subj = df["participant"].to_numpy()
    ti = df["trial_index"].to_numpy(float)
    A = raw.to_numpy(float)
    Z = np.zeros_like(A)
    for s in pd.unique(subj):
        m = subj == s
        if m.sum() < 4:
            Z[m] = A[m] - np.nanmean(A[m], axis=0)
            continue
        for j in range(A.shape[1]):
            col = A[m, j]
            if not np.isfinite(col).all() or np.std(col) < 1e-12:
                Z[m, j] = np.nan_to_num(col - np.nanmean(col))
                continue
            r, _ = iterative_residual(col, ti[m], int(L["residual_max_iter"]),
                                      float(L["residual_spearman_tol"]),
                                      int(L["isotonic_min_trials"]))
            Z[m, j] = r
    return pd.DataFrame(np.nan_to_num(Z), index=raw.index, columns=raw.columns)


def build_views(feat: Dict, cfg: Dict) -> Dict:
    """All four views for both reference schemes."""
    cols, index, df = feat["window_cols"], feat["index"], feat["df"]
    out: Dict[str, Dict[str, pd.DataFrame]] = {}
    short: Dict[str, int] = {}
    for scheme in cfg["head_schemes"]:
        W = feat["windows"][scheme]
        raw = view_raw(W, index, cols)
        oc = feat["trial_ocular"][scheme]
        if len(oc) and oc.shape[1]:
            raw = pd.concat([raw, oc.reindex(index)], axis=1)
        wt, n_short = view_withintrial(W, index, cols,
                                       int(cfg.get("min_windows_for_withintrial", 3)))
        short[scheme] = n_short
        det = view_detrended(raw, df, cfg)
        views = {"raw": raw, "detrended": det, "withintrial": wt}
        # the two carry disjoint information by construction: `detrended` removes the
        # session trend from trial means, `withintrial` never had one
        views["detrended+withintrial"] = pd.concat([det, wt], axis=1)
        out[scheme] = views
        log.info("views[%s]: raw %s | detrended %s | withintrial %s (%d trials too short)",
                 scheme, raw.shape, det.shape, wt.shape, n_short)
    return {"views": out, "n_trials_under_min_windows": short}
