"""Feature-level EEG-EMG fusion with interaction terms (ridge), an earlier comparison model
of stages 0b-0c."""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

log = logging.getLogger("cdfn_v9.fusion.intermediate")


def _standardise(Xtr: np.ndarray, Xte: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mu, sd = np.nanmean(Xtr, 0), np.nanstd(Xtr, 0) + 1e-8
    return np.nan_to_num((Xtr - mu) / sd), np.nan_to_num((Xte - mu) / sd)


def find_modulators(head: pd.DataFrame, cfg: Dict) -> List[str]:
    """The head columns the EMG block is allowed to interact with."""
    out: List[str] = []
    for pref in cfg["v9"]["interaction_modulators"]:
        cols = [c for c in head.columns if str(c).startswith(pref)]
        if cols:
            out.append(cols[0])          # one representative per modulator family
    return out


def build_design(Xe: np.ndarray, Xh: np.ndarray, mod: np.ndarray, extra: np.ndarray,
                 top_idx: np.ndarray) -> np.ndarray:
    """[emg | head | emg_topk (x) modulators | extra]."""
    blocks = [Xe, Xh]
    if mod.shape[1] and len(top_idx):
        inter = np.column_stack([Xe[:, top_idx] * mod[:, [k]]
                                 for k in range(mod.shape[1])])
        blocks.append(inter)
    if extra.shape[1]:
        blocks.append(extra)
    return np.column_stack(blocks)


def _fit(Xtr: np.ndarray, ytr: np.ndarray, subj_tr: np.ndarray, cfg: Dict):
    """Ridge or Lasso, penalty chosen by LOSO-CV over the TRAINING subjects.

    The inner CV is by subject, not by trial. A trial-level inner CV would put the same
    subject on both sides of the split and choose a penalty far too small, which is how a
    model with an inner CV still overfits the cohort.
    """
    from sklearn.linear_model import Lasso, Ridge
    from sklearn.model_selection import GroupKFold

    V = cfg["v9"]
    kinds = list(V["intermediate_estimators"])
    alphas = list(V["intermediate_alphas"])
    n_groups = len(np.unique(subj_tr))
    n_splits = int(min(V["intermediate_inner_folds"], max(n_groups, 2)))
    gkf = GroupKFold(n_splits=n_splits)

    best, best_score = None, -np.inf
    for kind in kinds:
        for a in alphas:
            if kind == "lasso" and a < 1e-4:
                continue
            errs = []
            for tr_i, va_i in gkf.split(Xtr, ytr, groups=subj_tr):
                if len(va_i) < 3 or np.std(ytr[tr_i]) < 1e-12:
                    continue
                A, B = _standardise(Xtr[tr_i], Xtr[va_i])
                mdl = (Ridge(alpha=a) if kind == "ridge"
                       else Lasso(alpha=a, max_iter=5000))
                try:
                    mdl.fit(A, ytr[tr_i])
                    p = mdl.predict(B)
                except Exception:
                    continue
                if np.std(p) < 1e-12 or np.std(ytr[va_i]) < 1e-12:
                    errs.append(0.0)
                    continue
                errs.append(float(np.corrcoef(p, ytr[va_i])[0, 1]))
            if errs and np.mean(errs) > best_score:
                best_score, best = float(np.mean(errs)), (kind, a)
    if best is None:
        best = ("ridge", max(alphas))
    kind, a = best
    A, _ = _standardise(Xtr, Xtr)
    mdl = Ridge(alpha=a) if kind == "ridge" else Lasso(alpha=a, max_iter=5000)
    mdl.fit(A, ytr)
    return mdl, kind, a, best_score


def run(emg_feats: pd.DataFrame, head_feats: pd.DataFrame, y: np.ndarray,
        df: pd.DataFrame, cfg: Dict, seed: int = 0,
        emg_quality: Optional[Dict[str, float]] = None,
        metadata: Optional[pd.DataFrame] = None,
        blocks: Optional[Dict[str, bool]] = None) -> Tuple[np.ndarray, Dict]:
    """LOSO intermediate fusion.

    `blocks` turns individual design blocks off, which is what the ablation drives:
    {"emg": True, "head": True, "interaction": True, "extra": True}.
    """
    from ..arms.emg_arm import per_subject_z

    V = cfg["v9"]
    B = {"emg": True, "head": True, "interaction": True, "extra": True, **(blocks or {})}
    subj = df["participant"].to_numpy()

    Xe_all = emg_feats.to_numpy(float) if len(emg_feats.columns) else np.zeros((len(df), 0))
    Xh_all = head_feats.to_numpy(float) if len(head_feats.columns) else np.zeros((len(df), 0))
    if not B["emg"]:
        Xe_all = np.zeros((len(df), 0))
    if not B["head"]:
        Xh_all = np.zeros((len(df), 0))
    if Xe_all.shape[1] == 0 and Xh_all.shape[1] == 0:
        return np.zeros(len(df)), {"status": "no_features"}

    mod_cols = find_modulators(head_feats, cfg) if B["interaction"] else []
    Mod_all = (head_feats[mod_cols].to_numpy(float) if mod_cols
               else np.zeros((len(df), 0)))

    # ---- extra scalar columns: emg_quality_flag and head_motion_energy
    ex_names, ex = [], []
    if B["extra"]:
        if emg_quality:
            q = np.array([emg_quality.get(str(s), np.nan) for s in subj], float)
            if np.isfinite(q).any():
                ex.append(np.nan_to_num(q, nan=float(np.nanmedian(q))))
                ex_names.append("emg_quality_flag")
        if metadata is not None and len(metadata):
            for nm in ("motion_band_energy", "alpha_power_mean"):
                if nm in metadata.columns:
                    ex.append(np.nan_to_num(
                        metadata[nm].reindex(df.index).to_numpy(float)))
                    ex_names.append(f"head_{nm}")
    Ex_all = np.column_stack(ex) if ex else np.zeros((len(df), 0))

    Xe_z = per_subject_z(Xe_all, subj) if Xe_all.shape[1] else Xe_all
    Xh_z = per_subject_z(Xh_all, subj) if Xh_all.shape[1] else Xh_all
    Mod_z = per_subject_z(Mod_all, subj) if Mod_all.shape[1] else Mod_all

    out = np.zeros(len(df))
    picks, n_fit = [], 0
    top_k = int(V["interaction_top_k_emg"])

    for s in np.unique(subj):
        te, tr = subj == s, subj != s
        if tr.sum() < 8 or np.nanstd(y[tr]) < 1e-9:
            continue
        # top-k EMG columns by TRAINING variance — ranked inside the fold, never globally
        if Xe_z.shape[1] and top_k:
            v = np.nanvar(Xe_z[tr], axis=0)
            top_idx = np.argsort(-v)[:min(top_k, Xe_z.shape[1])]
        else:
            top_idx = np.array([], int)

        Dtr = build_design(Xe_z[tr], Xh_z[tr], Mod_z[tr], Ex_all[tr], top_idx)
        Dte = build_design(Xe_z[te], Xh_z[te], Mod_z[te], Ex_all[te], top_idx)
        A, Bx = _standardise(Dtr, Dte)
        try:
            mdl, kind, alpha, cv = _fit(Dtr, y[tr], subj[tr], cfg)
            out[te] = mdl.predict(Bx)
            n_fit += 1
            picks.append({"held_out_subject": str(s), "estimator": kind, "alpha": alpha,
                          "inner_cv_r": round(cv, 4) if np.isfinite(cv) else np.nan,
                          "n_design_cols": int(Dtr.shape[1]),
                          "n_nonzero": int(np.sum(np.abs(mdl.coef_) > 1e-10))})
        except Exception as e:
            log.warning("intermediate fold %s failed (%s) — that subject keeps a zero "
                        "score and is visible as such", s, type(e).__name__)

    pick_df = pd.DataFrame(picks)
    diag = {"status": "ok" if n_fit else "no_folds_fit", "n_folds_fit": n_fit,
            "blocks": B, "n_emg": int(Xe_all.shape[1]), "n_head": int(Xh_all.shape[1]),
            "modulators": mod_cols, "extra_columns": ex_names,
            "interaction_top_k_emg": top_k,
            "n_interaction_cols": int(len(mod_cols) * min(top_k, max(Xe_all.shape[1], 0))),
            "selection": pick_df.to_dict("records") if len(pick_df) else [],
            "estimator_mode": (pick_df["estimator"].mode().iloc[0]
                               if len(pick_df) else None),
            "alpha_median": (float(pick_df["alpha"].median()) if len(pick_df) else None)}
    log.info("intermediate fusion: %d folds | emg %d + head %d + interaction %d + extra %d "
             "| estimator %s (median alpha %s)", n_fit, Xe_all.shape[1], Xh_all.shape[1],
             diag["n_interaction_cols"], len(ex_names), diag["estimator_mode"],
             diag["alpha_median"])
    return out, diag
