"""EMG ridge arm of the earlier fusion models; per_subject_z (within-participant z-scoring) is
used across the upstream package."""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..scores import ScoreCache, ScoreSet

log = logging.getLogger("cdfn_v9.arms.emg")


def _alphas(cfg: Dict) -> np.ndarray:
    V = cfg["v9"]
    return np.logspace(float(V["ridge_alphas_lo"]), float(V["ridge_alphas_hi"]),
                       int(V["ridge_alphas_n"]))


def _fit_predict(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, cfg: Dict,
                 estimator: str = "ridge"):
    """Returns (predictions on Xte, fitted model). Standardisation is the caller's job."""
    from sklearn.linear_model import RidgeCV, LogisticRegression
    if Xtr.shape[1] == 0 or len(Xtr) < 4:
        return np.zeros(len(Xte)), None
    if estimator == "logreg":
        yb = (ytr > np.median(ytr)).astype(int)
        if len(np.unique(yb)) < 2:
            return np.zeros(len(Xte)), None
        mdl = LogisticRegression(max_iter=2000, C=1.0).fit(Xtr, yb)
        return mdl.decision_function(Xte), mdl
    mdl = RidgeCV(alphas=_alphas(cfg)).fit(Xtr, ytr)
    return mdl.predict(Xte), mdl


def per_subject_z(X: np.ndarray, subj: np.ndarray) -> np.ndarray:
    """Within-subject standardisation. Label-free and uses only that subject's own
    features, so it is legal on the held-out subject — and without it, cross-subject
    offsets dominate any within-subject ranking."""
    out = np.zeros_like(X, dtype=float)
    for s in np.unique(subj):
        m = subj == s
        out[m] = ((X[m] - np.nanmean(X[m], 0)) / (np.nanstd(X[m], 0) + 1e-8)
                  if m.sum() > 1 else 0.0)
    return np.nan_to_num(out)


def loso(X: np.ndarray, y: np.ndarray, subj: np.ndarray, cfg: Dict,
         estimator: str = "ridge") -> np.ndarray:
    """Plain LOSO. Standardiser and estimator see training subjects only."""
    if X.shape[1] == 0:
        return np.zeros(len(y))
    Xz = per_subject_z(X, subj)
    out = np.zeros(len(y))
    for s in np.unique(subj):
        te, tr = subj == s, subj != s
        if tr.sum() < 8 or np.nanstd(y[tr]) < 1e-9:
            continue
        mu, sd = np.nanmean(Xz[tr], 0), np.nanstd(Xz[tr], 0) + 1e-8
        a = np.nan_to_num((Xz[tr] - mu) / sd)
        b = np.nan_to_num((Xz[te] - mu) / sd)
        out[te], _ = _fit_predict(a, y[tr], b, cfg, estimator)
    return out


def loso_ensemble(X: np.ndarray, y: np.ndarray, subj: np.ndarray, cfg: Dict, seed: int,
                  estimator: str = "ridge") -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bagged LOSO ensemble. Returns (mean scores, per-trial spread, per-trial perturbation
    spread).

    Bagging is over TRAINING SUBJECTS, not over trials. Trials within a subject are not
    independent, so a trial-level bootstrap would resample the same subject's correlated
    rows and produce a spread that reflects nothing but within-subject noise. Subject-level
    bagging asks the question that matters: would a different cohort have produced a
    different prediction for this person?
    """
    V = cfg["v9"]
    n_ens = int(V["n_ensemble"])
    n_pert = int(V["n_perturbation"])
    sigma = float(V["perturbation_sigma"])
    if X.shape[1] == 0:
        z = np.zeros(len(y))
        return z, z.copy(), z.copy()

    Xz = per_subject_z(X, subj)
    subs = np.unique(subj)
    mean = np.zeros(len(y))
    spread = np.zeros(len(y))
    pert = np.zeros(len(y))
    rng = np.random.default_rng(seed)

    for s in subs:
        te, tr = subj == s, subj != s
        tr_subs = np.array([u for u in subs if u != s])
        if len(tr_subs) < 4 or tr.sum() < 8 or np.nanstd(y[tr]) < 1e-9:
            continue
        mu, sd = np.nanmean(Xz[tr], 0), np.nanstd(Xz[tr], 0) + 1e-8
        Ate_full = np.nan_to_num((Xz[te] - mu) / sd)

        preds: List[np.ndarray] = []
        pert_preds: List[np.ndarray] = []
        for m_i in range(n_ens):
            r = np.random.default_rng(int(seed) * 1000 + m_i)
            # bag subjects with replacement, and take a random feature subspace
            pick = r.choice(tr_subs, size=len(tr_subs), replace=True)
            rows = np.concatenate([np.nonzero(subj == u)[0] for u in pick])
            nf = max(4, int(0.8 * Xz.shape[1]))
            cols = r.choice(Xz.shape[1], size=min(nf, Xz.shape[1]), replace=False)
            a = np.nan_to_num((Xz[rows][:, cols] - mu[cols]) / sd[cols])
            b = Ate_full[:, cols]
            if np.nanstd(y[rows]) < 1e-9:
                continue
            p, mdl = _fit_predict(a, y[rows], b, cfg, estimator)
            preds.append(p)
            if mdl is not None and m_i == 0:
                # input perturbation on the FIRST member only: this is a property of the
                # test point's position in feature space, not of the bagging
                for k in range(n_pert):
                    rr = np.random.default_rng(int(seed) * 7919 + k)
                    bb = b + rr.normal(0, sigma, size=b.shape)
                    try:
                        pert_preds.append(mdl.predict(bb) if hasattr(mdl, "predict")
                                          else mdl.decision_function(bb))
                    except Exception:
                        pass
        if preds:
            P = np.vstack(preds)
            mean[te] = P.mean(0)
            spread[te] = P.std(0, ddof=1) if len(P) > 1 else 0.0
        if pert_preds:
            pert[te] = np.vstack(pert_preds).std(0, ddof=1)
    return mean, spread, pert


# --------------------------------------------------------------------- uncertainty
def subject_uncertainty(spread: np.ndarray, subj: np.ndarray) -> Dict[str, float]:
    """Mean per-trial spread within each subject. Higher = less reliable."""
    return {str(s): float(np.nanmean(spread[subj == s])) for s in np.unique(subj)}


def pair_margin_uncertainty(scores: np.ndarray, df: pd.DataFrame, pairs: Dict
                            ) -> Dict[str, float]:
    """Mean |score_i - score_j| over each subject's counter-temporal pairs, negated so the
    convention matches the other estimators (higher = less reliable).

    Scores are z-scored per subject first, because a raw margin is not comparable across
    subjects whose score scales differ.
    """
    i, j = pairs["i"], pairs["j"]
    if len(i) == 0:
        return {}
    subj = df["participant"].to_numpy()
    z = np.zeros(len(scores))
    for s in np.unique(subj):
        m = subj == s
        z[m] = (scores[m] - scores[m].mean()) / (scores[m].std() + 1e-12)
    ct = pairs["counter_temporal"]
    ps = subj[i]
    out = {}
    for s in np.unique(subj):
        m = (ps == s) & ct
        if m.sum() < 3:
            continue
        out[str(s)] = float(-np.abs(z[i[m]] - z[j[m]]).mean())
    return out


def build(X: pd.DataFrame, drift: pd.DataFrame, y: np.ndarray, df: pd.DataFrame,
          pairs: Dict, cfg: Dict, target: str, seed: int, cache: ScoreCache
          ) -> Tuple[Dict[str, ScoreSet], Dict[str, Dict[str, float]]]:
    """The EMG arm end to end.

    Returns (scoresets, uncertainty estimates). Three score vectors are produced:
    `EMG_only` (single ridge), `EMG_ensemble` (the bagged mean — the arm the gates fuse),
    and `Drift_only` (the negative control).
    """
    subj = df["participant"].to_numpy()
    est = str(cfg["v9"]["emg_estimator"])
    Xa = X.to_numpy(float) if len(X.columns) else np.zeros((len(df), 0))
    out: Dict[str, ScoreSet] = {}

    if cache.has("EMG_only", target, seed):
        out["EMG_only"] = cache.get("EMG_only", target, seed)
    else:
        out["EMG_only"] = cache.put(ScoreSet(
            "EMG_only", "emg", target, seed, loso(Xa, y, subj, cfg, est),
            {"estimator": est, "n_features": int(Xa.shape[1])}))

    if cache.has("EMG_ensemble", target, seed):
        ens = cache.get("EMG_ensemble", target, seed)
        pert = np.asarray(ens.meta.get("perturbation_spread", ens.spread), float)
    else:
        mean, spread, pert = loso_ensemble(Xa, y, subj, cfg, seed, est)
        ens = cache.put(ScoreSet(
            "EMG_ensemble", "emg", target, seed, mean,
            {"estimator": est, "n_members": int(cfg["v9"]["n_ensemble"]),
             "bagging": "subject-level with replacement + random feature subspace",
             "perturbation_spread": pert},
            spread=spread))
    out["EMG_ensemble"] = ens

    Da = drift.to_numpy(float) if len(drift.columns) else np.zeros((len(df), 0))
    if cache.has("Drift_only", target, seed):
        out["Drift_only"] = cache.get("Drift_only", target, seed)
    else:
        out["Drift_only"] = cache.put(ScoreSet(
            "Drift_only", "control", target, seed, loso(Da, y, subj, cfg, est),
            {"role": "negative control — electrode/session drift, not fatigue physiology",
             "n_features": int(Da.shape[1])}))

    # the pure clock control: predicts session position and nothing else
    if not cache.has("Clock_only", target, seed):
        ti = df["trial_index"].to_numpy(float)
        cache.put(ScoreSet("Clock_only", "control", target, seed, ti.copy(),
                           {"role": "predicts trial index verbatim"}))
    out["Clock_only"] = cache.get("Clock_only", target, seed)

    sp = ens.spread if ens.spread is not None else np.zeros(len(df))
    unc = {
        "ensemble_disagreement": subject_uncertainty(sp, subj),
        "input_perturbation": subject_uncertainty(np.asarray(pert, float), subj),
        "pair_margin": pair_margin_uncertainty(ens.scores, df, pairs),
    }
    log.info("EMG arm | %d features | ensemble spread mean %.4f",
             Xa.shape[1], float(np.nanmean(sp)) if len(sp) else np.nan)
    return out, unc
