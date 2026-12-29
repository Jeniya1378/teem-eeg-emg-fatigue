"""Activity (posture) and exoskeleton targets added to the label table by labels.py (earlier SPAN
version)."""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

log = logging.getLogger("cdfn_v9.posture")

MIN_TRIALS_PER_LEVEL = 2


# ------------------------------------------------------------------ coding
def levels_of(df: pd.DataFrame) -> List[str]:
    if "posture" not in df.columns:
        return []
    v = df["posture"].astype(str)
    keep = [p for p, n in v.value_counts().items()
            if n >= MIN_TRIALS_PER_LEVEL and p != "na"]
    return sorted(keep)


def one_hot(posture: np.ndarray, levels: List[str]) -> np.ndarray:
    H = np.zeros((len(posture), len(levels)))
    for k, lv in enumerate(levels):
        H[posture == lv, k] = 1.0
    return H


# ------------------------------------------------------------------ Track A: the floor
def posture_only(y: np.ndarray, df: pd.DataFrame) -> Tuple[np.ndarray, Dict]:
    """LOSO fatigue prediction from posture alone.

    Per fold the posture-level mean of the target is taken over TRAINING subjects and
    assigned to the held-out subject's trials. No features, no fitting beyond a group mean
    — which is the point: whatever this scores is obtainable with no physiological
    measurement whatsoever.
    """
    subj = df["participant"].to_numpy()
    posture = df["posture"].astype(str).to_numpy() if "posture" in df.columns \
        else np.array(["na"] * len(df))
    lv = levels_of(df)
    if len(lv) < 2:
        return np.zeros(len(df)), {"status": "insufficient_posture_levels",
                                   "n_levels": len(lv)}

    out = np.zeros(len(df))
    for s in np.unique(subj):
        te, tr = subj == s, subj != s
        if tr.sum() < 8:
            continue
        gm = float(np.nanmean(y[tr]))
        for p in lv:
            m = tr & (posture == p)
            mu = float(np.nanmean(y[m])) if m.sum() >= MIN_TRIALS_PER_LEVEL else gm
            out[te & (posture == p)] = mu
        out[te & ~np.isin(posture, lv)] = gm

    prof = {p: round(float(np.nanmean(y[posture == p])), 4) for p in lv}
    return out, {"status": "ok", "n_levels": len(lv), "levels": lv,
                 "target_mean_by_posture": prof}


def eta_squared(values: np.ndarray, factor: np.ndarray, subj: Optional[np.ndarray] = None
                ) -> float:
    """Variance in `values` explained by `factor`, optionally within-subject standardised."""
    v = np.asarray(values, float).copy()
    if subj is not None:
        for s in np.unique(subj):
            m = subj == s
            sd = np.nanstd(v[m])
            v[m] = (v[m] - np.nanmean(v[m])) / (sd + 1e-9)
    ok = np.isfinite(v)
    v, f = v[ok], np.asarray(factor)[ok]
    if not len(v):
        return np.nan
    gm = v.mean()
    sst = float(((v - gm) ** 2).sum())
    ssb = float(sum((f == p).sum() * (v[f == p].mean() - gm) ** 2 for p in np.unique(f)))
    return round(ssb / sst, 4) if sst > 0 else np.nan


def confound_audit(Y: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """eta^2 of posture, condition and trial index on every target. Printed before results.

    This is the table that tells the reader how much of each target is posture before any
    model is discussed.
    """
    subj = df["participant"].to_numpy()
    rows = []
    for col in Y.columns:
        r = {"target": col}
        for nm, fac in (("posture", "posture"), ("condition", "exo"),
                        ("trial_index", "trial_index")):
            if fac in df.columns:
                r[f"eta2_{nm}"] = eta_squared(Y[col].to_numpy(),
                                              df[fac].astype(str).to_numpy(), subj)
        rows.append(r)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ Track A: decoding
def decode(X: pd.DataFrame, df: pd.DataFrame, cfg: Dict, seed: int = 0,
           name: str = "arm") -> Dict:
    """LOSO multiclass posture decoding: macro one-vs-rest AUROC and balanced accuracy.

    Reported separately from the fatigue table on purpose. Posture is categorical and is
    not confounded by session position, so the counter-temporal pair metric does not apply
    and pretending otherwise would produce a number that looks comparable and is not.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score

    from .arms.emg_arm import per_subject_z

    lv = levels_of(df)
    if len(lv) < 2 or not len(X.columns):
        return {"status": "unavailable", "arm": name, "n_levels": len(lv)}

    subj = df["participant"].to_numpy()
    posture = df["posture"].astype(str).to_numpy()
    keep = np.isin(posture, lv)
    Z = per_subject_z(X.to_numpy(float), subj)

    P = np.full((len(df), len(lv)), np.nan)
    for s in np.unique(subj):
        te = (subj == s) & keep
        tr = (subj != s) & keep
        if te.sum() < 2 or len(np.unique(posture[tr])) < 2:
            continue
        mu, sd = Z[tr].mean(0), Z[tr].std(0) + 1e-8
        A, Bm = (Z[tr] - mu) / sd, (Z[te] - mu) / sd
        try:
            clf = LogisticRegression(max_iter=2000,
                                     C=float(cfg["v9"].get("posture_C", 0.1)))
            clf.fit(np.nan_to_num(A), posture[tr])
            pr = clf.predict_proba(np.nan_to_num(Bm))
            for k, c in enumerate(clf.classes_):
                if c in lv:
                    P[np.where(te)[0], lv.index(c)] = pr[:, k]
        except Exception as e:
            log.debug("posture decode fold %s failed: %s", s, type(e).__name__)

    ok = np.isfinite(P).all(1) & keep
    if ok.sum() < 10:
        return {"status": "too_few_predictions", "arm": name}
    ytrue = posture[ok]
    Pn = P[ok] / P[ok].sum(1, keepdims=True)
    pred = np.array(lv)[Pn.argmax(1)]
    try:
        auc = float(roc_auc_score(ytrue, Pn, multi_class="ovr", average="macro",
                                  labels=lv))
    except Exception:
        auc = np.nan

    per_subj = {}
    for s in np.unique(subj[ok]):
        m = subj[ok] == s
        if m.sum() >= 3:
            per_subj[str(s)] = round(float((pred[m] == ytrue[m]).mean()), 4)

    return {"status": "ok", "arm": name, "n_trials": int(ok.sum()), "n_levels": len(lv),
            "macro_ovr_auroc": round(auc, 4) if np.isfinite(auc) else np.nan,
            "balanced_accuracy": round(float(balanced_accuracy_score(ytrue, pred)), 4),
            "chance_accuracy": round(1.0 / len(lv), 4),
            "per_subject_accuracy": per_subj,
            "confusion": pd.crosstab(pd.Series(ytrue, name="true"),
                                     pd.Series(pred, name="pred")).to_dict()}


# ------------------------------------------------------------------ Track B: the target
def residualise_posture(y: np.ndarray, df: pd.DataFrame) -> Tuple[np.ndarray, Dict]:
    """Remove the posture main effect from a target, within subject.

    Subtracting each subject's own posture means is label-preserving in rank within
    posture and removes exactly the between-posture component. What survives is the
    variation the fatigue claim is actually about.
    """
    subj = df["participant"].to_numpy()
    posture = df["posture"].astype(str).to_numpy() if "posture" in df.columns \
        else np.array(["na"] * len(df))
    out = np.asarray(y, float).copy()
    for s in np.unique(subj):
        m = subj == s
        for p in np.unique(posture[m]):
            k = m & (posture == p)
            if k.sum() >= MIN_TRIALS_PER_LEVEL:
                out[k] -= float(np.nanmean(out[k]))
        out[m] -= float(np.nanmean(out[m]))
    before = eta_squared(y, posture, subj)
    after = eta_squared(out, posture, subj)
    log.info("posture residualisation: eta^2(posture) %.4f -> %.4f", before, after)
    return out, {"eta2_before": before, "eta2_after": after,
                 "sd_before": round(float(np.nanstd(y)), 4),
                 "sd_after": round(float(np.nanstd(out)), 4)}


def add_posture_free_targets(Ydf: pd.DataFrame, df: pd.DataFrame,
                             base: Tuple[str, ...] = ("y_composite", "y_borg_resid")
                             ) -> Tuple[pd.DataFrame, Dict]:
    """Register `<target>_pfree` alongside each base target. Track B entry point."""
    rep = {}
    for b in base:
        if b in Ydf.columns:
            v, r = residualise_posture(Ydf[b].to_numpy(), df)
            Ydf[f"{b}_pfree"] = v
            rep[f"{b}_pfree"] = r
    return Ydf, rep


# ------------------------------------------------------- posture as a PARALLEL target
def add_posture_targets(Ydf: pd.DataFrame, df: pd.DataFrame,
                        min_positives: int = 10,
                        only: Optional[List[str]] = None) -> Tuple[pd.DataFrame, Dict]:
    """Register posture as one-vs-rest binary targets: `y_post_<level>`.

    WHY ONE-VS-REST RATHER THAN A 7-CLASS TARGET. Every model in this codebase consumes a
    continuous `y` and is scored by within-subject pairwise ranking (`make_pairs` ->
    `ct_wsub_auroc`). A categorical target does not fit that contract, so a 7-class posture
    target would need a parallel metric stack, and the two tables could then never be read
    off one scale. Binarising one-vs-rest keeps the EXACT same pipeline — same fusion, same
    gates, same PC-VCF, same oracles, same controls, same MDE — and the macro average over
    the seven columns is the multiclass number.

    The counter-temporal constraint is retained deliberately even though posture is not
    confounded by session position. It costs pairs, but it keeps the posture table on the
    identical footing as the fatigue table, and a comparison across two different pair
    definitions would not be a comparison.
    """
    # `available` must hold >= 2 levels so that the "rest" side of a one-vs-rest column is
    # non-empty. `only` merely SELECTS which columns to build, so asking for a single level
    # is legitimate — `lifting vs everything else` is a well-defined binary target — and
    # was previously rejected by a check that conflated the two.
    available = levels_of(df)
    if "posture" not in df.columns or len(available) < 2:
        return Ydf, {"status": "unavailable", "n_levels": len(available)}
    lv = [p for p in (only or available) if p in available] or available
    posture = df["posture"].astype(str).to_numpy()
    made, skipped = [], []
    for p in lv:
        v = (posture == p).astype(float)
        # a level needs positives in enough subjects, or its LOSO folds are degenerate
        n_subj = df.loc[v > 0, "participant"].nunique()
        if v.sum() < min_positives or n_subj < 3:
            skipped.append({"level": p, "n_pos": int(v.sum()), "n_subjects": int(n_subj)})
            continue
        Ydf[f"y_post_{p}"] = v
        made.append(f"y_post_{p}")
    log.info("posture parallel targets: %s%s", made,
             f" | skipped {skipped}" if skipped else "")
    return Ydf, {"status": "ok", "targets": made, "skipped": skipped,
                 "n_levels": len(lv)}


def macro_summary(all_runs: pd.DataFrame, prefix: str = "y_post_",
                  metric: str = "ct_wsub_auroc") -> pd.DataFrame:
    """Macro-average each model across the one-vs-rest posture targets.

    Feed it `results/all_runs.csv`. The macro mean over levels is the multiclass score;
    `worst_level` is reported alongside because a model can macro-average well while
    failing badly on one posture, and that failure is the interesting part.
    """
    p = all_runs[all_runs["target"].astype(str).str.startswith(prefix)]
    if not len(p):
        return pd.DataFrame()
    g = p.groupby("model")[metric]
    out = pd.DataFrame({"posture_macro": g.mean(), "worst_level_auroc": g.min(),
                        "best_level_auroc": g.max(), "sd_across_levels": g.std(),
                        "n_levels": g.count()})
    lev = p.pivot_table(index="model", columns="target", values=metric, aggfunc="mean")
    lev.columns = [c.replace(prefix, "") for c in lev.columns]
    return out.join(lev).sort_values("posture_macro", ascending=False).round(4)


# ------------------------------------------------------------------ exoskeleton target
def add_exo_target(Ydf: pd.DataFrame, df: pd.DataFrame,
                   min_per_class: int = 30) -> Tuple[pd.DataFrame, Dict]:
    """Register `y_exo` — with-exoskeleton vs without, parsed from the filename at ingest.

    WHY THIS TARGET IS WORTH RUNNING. The confound audit puts eta^2(condition) at 0.000-0.003
    on every fatigue target: wearing the exoskeleton barely moves the subjective rating. But
    that is a statement about PERCEPTION, not about physiology. An exoskeleton redistributes
    load, so if the muscle signal changes measurably while the rating does not, the two
    results together say something an experimenter cares about — the device alters
    activation without altering perceived effort.

    Binary and already balanced by design (26 subjects x 7 postures x 2 conditions), so no
    one-vs-rest decomposition is needed: `y_exo` goes straight through the same pair
    machinery as every other target.
    """
    if "exo" not in df.columns:
        return Ydf, {"status": "unavailable", "reason": "no exo column"}
    v = pd.to_numeric(df["exo"], errors="coerce").fillna(0).astype(float).to_numpy()
    n1, n0 = int((v > 0.5).sum()), int((v <= 0.5).sum())
    if min(n0, n1) < min_per_class:
        return Ydf, {"status": "unavailable", "n_with_exo": n1, "n_no_exo": n0}
    n_subj = int(df.loc[v > 0.5, "participant"].nunique())
    Ydf["y_exo"] = v
    log.info("exo target: %d with_exo / %d no_exo across %d subjects", n1, n0, n_subj)
    return Ydf, {"status": "ok", "n_with_exo": n1, "n_no_exo": n0,
                 "n_subjects_with_exo": n_subj}
