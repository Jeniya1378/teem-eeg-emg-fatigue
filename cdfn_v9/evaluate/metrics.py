"""Evaluation metrics for the reports of stages 0b-0c (per-participant pair accuracy)."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .. import config as V9


# --------------------------------------------------------------------- core
def per_subject_ct(scores: np.ndarray, df: pd.DataFrame, pairs: Dict,
                   counter_temporal: bool = True, min_pairs: int = 3) -> Dict[str, float]:
    """Within-subject pairwise ranking accuracy == AUROC on that subject's pairs."""
    i, j = pairs["i"], pairs["j"]
    if len(i) == 0:
        return {}
    mask = pairs["counter_temporal"] if counter_temporal else np.ones(len(i), bool)
    subj = df["participant"].to_numpy()[i]
    out: Dict[str, float] = {}
    for s in np.unique(subj):
        m = (subj == s) & mask
        if m.sum() < min_pairs:
            continue
        si, sj = scores[i[m]], scores[j[m]]
        out[str(s)] = float((si > sj).mean() + 0.5 * (si == sj).mean())
    return out


def mean_ct(scores: np.ndarray, df: pd.DataFrame, pairs: Dict) -> float:
    ps = per_subject_ct(scores, df, pairs)
    return float(np.mean(list(ps.values()))) if ps else np.nan


def ct_on_subjects(scores: np.ndarray, df: pd.DataFrame, pairs: Dict, subjects) -> float:
    """Mean ct AUROC restricted to a subject set — used for every in-fold selection."""
    ps = per_subject_ct(scores, df, pairs)
    ks = {str(s) for s in subjects}
    v = [x for k, x in ps.items() if k in ks and np.isfinite(x)]
    return float(np.mean(v)) if v else np.nan


def clock_score(scores: np.ndarray, df: pd.DataFrame) -> float:
    """Mean over subjects of |spearman(prediction, trial_index)|.

    A model that has learned the session clock rather than the physiology scores near 1.
    The flag threshold is 0.15, not 0.5: a well-behaved arm sits below 0.1, so 0.35 is
    already several times more time-correlated than anything trustworthy.
    """
    subj = df["participant"].to_numpy()
    ti = df["trial_index"].to_numpy(float)
    vals = []
    for s in np.unique(subj):
        m = subj == s
        if m.sum() < 4 or np.std(scores[m]) < 1e-12 or np.std(ti[m]) < 1e-12:
            continue
        r = spearmanr(scores[m], ti[m]).correlation
        if np.isfinite(r):
            vals.append(abs(float(r)))
    return round(float(np.mean(vals)), 4) if vals else np.nan


# --------------------------------------------------------------------- robustness
def robustness(ps: Dict[str, float], reference: Optional[Dict[str, float]] = None) -> Dict:
    """Per-subject spread: number of subjects below 0.5, worst subject, SD across subjects."""
    v = np.array([x for x in ps.values() if np.isfinite(x)], float)
    out = {"n_subjects": int(len(v)),
           "n_below_0.5": int((v < 0.5).sum()) if len(v) else 0,
           "worst_subject": round(float(v.min()), 4) if len(v) else np.nan,
           "subject_auroc_sd": round(float(v.std(ddof=1)), 4) if len(v) > 1 else np.nan,
           "subject_auroc_p10": round(float(np.percentile(v, 10)), 4) if len(v) else np.nan,
           "subject_auroc_iqr": round(float(np.percentile(v, 75) - np.percentile(v, 25)), 4)
           if len(v) else np.nan}
    if reference:
        common = sorted(set(ps) & set(reference))
        a = np.array([ps[s] for s in common], float)
        b = np.array([reference[s] for s in common], float)
        m = np.isfinite(a) & np.isfinite(b)
        if m.sum():
            out.update({"n_improved_vs_ref": int((a[m] > b[m]).sum()),
                        "n_harmed_vs_ref": int((a[m] < b[m]).sum()),
                        "n_rescued_below_chance": int(((b[m] < 0.5) & (a[m] >= 0.5)).sum()),
                        "n_pushed_below_chance": int(((b[m] >= 0.5) & (a[m] < 0.5)).sum()),
                        "worst_subject_delta": round(float(a[m].min() - b[m].min()), 4)})
    return out


def risk_coverage(ps: Dict[str, float], signal: Dict[str, float],
                  coverages: Sequence[float] = (0.5, 0.7, 0.9),
                  higher_is_more_reliable: bool = True) -> Dict:
    """Abstain on the least-reliable subjects, ordered by a LABEL-FREE signal.

    This is the deployable form of the whole idea: "decline to score the subjects the gate
    says are unreliable" is a rule that needs no labels. If the signal is
    genuine, risk falls monotonically as coverage drops. If it is noise, the curve is flat
    and the selective claim fails regardless of what the mean AUROC did.
    """
    common = [s for s in ps if s in signal
              and np.isfinite(ps[s]) and np.isfinite(signal[s])]
    if len(common) < 4:
        return {"aurc": np.nan, "n_subjects": len(common)}
    order = sorted(common, key=lambda s: (-signal[s] if higher_is_more_reliable
                                          else signal[s]))
    acc = np.array([ps[s] for s in order], float)
    risk = 1.0 - np.cumsum(acc) / np.arange(1, len(acc) + 1)
    cov = np.arange(1, len(acc) + 1) / len(acc)
    trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    out = {"aurc": round(float(trap(risk, cov)), 4), "n_subjects": len(common),
           "risk_full_coverage": round(float(risk[-1]), 4)}
    for q in coverages:
        k = max(1, min(int(round(q * len(acc))), len(acc))) - 1
        out[f"risk_at_coverage_{q}"] = round(float(risk[k]), 4)
    if "risk_at_coverage_0.7" in out:
        out["selective_gain"] = round(float(risk[-1] - out["risk_at_coverage_0.7"]), 4)
    return out


# --------------------------------------------------------------------- flags
def flags(row: Dict, drift_floor: float = np.nan) -> str:
    f = []
    cs, gap = row.get("clock_score"), row.get("ct_gap")
    if cs is not None and np.isfinite(cs) and cs > V9.FLAG_CLOCK:
        f.append(f"CLOCK({cs:.2f})")
    if gap is not None and np.isfinite(gap):
        if gap > V9.FLAG_CT_GAP:
            f.append(f"CT_GAP({gap:.2f})")
        elif gap < V9.FLAG_NEG_CT_GAP:
            f.append(f"NEG_CT_GAP({gap:.2f})")
    hl = row.get("ct_wsub_auroc")
    if hl is not None and np.isfinite(hl) and np.isfinite(drift_floor) and hl < drift_floor:
        f.append("BELOW_DRIFT_FLOOR")
    return ",".join(f) if f else "-"


def evaluate(name: str, scores: np.ndarray, df: pd.DataFrame, pairs: Dict, cfg: Dict,
             reference_ps: Optional[Dict[str, float]] = None,
             gate_signal: Optional[Dict[str, float]] = None,
             drift_floor: float = np.nan, **extra) -> Dict:
    """One complete result row plus the per-subject vector behind it."""
    ps_ct = per_subject_ct(scores, df, pairs, counter_temporal=True)
    ps_all = per_subject_ct(scores, df, pairs, counter_temporal=False)
    ct = float(np.mean(list(ps_ct.values()))) if ps_ct else np.nan
    al = float(np.mean(list(ps_all.values()))) if ps_all else np.nan

    row: Dict = {"model": name,
                 "ct_wsub_auroc": round(ct, 4) if np.isfinite(ct) else np.nan,
                 "wsub_auroc": round(al, 4) if np.isfinite(al) else np.nan,
                 "ct_gap": round(al - ct, 4) if np.isfinite(al) and np.isfinite(ct) else np.nan,
                 "clock_score": clock_score(scores, df)}
    row.update(robustness(ps_ct, reference_ps))
    if gate_signal:
        rc = risk_coverage(ps_ct, gate_signal, cfg["v9"]["coverages"])
        row.update({f"sel_{k}": v for k, v in rc.items() if k != "n_subjects"})
    row.update(extra)
    row["FLAGS"] = flags(row, drift_floor)
    return {"row": row, "per_subject_ct": ps_ct, "per_subject_all": ps_all}


def per_subject_table(per_model: Dict[str, Dict[str, float]], reference_key: str,
                      extra_cols: Optional[Dict[str, Dict[str, float]]] = None
                      ) -> pd.DataFrame:
    """One row per subject, SORTED BY THE REFERENCE ARM ASCENDING.

    Sorted that way on purpose: the subjects the claim is about are the ones at the top of
    the table, not buried in the middle of an alphabetical list.
    """
    if not per_model:
        return pd.DataFrame()
    subs = sorted(set().union(*[set(d) for d in per_model.values()]))
    rows = []
    for s in subs:
        r: Dict = {"subject": s}
        for cname, d in (extra_cols or {}).items():
            v = d.get(s, np.nan)
            r[cname] = round(float(v), 4) if v is not None and np.isfinite(v) else np.nan
        for m, d in per_model.items():
            r[m] = round(float(d[s]), 4) if s in d and np.isfinite(d[s]) else np.nan
        rows.append(r)
    t = pd.DataFrame(rows)
    if reference_key in t.columns:
        t = t.sort_values(reference_key, na_position="last").reset_index(drop=True)
        for m in per_model:
            if m != reference_key:
                t[f"delta__{m}"] = (t[m] - t[reference_key]).round(4)
    return t
