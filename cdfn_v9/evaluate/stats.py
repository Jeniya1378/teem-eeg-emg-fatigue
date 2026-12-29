"""Paired statistics over participants: bootstrap confidence intervals, Wilcoxon signed-rank test,
Holm correction."""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import wilcoxon


def paired_test(a: Dict[str, float], b: Dict[str, float]) -> Dict:
    """Paired Wilcoxon signed-rank over the subjects present in both."""
    common = sorted(set(a) & set(b))
    va = np.array([a[s] for s in common], float)
    vb = np.array([b[s] for s in common], float)
    m = np.isfinite(va) & np.isfinite(vb)
    va, vb = va[m], vb[m]
    out = {"n_subjects": int(len(va)), "mean_delta": np.nan, "p": np.nan,
           "effect_rank_biserial": np.nan}
    if len(va) < 3:
        return out
    d = va - vb
    out["mean_delta"] = round(float(d.mean()), 4)
    if np.allclose(d, 0):
        out["p"] = 1.0
        out["effect_rank_biserial"] = 0.0
        return out
    try:
        st = wilcoxon(va, vb, zero_method="wilcox", alternative="two-sided")
        out["p"] = float(st.pvalue)
        n_pos, n_neg = int((d > 0).sum()), int((d < 0).sum())
        tot = max(n_pos + n_neg, 1)
        out["effect_rank_biserial"] = round((n_pos - n_neg) / tot, 4)
    except Exception:
        pass
    return out


def bootstrap_ci(values: Sequence[float], n_resamples: int = 10000, seed: int = 0,
                 alpha: float = 0.05) -> Tuple[float, float, float]:
    """Percentile bootstrap over SUBJECTS. Returns (mean, lo, hi)."""
    v = np.array([x for x in values if np.isfinite(x)], float)
    if len(v) < 3:
        return (float(v.mean()) if len(v) else np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(int(n_resamples), len(v)))
    means = v[idx].mean(axis=1)
    return (float(v.mean()), float(np.percentile(means, 100 * alpha / 2)),
            float(np.percentile(means, 100 * (1 - alpha / 2))))


def holm(pvals: Dict[str, float]) -> Dict[str, float]:
    """Holm-Bonferroni step-down. Returns adjusted p-values, monotone in the raw order."""
    items = [(k, v) for k, v in pvals.items() if v is not None and np.isfinite(v)]
    if not items:
        return {k: np.nan for k in pvals}
    items.sort(key=lambda kv: kv[1])
    n = len(items)
    out, prev = {}, 0.0
    for rank, (k, p) in enumerate(items):
        adj = min(1.0, (n - rank) * p)
        prev = max(prev, adj)
        out[k] = round(prev, 6)
    for k in pvals:
        out.setdefault(k, np.nan)
    return out


def resolvable(delta: float, mde: float) -> str:
    if not np.isfinite(delta):
        return "n/a"
    return "yes" if abs(delta) >= mde else f"below MDE ({mde})"


def permutation_test_subjects(a: Dict[str, float], b: Dict[str, float],
                              n_perm: int = 5000, seed: int = 0) -> float:
    """Sign-flip permutation on the paired subject deltas. Distribution-free and exact for
    small n, which is the regime this study lives in."""
    common = sorted(set(a) & set(b))
    d = np.array([a[s] - b[s] for s in common], float)
    d = d[np.isfinite(d)]
    if len(d) < 3:
        return np.nan
    obs = abs(d.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(int(n_perm), len(d)))
    null = np.abs((signs * d).mean(axis=1))
    return float((null >= obs - 1e-12).mean())
