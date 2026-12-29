"""Within-task screening of EEG and EMG fatigue markers (not a pipeline stage).

Its loaders and statistics helpers (load, features, screen, per_subject, boot_ci, wil, md_table) are used by stage 5
and run_signal_index.
"""
from __future__ import annotations

import argparse
import logging
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
log = logging.getLogger("run_signal_indicators")

MUSCLES = ["Left ES L", "Right ES L", "Left ES T", "Right ES T", "Left Ant D", "Left Post D", "Right Ant D",
           "Right Post D", "Left Biceps", "Right Biceps"]
EMG_FEATS = ["log_mean", "log_p10_static", "log_p50_median", "log_p90_peak", "rest_share", "mnf", "mdf", "log_fi_nsm5"]
EEG_CH = ["AF3", "F7", "F3", "FC5", "T7", "P7", "O1", "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"]
EEG_FEATS = ["log_delta", "log_theta", "log_alpha", "log_beta", "log_gamma", "rel_delta", "rel_theta", "rel_alpha",
             "rel_beta", "rel_gamma", "theta_alpha", "theta+alpha_beta", "alpha_beta", "spectral_entropy"]
MUSCLE_GROUPS = {"Lumbar ES": [0, 1], "Thoracic ES": [2, 3], "Anterior deltoid": [4, 6],
                 "Posterior deltoid": [5, 7], "Biceps": [8, 9]}
EEG_REGIONS = {"Frontal": ["AF3", "AF4", "F3", "F4", "F7", "F8"], "Fronto-central": ["FC5", "FC6"],
               "Temporal": ["T7", "T8"], "Parietal": ["P7", "P8"], "Occipital": ["O1", "O2"]}
FEAT_TEXT = {"log_mean": "mean amplitude", "log_p10_static": "static load (p10)", "log_p50_median": "median load (p50)",
             "log_p90_peak": "peak load (p90)", "rest_share": "rest share", "mnf": "mean frequency",
             "mdf": "median frequency", "log_fi_nsm5": "Dimitrov index", "log_delta": "delta power",
             "log_theta": "theta power", "log_alpha": "alpha power", "log_beta": "beta power", "log_gamma": "gamma power",
             "rel_delta": "relative delta", "rel_theta": "relative theta", "rel_alpha": "relative alpha",
             "rel_beta": "relative beta", "rel_gamma": "relative gamma", "theta_alpha": "theta/alpha",
             "theta+alpha_beta": "(theta+alpha)/beta", "alpha_beta": "alpha/beta",
             "spectral_entropy": "spectral entropy"}
RATINGS = ["VAS", "Borg"]
GAP = 0.6                     # pair threshold of Eq. 10 (SD of the rating)
FDR = 0.05


# ================================================================== helpers
def zw(X, s):
    """z-score every column within participant (NaN-aware). No labels used."""
    X = np.array(X, float)
    one = X.ndim == 1
    X = X[:, None] if one else X
    for p in np.unique(s):
        i = s == p
        mu = np.nanmean(X[i], 0)
        sd = np.nanstd(X[i], 0)
        X[i] = (X[i] - mu) / np.where(sd > 1e-12, sd, 1.0)
    return X[:, 0] if one else X


def demean(x, cell):
    """Deviation from the cell mean; NaN where the value is missing or the cell has fewer than 2 values."""
    x = pd.Series(np.asarray(x, float))
    g = x.groupby(cell)
    n = np.asarray(g.transform("count").to_numpy())
    r = np.array((x - g.transform("mean")).to_numpy(), float)
    r[n < 2] = np.nan
    return r


def bh(p):
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if ok.sum():
        v = p[ok]
        o = np.argsort(v)
        r = v[o] * len(v) / np.arange(1, len(v) + 1)
        r = np.minimum.accumulate(r[::-1])[::-1]
        out = np.empty_like(v)
        out[o] = np.minimum(r, 1)
        q[ok] = out
    return q


def per_subject(sc, y, s, cell=None, min_pairs=3):
    """Eq. 10: within-participant pairwise AUROC, pairs differing by >= 0.6 SD; optional restriction to a cell."""
    thr = GAP * float(np.nanstd(y))
    out = {}
    for p in np.unique(s):
        idx = np.where(s == p)[0]
        groups = [idx] if cell is None else [idx[cell[idx] == c] for c in np.unique(cell[idx])]
        hits = []
        for i in groups:
            d = y[i][:, None] - y[i][None, :]
            a, b = np.nonzero(d >= thr)
            hits += list((sc[i][a] > sc[i][b]) + 0.5 * (sc[i][a] == sc[i][b]))
        if len(hits) >= min_pairs:
            out[str(p)] = float(np.mean(hits))
    return pd.Series(out, dtype=float)


def wil(v, mu=0.0):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)] - mu
    if len(v) < 3 or not np.any(v != 0):
        return 1.0
    return float(stats.wilcoxon(v).pvalue)


def boot_ci(v, n=5000, seed=0):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return np.nan, np.nan
    m = v[np.random.default_rng(seed).integers(0, len(v), (n, len(v)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def md_table(df, cols=None, floatfmt="{:.3f}"):
    df = df if cols is None else df[cols]
    lines = ["| " + " | ".join(str(c) for c in df.columns) + " |", "|" + "---|" * df.shape[1]]
    for _, r in df.iterrows():
        cells = []
        for v in r:
            if isinstance(v, (float, np.floating)):
                cells.append("" if not np.isfinite(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


# ================================================================== data
def load(channel_dir: Path, v7_dir: Path):
    d = pd.read_csv(channel_dir / "scores_channel.csv")
    z = np.load(v7_dir / "trial_features_v7.npz", allow_pickle=True)
    keys = d["trial_key"].astype(str).to_numpy()
    if not (z["keys"].astype(str) == keys).all():
        raise SystemExit("trial_features_v7.npz and scores_channel.csv list the trials in different orders")
    s = d["participant"].astype(str).to_numpy()
    emg = np.array(z["emg"], float)                                   # [n, 5, 10, 8], task column order
    eeg = np.array(z["eeg"], float)                                   # [n, 5, 14, 14], NaN = channel missing
    ok = z["ok"].astype(bool)
    eeg_ok = z["eeg_ok"].astype(bool) if "eeg_ok" in z.files else ok
    # channel order -> sensor order (same mapping as run_fusion_v6.mvic_references)
    f = v7_dir / "emg_channel_order.csv"
    nmap = 0
    if f.exists():
        oc = pd.read_csv(f)
        for _, r in oc.iterrows():
            toks = str(r["task column order (sensor numbers)"]).split()
            nums = [int(t) if t.isdigit() else None for t in toks]
            if sorted(n for n in nums if n) == list(range(1, 11)) and len(nums) == 10:
                perm = [nums.index(k) for k in range(1, 11)]
                i = s == str(r["worker"])
                if perm != list(range(10)):
                    emg[i] = emg[i][:, :, perm, :]
                    nmap += 1
    else:
        log.warning("emg_channel_order.csv not found in %s: EMG columns used in file order", v7_dir)
    emg[~ok] = np.nan
    eeg[~(ok & eeg_ok)] = np.nan
    act = d["activity"].astype(str).to_numpy()
    exo = (d["exo"].astype(str) == "with").astype(int).to_numpy()
    tmin = d["start_min"].to_numpy(float)
    cellR = pd.Series(s + "|" + act + "|" + exo.astype(str))
    cellT = pd.Series(s + "|" + act)
    rep = pd.Series(tmin).groupby(cellR).rank(method="first").to_numpy()
    Y = {"VAS": d["y_VAS"].to_numpy(float), "Borg": d["y_Borg"].to_numpy(float)}
    info = dict(n=len(s), workers=len(np.unique(s)), ok=int(ok.sum()), eeg_ok=int((ok & eeg_ok).sum()), remapped=nmap)
    return dict(d=d, s=s, act=act, exo=exo, tmin=tmin, rep=rep, cellR=cellR.to_numpy(), cellT=cellT.to_numpy(),
                Y=Y, emg=emg, eeg=eeg, info=info)


def features(D):
    """Trial-level features. level = mean over the 5 progress parts; dyn = slope over the parts (end vs start).
    Channel features z-scored within participant; groups/regions = mean of their channels."""
    s = D["s"]
    emg, eeg = D["emg"], D["eeg"]
    x = np.arange(5) - 2.0

    def slope(A):                                                   # A [n, 5, ...]
        m = np.nanmean(A, 1, keepdims=True)
        return np.nansum((A - m) * x.reshape((1, 5) + (1,) * (A.ndim - 2)), 1) / np.sum(x ** 2)

    out = {}
    for kind, A in (("level", None), ("dyn", None)):
        E = np.nanmean(emg, 1) if kind == "level" else slope(emg)    # [n, 10, 8]
        G = np.nanmean(eeg, 1) if kind == "level" else slope(eeg)    # [n, 14, 14]
        if kind == "dyn":                                            # slope in units of the participant's between-trial SD
            sdE = np.stack([np.nanstd(np.nanmean(emg[s == p], 1), 0) for p in np.unique(s)])
            sdG = np.stack([np.nanstd(np.nanmean(eeg[s == p], 1), 0) for p in np.unique(s)])
            wi = {p: k for k, p in enumerate(np.unique(s))}
            idx = np.array([wi[p] for p in s])
            E = E / np.where(sdE[idx] > 1e-12, sdE[idx], np.nan)
            G = G / np.where(sdG[idx] > 1e-12, sdG[idx], np.nan)
            E[~np.isfinite(np.nanmean(emg, 1))] = np.nan
            G[~np.isfinite(np.nanmean(eeg, 1))] = np.nan
        cols, names = [], []
        Ez = zw(E.reshape(len(s), -1), s).reshape(E.shape) if kind == "level" else E
        Gz = zw(G.reshape(len(s), -1), s).reshape(G.shape) if kind == "level" else G
        for g, ch in MUSCLE_GROUPS.items():
            for j, f in enumerate(EMG_FEATS):
                cols.append(np.nanmean(Ez[:, ch, j], 1))
                names.append(("EMG", g, f))
        for g, ch in EEG_REGIONS.items():
            ci = [EEG_CH.index(c) for c in ch]
            for j, f in enumerate(EEG_FEATS):
                cols.append(np.nanmean(Gz[:, ci, j], 1))
                names.append(("EEG", g, f))
        out[f"{kind}_group"] = (np.column_stack(cols), names)
        cols, names = [], []
        for c, m in enumerate(MUSCLES):
            for j, f in enumerate(EMG_FEATS):
                cols.append(Ez[:, c, j])
                names.append(("EMG", m, f))
        for c, e in enumerate(EEG_CH):
            for j, f in enumerate(EEG_FEATS):
                cols.append(Gz[:, c, j])
                names.append(("EEG", e, f))
        out[f"{kind}_channel"] = (np.column_stack(cols), names)
    # a-priori cross-modal indices (from within-participant z-scored channel features)
    Ez = zw(np.nanmean(emg, 1).reshape(len(s), -1), s).reshape(len(s), 10, 8)
    Gz = zw(np.nanmean(eeg, 1).reshape(len(s), -1), s).reshape(len(s), 14, 14)
    jf = EMG_FEATS.index
    pfi_m = (Ez[:, :, jf("log_mean")] + Ez[:, :, jf("log_fi_nsm5")] - Ez[:, :, jf("mdf")]) / 3   # [n, 10]
    je = EEG_FEATS.index
    front = [EEG_CH.index(c) for c in EEG_REGIONS["Frontal"]]
    post = [EEG_CH.index(c) for c in EEG_REGIONS["Parietal"] + EEG_REGIONS["Occipital"]]
    cfi = np.nanmean(np.column_stack([np.nanmean(Gz[:, front, je("rel_theta")], 1),
                                      np.nanmean(Gz[:, post, je("rel_alpha")], 1),
                                      np.nanmean(Gz[:, :, je("theta+alpha_beta")], 1)]), 1)
    idx = {"CFI (central, EEG)": cfi, "PFI (peripheral, all muscles)": np.nanmean(pfi_m, 1)}
    for g, ch in MUSCLE_GROUPS.items():
        idx[f"PFI {g}"] = np.nanmean(pfi_m[:, ch], 1)
    out["indices"] = idx
    return out


# ================================================================== section 2-5 screens
def screen(F, names, y, s, cell, min_n=6, drop_flat=True):
    """Per-participant Spearman of within-cell deviations; Wilcoxon across participants; BH-FDR over features."""
    yr = demean(y, cell)
    if drop_flat:                                    # cells where the target never changes carry no information
        sd = pd.Series(y).groupby(cell).transform("std").to_numpy()
        yr[~(sd > 1e-9)] = np.nan
    rows = []
    W = np.unique(s)
    for j, nm in enumerate(names):
        xr = demean(F[:, j], cell)
        rs, px, py = [], [], []
        for p in W:
            i = (s == p) & np.isfinite(xr) & np.isfinite(yr)
            if i.sum() >= min_n and np.std(xr[i]) > 1e-12 and np.std(yr[i]) > 1e-12:
                rs.append(stats.spearmanr(xr[i], yr[i])[0])
                px.append(stats.rankdata(xr[i]) / i.sum() - 0.5)
                py.append(stats.rankdata(yr[i]) / i.sum() - 0.5)
        rs = np.array(rs, float)
        rs = rs[np.isfinite(rs)]
        pooled = float(np.corrcoef(np.concatenate(px), np.concatenate(py))[0, 1]) if px else np.nan
        rows.append(dict(modality=nm[0], site=nm[1], feature=nm[2], mean_r=float(np.mean(rs)) if len(rs) else np.nan,
                         pooled_r=pooled, workers=len(rs), same_sign=int(max((rs > 0).sum(), (rs < 0).sum())),
                         p=wil(np.arctanh(np.clip(rs, -0.999, 0.999)))))
    df = pd.DataFrame(rows)
    df["q"] = bh(df["p"])
    return df


def mixed_check(F, names, y, s, cell, hits):
    """Random-slope mixed model on within-cell deviations: y_dev ~ x_dev + (1 + x_dev | participant)."""
    try:
        import statsmodels.formula.api as smf
    except Exception:
        return {}
    yr = demean(y, cell)
    res = {}
    for k in hits:
        x = demean(F[:, k], cell)
        i = np.isfinite(x) & np.isfinite(yr)
        df = pd.DataFrame({"y": zw(yr[i], s[i]), "x": zw(x[i], s[i]), "g": s[i]}).dropna()
        try:
            m = smf.mixedlm("y ~ x", df, groups=df["g"], re_formula="~x").fit(reml=True, method="lbfgs")
            res[k] = (float(m.params["x"]), float(m.pvalues["x"]))
        except Exception:
            try:
                m = smf.mixedlm("y ~ x", df, groups=df["g"]).fit(reml=True)
                res[k] = (float(m.params["x"]), float(m.pvalues["x"]))
            except Exception:
                pass
    return res


def describe(df, n=8):
    """Plain-language list of the FDR hits."""
    h = df[df["q"] < FDR].sort_values("p").head(n)
    if not len(h):
        return "none at FDR 5%"
    return "; ".join(f"{r.site} {FEAT_TEXT.get(r.feature, r.feature)} {'up' if r.mean_r > 0 else 'down'} "
                     f"(r={r.mean_r:+.2f}, {r.same_sign}/{r.workers} workers, q={fmt_p(r.q)})" for r in h.itertuples())


def heatmap(df, title, path, modality):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sub = df[df["modality"] == modality]
    sites = list(dict.fromkeys(sub["site"]))
    feats = list(dict.fromkeys(sub["feature"]))
    M = sub.pivot(index="site", columns="feature", values="mean_r").loc[sites, feats].to_numpy()
    Q = sub.pivot(index="site", columns="feature", values="q").loc[sites, feats].to_numpy()
    lim = max(0.1, float(np.nanmax(np.abs(M))) if np.isfinite(M).any() else 0.1)
    fig, ax = plt.subplots(figsize=(1.0 + 0.62 * len(feats), 1.2 + 0.42 * len(sites)))
    im = ax.imshow(M, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    for a in range(M.shape[0]):
        for b in range(M.shape[1]):
            if np.isfinite(M[a, b]):
                star = "*" if Q[a, b] < FDR else ""
                ax.text(b, a, f"{M[a, b]:+.2f}{star}", ha="center", va="center", fontsize=7,
                        color="white" if abs(M[a, b]) > 0.6 * lim else "#222")
    ax.set_xticks(range(len(feats)), [FEAT_TEXT.get(f, f) for f in feats], rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(len(sites)), sites, fontsize=8)
    ax.set_title(title, fontsize=9, loc="left")
    ax.spines[:].set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("mean within-worker Spearman r", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ================================================================== section 1: task recognition
def _clf():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000))


def _fit_predict(X, y, tr, te):
    m = _clf().fit(X[tr], y[tr])
    P = np.zeros((len(te), len(np.unique(y))))
    P[:, np.searchsorted(np.unique(y), m.classes_)] = m.predict_proba(X[te])
    return P


def loso_proba(X, y, s, rows=None, jobs=1):
    rows = np.arange(len(y)) if rows is None else rows
    out = np.zeros((len(y), len(np.unique(y))))
    W = np.unique(s[rows])
    from joblib import Parallel, delayed
    res = Parallel(n_jobs=jobs)(delayed(_fit_predict)(X, y, rows[s[rows] != p], rows[s[rows] == p]) for p in W)
    for p, P in zip(W, res):
        out[rows[s[rows] == p]] = P
    return out


def _nested_ctx(X, a, e, s, p):
    """For outer participant p: task probabilities of the training participants from inner leave-one-out (never trained on
    themselves), and of p from a model trained on all training participants."""
    tr = np.where(s != p)[0]
    te = np.where(s == p)[0]
    Pa, Pe = np.zeros((len(s), len(np.unique(a)))), np.zeros((len(s), 2))
    for q in np.unique(s[tr]):
        itr, ite = tr[s[tr] != q], tr[s[tr] == q]
        Pa[ite] = _fit_predict(X, a, itr, ite)
        Pe[ite] = _fit_predict(X, e, itr, ite)
    Pa[te] = _fit_predict(X, a, tr, te)
    Pe[te] = _fit_predict(X, e, tr, te)
    return p, Pa, Pe


def ctx_design(Pa, pe, tmin):
    return np.c_[Pa, pe, Pa * pe[:, None], tmin / 60.0]


def loso_ridge(Xc, y, s, alpha=1.0):
    from sklearn.linear_model import Ridge
    out = np.zeros(len(y))
    for p in np.unique(s):
        tr, te = s != p, s == p
        out[te] = Ridge(alpha=alpha).fit(Xc[tr], y[tr]).predict(Xc[te])
    return out


# ================================================================== section 6c / 7 helpers
def _impute(X):
    X = np.array(X, float)
    X[~np.isfinite(X)] = 0.0
    return X


def cca_fold(XE, XG, tr, te, ycols, k=3, npc=8, XE_te=None, XG_te=None):
    """PCA (per modality) + CCA fitted on training rows; returns held-out canonical variates (EMG side, EEG side),
    sign-oriented on the training rows to correlate positively with the first rating column, and the loadings."""
    from sklearn.cross_decomposition import CCA
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    sa, sb = StandardScaler().fit(XE[tr]), StandardScaler().fit(XG[tr])
    pa = PCA(min(npc, XE.shape[1]), random_state=0).fit(sa.transform(XE[tr]))
    pb = PCA(min(npc, XG.shape[1]), random_state=0).fit(sb.transform(XG[tr]))
    A = lambda r: pa.transform(sa.transform(XE[r]))
    B = lambda r: pb.transform(sb.transform(XG[r]))
    c = CCA(n_components=k, max_iter=2000).fit(A(tr), B(tr))
    Utr, Vtr = c.transform(A(tr), B(tr))
    XE_te = XE if XE_te is None else XE_te
    XG_te = XG if XG_te is None else XG_te
    Ute, Vte = c.transform(pa.transform(sa.transform(XE_te[te])), pb.transform(sb.transform(XG_te[te])))
    sign = np.sign([np.corrcoef(Utr[:, j] + Vtr[:, j], ycols[tr])[0, 1] or 1.0 for j in range(k)])
    sign[sign == 0] = 1
    return Ute * sign, Vte * sign, Utr * sign, Vtr * sign


def ridge_fold(X, y, s, tr, te):
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(X[tr])
    folds = list(GroupKFold(n_splits=5).split(X[tr], y[tr], s[tr]))
    m = RidgeCV(alphas=np.logspace(-1, 4, 16), cv=folds).fit(sc.transform(X[tr]), y[tr])
    return m.predict(sc.transform(X[te])), m.coef_


# ================================================================== main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser("run_signal_indicators")
    ap.add_argument("--channel-dir", default="./channel_fusion")
    ap.add_argument("--v7-dir", default="./pipeline_v7")
    ap.add_argument("--out-dir", default="./signal_indicators")
    ap.add_argument("--jobs", type=int, default=0)
    ap.add_argument("--no-nested", action="store_true", help="faster task-context inference (plain leave-one-out)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, datefmt="%H:%M:%S", format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    jobs = args.jobs if args.jobs > 0 else max((os.cpu_count() or 2) - 1, 1)
    D = load(Path(args.channel_dir), Path(args.v7_dir))
    s, Y, cellR, cellT = D["s"], D["Y"], D["cellR"], D["cellT"]
    act, exo, tmin, rep = D["act"], D["exo"], D["tmin"], D["rep"]
    FT = features(D)
    rep_md = ["# Signal fatigue indicators (EEG + EMG, pipeline v7 features)\n"]
    i = D["info"]
    rep_md.append(f"{i['n']} trials, {i['workers']} workers; usable EMG {i['ok']}, usable EEG {i['eeg_ok']}; "
                  f"EMG channels re-ordered to sensor order for {i['remapped']} workers.\n")
    # how much within-task information the ratings have
    rows = []
    for r in RATINGS:
        y = Y[r]
        thr = GAP * np.nanstd(y)
        n_all = n_T = n_R = 0
        for p in np.unique(s):
            k = np.where(s == p)[0]
            dd = y[k][:, None] - y[k][None, :] >= thr
            n_all += dd.sum()
            n_T += (dd & (cellT[k][:, None] == cellT[k][None, :])).sum()
            n_R += (dd & (cellR[k][:, None] == cellR[k][None, :])).sum()
        flat = (pd.Series(y).groupby(cellR).transform("std").fillna(0).to_numpy() < 1e-9).mean()
        rows.append(dict(rating=r, pairs_all=int(n_all), pairs_same_activity=int(n_T), pairs_same_activity_exo=int(n_R),
                         share_trials_in_flat_cells=float(flat)))
    pr = pd.DataFrame(rows)
    rep_md.append("Rating pairs available (Eq. 10 threshold). 'Flat' = the rating never changes across the "
                  "repetitions of that worker x activity x exoskeleton cell.\n\n" + md_table(pr) + "\n")
    exo_first = pd.DataFrame({"s": s, "e": exo, "t": tmin}).groupby("s").apply(
        lambda g: g.loc[g["e"] == 1, "t"].min() < g.loc[g["e"] == 0, "t"].min()).mean()
    rep_md.append(f"Session order: exoskeleton block first for {exo_first:.0%} of workers "
                  f"({'counterbalanced' if 0.25 < exo_first < 0.75 else 'NOT counterbalanced: exoskeleton effects are mixed with time in session'}).\n")

    # ---------------------------------------------------------------- 1 task recognition
    log.info("1 task recognition")
    XL, nL = FT["level_channel"]
    is_emg = np.array([n[0] == "EMG" for n in nL])
    sets = {"EMG": _impute(XL[:, is_emg]), "EEG": _impute(XL[:, ~is_emg]), "EEG+EMG": _impute(XL)}
    acts = sorted(np.unique(act))
    a_idx = np.array([acts.index(x) for x in act])
    rows, Pfus = [], None
    for nm, X in sets.items():
        Pa = loso_proba(X, a_idx, s, jobs=jobs)
        Pe = loso_proba(X, exo, s, jobs=jobs)
        pa, pe = Pa.argmax(1), Pe.argmax(1)
        from sklearn.metrics import balanced_accuracy_score
        rows.append({"signals": nm, "activity accuracy": (pa == a_idx).mean(),
                     "activity balanced acc.": balanced_accuracy_score(a_idx, pa),
                     "exoskeleton accuracy": (pe == exo).mean(),
                     "activity+exo accuracy": ((pa == a_idx) & (pe == exo)).mean()})
        if nm == "EEG+EMG":
            Pfus = (Pa, Pe)
    t1 = pd.DataFrame(rows)
    t1.to_csv(out / "s1_task_recognition.csv", index=False)
    cm = pd.crosstab(pd.Series(np.array(acts)[a_idx], name="true"), pd.Series(np.array(acts)[Pfus[0].argmax(1)], name="predicted"))
    cm.to_csv(out / "s1_confusion_activity.csv")
    rep_md.append("\n## 1. Do the signals recognise the task? (leave-one-worker-out, no context input)\n\n"
                  f"Chance: activity {1 / len(acts):.2f} (balanced), exoskeleton 0.50.\n\n" + md_table(t1) + "\n\n"
                  "Activity confusion (EEG+EMG, rows = true):\n\n" + md_table(cm.reset_index(), floatfmt="{:.0f}") + "\n")

    # ---------------------------------------------------------------- 2 within-task markers
    log.info("2 within-task fatigue markers")
    XG, nG = FT["level_group"]
    XC, nC = FT["level_channel"]
    S2 = {}
    rep_md.append("\n## 2. Fatigue markers within the same task\n\nEach feature against the rating, within worker and "
                  "task cell (cell R = activity x exoskeleton, only repetitions differ; cell T = activity). r = mean of "
                  "per-worker Spearman r; q = BH-FDR over all group/region features of that screen; 'same sign' = "
                  "workers whose r has the majority sign. Figures: s2_heat_*.png (* = q < 0.05).\n")
    for r in RATINGS:
        for cname, cell in (("T", cellT), ("R", cellR)):
            df = screen(XG, nG, Y[r], s, cell)
            dfc = screen(XC, nC, Y[r], s, cell)
            mm = mixed_check(XG, nG, Y[r], s, cell, list(df[df["q"] < FDR].sort_values("p").index[:15]))
            df["mixed_beta"] = [mm.get(k, (np.nan, np.nan))[0] for k in df.index]
            df["mixed_p"] = [mm.get(k, (np.nan, np.nan))[1] for k in df.index]
            df.to_csv(out / f"s2_markers_{r}_cell{cname}.csv", index=False)
            dfc.to_csv(out / f"s2_markers_{r}_cell{cname}_channels.csv", index=False)
            S2[(r, cname)] = df
            rep_md.append(f"\n**{r}, cell {cname}** — {describe(df)}.\n\n")
            top = df.sort_values("p").head(10).copy()
            top["p"] = top["p"].map(fmt_p)
            top["q"] = top["q"].map(lambda v: fmt_p(v))
            rep_md.append(md_table(top, ["modality", "site", "feature", "mean_r", "pooled_r", "same_sign", "workers",
                                         "p", "q", "mixed_beta", "mixed_p"]) + "\n")
            ch = dfc[dfc["q"] < FDR].sort_values("p").head(6)
            if len(ch):
                rep_md.append("\nStrongest single channels: " + "; ".join(
                    f"{x.site} {FEAT_TEXT.get(x.feature, x.feature)} r={x.mean_r:+.2f} ({x.same_sign}/{x.workers})"
                    for x in ch.itertuples()) + "\n")
            if cname == "T":
                for mod in ("EMG", "EEG"):
                    heatmap(df, f"{r}: within worker and activity, {mod}", out / f"s2_heat_{r}_{mod}.png", mod)

    # ---------------------------------------------------------------- 3 time on task
    log.info("3 time-on-task markers")
    dt = screen(XG, nG, rep.astype(float), s, cellR)
    dt.to_csv(out / "s3_time_on_task.csv", index=False)
    conc = dt[["modality", "site", "feature", "mean_r", "q"]].rename(columns={"mean_r": "r_time", "q": "q_time"})
    for r in RATINGS:
        conc[f"r_{r}"] = S2[(r, "R")]["mean_r"].to_numpy()
        conc[f"q_{r}"] = S2[(r, "R")]["q"].to_numpy()
    conc.to_csv(out / "s3_concordance.csv", index=False)
    both = conc[(conc["q_time"] < FDR) & ((conc["q_VAS"] < 0.2) | (conc["q_Borg"] < 0.2))]
    rho_c = {r: stats.spearmanr(conc["r_time"], conc[f"r_{r}"], nan_policy="omit")[0] for r in RATINGS}
    rep_md.append("\n## 3. Markers of accumulated work (repetition order; no self-report)\n\nWithin worker x activity x "
                  f"exoskeleton, feature against repetition 1-2-3. Hits: {describe(dt)}.\n\n"
                  f"Do the markers that drift with repetition also drift with the ratings? Spearman, across features, "
                  f"between the time-on-task r and the rating r (cell R): VAS {rho_c['VAS']:+.2f}, Borg {rho_c['Borg']:+.2f}. "
                  f"Features significant for time and at least suggestive (q < 0.2) for a rating: {len(both)}.\n\n")
    top = dt.sort_values("p").head(10).copy()
    top["p"], top["q"] = top["p"].map(fmt_p), top["q"].map(fmt_p)
    rep_md.append(md_table(top, ["modality", "site", "feature", "mean_r", "same_sign", "workers", "p", "q"]) + "\n")
    if len(both):
        rep_md.append("\nConcordant markers:\n\n" + md_table(both) + "\n")

    # ---------------------------------------------------------------- 4 within-trial dynamics
    log.info("4 within-trial dynamics")
    XD, nD = FT["dyn_group"]
    rows = []
    for a in acts + ["all"]:
        ia = np.ones(len(s), bool) if a == "all" else act == a
        for j, nm in enumerate(nD):
            wm = pd.Series(XD[ia, j]).groupby(s[ia]).mean().dropna()
            rows.append(dict(activity=a, modality=nm[0], site=nm[1], feature=nm[2], mean_slope=float(wm.mean()),
                             up=int((wm > 0).sum()), workers=len(wm), p=wil(wm.to_numpy())))
    dy = pd.DataFrame(rows)
    dy["q"] = np.nan
    for a in dy["activity"].unique():
        k = dy["activity"] == a
        dy.loc[k, "q"] = bh(dy.loc[k, "p"])
    dy.to_csv(out / "s4_within_trial_change.csv", index=False)
    keyf = [("EMG", g, f) for g in MUSCLE_GROUPS for f in ("log_mean", "mdf", "log_fi_nsm5")] + \
           [("EEG", g, f) for g in ("Frontal", "Parietal") for f in ("rel_theta", "rel_alpha", "theta+alpha_beta")]
    sub = dy[dy.apply(lambda x: (x.modality, x.site, x.feature) in keyf, axis=1)]
    piv = sub.pivot_table(index=["modality", "site", "feature"], columns="activity", values="mean_slope")
    rep_md.append("\n## 4. Change from the start to the end of a trial\n\nSlope over the 5 progress parts, in units of "
                  "the worker's between-trial SD per part (positive = rises during the trial); mean over workers. "
                  "Classic local muscle fatigue = amplitude and Dimitrov index up, median frequency down.\n\n"
                  + md_table(piv.reset_index()) + "\n")
    sig = dy[(dy["activity"] != "all") & (dy["q"] < FDR)].sort_values("p").head(12)
    if len(sig):
        rep_md.append("\nStrongest consistent within-trial changes: " + "; ".join(
            f"{x.activity}: {x.site} {FEAT_TEXT.get(x.feature, x.feature)} {'up' if x.mean_slope > 0 else 'down'} "
            f"({x.up}/{x.workers} up, q={fmt_p(x.q)})" for x in sig.itertuples()) + "\n")
    for r in RATINGS:
        dd = screen(XD, nD, Y[r], s, cellT)
        dd.to_csv(out / f"s4_dynamics_vs_{r}.csv", index=False)
        rep_md.append(f"\nDoes a larger within-trial change go with a higher {r} (within worker and activity)? "
                      f"{describe(dd)}.\n")

    # ---------------------------------------------------------------- 5 exoskeleton response
    log.info("5 exoskeleton response")
    rows, rows_d = [], []
    for a in acts:
        for p in np.unique(s):
            w, o = (s == p) & (act == a) & (exo == 1), (s == p) & (act == a) & (exo == 0)
            if w.sum() and o.sum():
                rows.append(dict(worker=p, activity=a, **{f"d_{r}": Y[r][w].mean() - Y[r][o].mean() for r in RATINGS},
                                 **{f"f{j}": np.nanmean(XG[w, j]) - np.nanmean(XG[o, j]) for j in range(len(nG))}))
    ex = pd.DataFrame(rows)
    for j, nm in enumerate(nG):
        v = ex.groupby("activity")[f"f{j}"]
        for a, g in v:
            rows_d.append(dict(activity=a, modality=nm[0], site=nm[1], feature=nm[2], mean_change=g.mean(),
                               lower=int((g < 0).sum()), workers=int(g.notna().sum()), p=wil(g.to_numpy())))
    exm = pd.DataFrame(rows_d)
    exm["q"] = bh(exm["p"])
    exm.to_csv(out / "s5_exo_effect_on_signals.csv", index=False)
    rows = []
    for r in RATINGS:
        dr = ex[f"d_{r}"] - ex.groupby("activity")[f"d_{r}"].transform("mean")
        rng = np.random.default_rng(0)
        for j, nm in enumerate(nG):
            df_ = ex[f"f{j}"] - ex.groupby("activity")[f"f{j}"].transform("mean")
            k = np.isfinite(df_) & np.isfinite(dr)
            if k.sum() < 10:
                continue
            rho = stats.spearmanr(df_[k], dr[k])[0]
            null = []
            a_k = ex["activity"][k].to_numpy()
            yk = dr[k].to_numpy()
            for _ in range(500):
                yp = yk.copy()
                for a in np.unique(a_k):
                    m = a_k == a
                    yp[m] = rng.permutation(yp[m])
                null.append(stats.spearmanr(df_[k], yp)[0])
            rows.append(dict(rating=r, modality=nm[0], site=nm[1], feature=nm[2], rho=rho, n=int(k.sum()),
                             p=(1 + np.sum(np.abs(null) >= abs(rho))) / 501))
    exr = pd.DataFrame(rows)
    exr["q"] = np.nan
    for r in RATINGS:
        k = exr["rating"] == r
        exr.loc[k, "q"] = bh(exr.loc[k, "p"])
    exr.to_csv(out / "s5_exo_response_vs_rating.csv", index=False)
    rep_md.append("\n## 5. Exoskeleton response\n\nWhat the exoskeleton changes in the signals (mean with − without "
                  "per worker and activity, within-worker z units; q over all tests):\n\n")
    top = exm[exm["q"] < FDR].sort_values("p").head(15)
    rep_md.append((md_table(top, ["activity", "modality", "site", "feature", "mean_change", "lower", "workers", "q"])
                   if len(top) else "No consistent exoskeleton effect on the signals at FDR 5%.") + "\n\n")
    rep_md.append("Do workers whose signals change more with the exoskeleton also report a larger change? (Spearman of "
                  "the per-worker changes after removing each activity's average change; permutation within activity)\n\n")
    for r in RATINGS:
        h = exr[(exr["rating"] == r)].sort_values("p").head(6)
        rep_md.append(f"**{r}:** " + "; ".join(f"{x.site} {FEAT_TEXT.get(x.feature, x.feature)} rho={x.rho:+.2f} "
                                              f"(p={fmt_p(x.p)}, q={fmt_p(x.q)})" for x in h.itertuples()) + "\n\n")

    # ---------------------------------------------------------------- 6 cross-modality
    log.info("6 cross-modality")
    IDX = FT["indices"]
    names6 = [("X", k, "index") for k in IDX]
    X6 = np.column_stack(list(IDX.values()))
    rep_md.append("\n## 6. Cross-modality\n\n**(a) A-priori indices.** CFI (central) = mean of frontal relative theta, "
                  "parietal-occipital relative alpha and (theta+alpha)/beta; PFI (peripheral) = mean over muscles of "
                  "amplitude, Dimitrov index and minus median frequency (all within-worker z).\n\n")
    rows = []
    for r in RATINGS:
        for cname, cell in (("T", cellT), ("R", cellR)):
            df = screen(X6, names6, Y[r], s, cell)
            for x in df.itertuples():
                rows.append(dict(rating=r, cell=cname, index=x.site, mean_r=x.mean_r, same_sign=x.same_sign,
                                 workers=x.workers, p=x.p))
    t6 = pd.DataFrame(rows)
    t6["q"] = bh(t6["p"])
    t6.to_csv(out / "s6a_indices.csv", index=False)
    rep_md.append(md_table(t6) + "\n\n")

    # double dissociation and partial correlations, per participant, cell T
    def per_worker_r(x, y, cell, ctrl=None):
        xr, yr = demean(x, cell), demean(y, cell)
        if ctrl is not None:
            cr = demean(ctrl, cell)
        out_ = {}
        for p in np.unique(s):
            i = (s == p) & np.isfinite(xr) & np.isfinite(yr)
            if ctrl is not None:
                i &= np.isfinite(cr)
            if i.sum() < 6:
                continue
            a_, b_ = stats.rankdata(xr[i]), stats.rankdata(yr[i])
            if ctrl is not None:
                c_ = stats.rankdata(cr[i])
                a_ = a_ - np.polyval(np.polyfit(c_, a_, 1), c_)
                b_ = b_ - np.polyval(np.polyfit(c_, b_, 1), c_)
            if np.std(a_) > 1e-9 and np.std(b_) > 1e-9:
                out_[p] = np.corrcoef(a_, b_)[0, 1]
        return pd.Series(out_)

    cfi, pfi = IDX["CFI (central, EEG)"], IDX["PFI (peripheral, all muscles)"]
    rows = []
    for nm, x in (("CFI", cfi), ("PFI", pfi)):
        rv, rb = per_worker_r(x, Y["VAS"], cellT), per_worker_r(x, Y["Borg"], cellT)
        pv, pb = per_worker_r(x, Y["VAS"], cellT, Y["Borg"]), per_worker_r(x, Y["Borg"], cellT, Y["VAS"])
        k = rv.index.intersection(rb.index)
        dlt = rv[k] - rb[k]
        rows.append(dict(index=nm, r_VAS=rv.mean(), r_Borg=rb.mean(), VAS_minus_Borg=dlt.mean(),
                         p_difference=wil(dlt.to_numpy()), partial_r_VAS_given_Borg=pv.mean(),
                         p_partial_VAS=wil(np.arctanh(np.clip(pv, -.999, .999))),
                         partial_r_Borg_given_VAS=pb.mean(), p_partial_Borg=wil(np.arctanh(np.clip(pb, -.999, .999)))))
    dd6 = pd.DataFrame(rows)
    dd6.to_csv(out / "s6a_dissociation.csv", index=False)
    rep_md.append("Double dissociation (within worker and activity; partial r removes the other rating):\n\n"
                  + md_table(dd6) + "\n\n")
    # (b) EEG-EMG balance vs mental-physical balance; brain-muscle coupling
    bal = zw(cfi, s) - zw(pfi, s)
    rbal = per_worker_r(bal, Y["VAS"] - Y["Borg"], cellT)
    coup = per_worker_r(cfi, pfi, cellT)
    coup_a = {a: per_worker_r(np.where(act == a, cfi, np.nan), pfi, cellT).mean() for a in acts}
    rep_md.append(f"**(b) Balance.** (CFI − PFI) against (VAS − Borg), within worker and activity: mean r = "
                  f"{rbal.mean():+.3f}, {int((rbal > 0).sum())}/{len(rbal)} workers positive, p = {fmt_p(wil(np.arctanh(np.clip(rbal, -.999, .999))))}. "
                  f"Brain-muscle coupling (CFI vs PFI within task): mean r = {coup.mean():+.3f} "
                  f"(p = {fmt_p(wil(np.arctanh(np.clip(coup, -.999, .999))))}); by activity: "
                  + ", ".join(f"{a} {v:+.2f}" for a, v in coup_a.items()) + ".\n\n")

    # (c) shared brain-muscle component (LOSO CCA on within-task deviations)
    gE = np.array([n[0] == "EMG" for n in nG])
    XE_d = _impute(np.column_stack([demean(XG[:, j], cellT) for j in np.where(gE)[0]]))
    XG_d = _impute(np.column_stack([demean(XG[:, j], cellT) for j in np.where(~gE)[0]]))
    yb = _impute(demean(Y["VAS"] + Y["Borg"], cellT))
    XE_raw = _impute(XG[:, gE])                          # same features without task demeaning (index at use time)
    XG_raw = _impute(XG[:, ~gE])
    K = 3
    U, V = np.full((len(s), K), np.nan), np.full((len(s), K), np.nan)
    for p in np.unique(s):
        tr, te = np.where(s != p)[0], np.where(s == p)[0]
        U[te], V[te], _, _ = cca_fold(XE_d, XG_d, tr, te, yb, k=K)
    rows = []
    for j in range(K):
        rc = pd.Series({p: np.corrcoef(U[s == p, j], V[s == p, j])[0, 1] for p in np.unique(s)})
        shared = (U[:, j] + V[:, j]) / 2
        row = dict(component=j + 1, heldout_canonical_r=rc.mean(), p_r=wil(np.arctanh(np.clip(rc.dropna(), -.999, .999))))
        for r in RATINGS:
            pw = per_worker_r(shared, Y[r], cellT)
            row[f"r_{r}"] = pw.mean()
            row[f"p_{r}"] = wil(np.arctanh(np.clip(pw, -.999, .999)))
        rows.append(row)
    cc = pd.DataFrame(rows)
    cc.to_csv(out / "s6c_cca.csv", index=False)
    # loadings of component 1 on all data (structure coefficients, for interpretation only)
    _, _, U1, V1 = cca_fold(XE_d, XG_d, np.arange(len(s)), np.arange(len(s)), yb, k=K)
    lo = []
    for j, nm in enumerate([n for n in nG if n[0] == "EMG"]):
        lo.append(dict(side="EMG", site=nm[1], feature=nm[2], loading=np.corrcoef(XE_d[:, j], U1[:, 0])[0, 1]))
    for j, nm in enumerate([n for n in nG if n[0] == "EEG"]):
        lo.append(dict(side="EEG", site=nm[1], feature=nm[2], loading=np.corrcoef(XG_d[:, j], V1[:, 0])[0, 1]))
    lo = pd.DataFrame(lo)
    lo.to_csv(out / "s6c_cca_loadings.csv", index=False)
    rep_md.append("**(c) Shared brain-muscle component.** CCA between within-task EMG and EEG variation (PCA 8 per "
                  "modality), fitted without the held-out worker; canonical r and rating correlations are on the "
                  "held-out worker.\n\n" + md_table(cc) + "\n\nComponent 1 loadings (largest |r|): "
                  + "; ".join(f"{x.side} {x.site} {FEAT_TEXT.get(x.feature, x.feature)} {x.loading:+.2f}"
                              for x in lo.reindex(lo["loading"].abs().sort_values(ascending=False).index).head(10).itertuples())
                  + "\n")

    # ---------------------------------------------------------------- 7 signal fatigue index + practical chain
    log.info("7 signal fatigue index")
    XLc, nLc = FT["level_channel"]
    emg_c = np.array([n[0] == "EMG" for n in nLc])
    Xd = _impute(np.column_stack([demean(XLc[:, j], cellT) for j in range(XLc.shape[1])]))
    Xraw = _impute(XLc)                                                   # same features, not demeaned (use time)
    Xi = _impute(np.column_stack([zw(v, s) for v in IDX.values()]))
    Xi_d = _impute(np.column_stack([demean(Xi[:, j], cellT) for j in range(Xi.shape[1])]))
    inter = _impute(np.column_stack([Xi[:, 0] * Xi[:, j] for j in range(1, Xi.shape[1])]))
    inter_d = _impute(np.column_stack([demean(inter[:, j], cellT) for j in range(inter.shape[1])]))
    fsets = {"EMG": (emg_c, False), "EEG": (~emg_c, False), "EEG+EMG": (np.ones(len(nLc), bool), False),
             "EEG+EMG+cross-modal": (np.ones(len(nLc), bool), True)}
    SC = {}
    coefs = {}
    for r in RATINGS:
        yd = demean(Y[r], cellT)
        for nm, (cols, cross) in fsets.items():
            sc = np.full(len(s), np.nan)
            cf = []
            for p in np.unique(s):
                tr = np.where((s != p) & np.isfinite(yd))[0]
                te = np.where(s == p)[0]
                A_tr, A_te = Xd[:, cols], Xraw[:, cols]
                if cross:
                    Ute, Vte, Utr, Vtr = cca_fold(XE_d, XG_d, tr, te, _impute(yd), k=K, XE_te=XE_raw, XG_te=XG_raw)
                    shared_tr, shared_te = np.zeros((len(s), K)), np.zeros((len(s), K))
                    shared_tr[tr], shared_te[te] = (Utr + Vtr) / 2, (Ute + Vte) / 2
                    A_tr = np.c_[A_tr, Xi_d, inter_d, shared_tr]
                    A_te = np.c_[A_te, Xi, inter, shared_te]
                from sklearn.linear_model import RidgeCV
                from sklearn.model_selection import GroupKFold
                from sklearn.preprocessing import StandardScaler
                st = StandardScaler().fit(A_tr[tr])
                folds = list(GroupKFold(n_splits=5).split(tr, groups=s[tr]))
                m = RidgeCV(alphas=np.logspace(-1, 4, 16), cv=folds).fit(st.transform(A_tr[tr]), yd[tr])
                sc[te] = m.predict(st.transform(A_te[te]))
                cf.append(m.coef_)
            SC[(r, nm)] = sc
            coefs[(r, nm)] = np.mean(cf, 0)
    # nested task-context inference from the signals
    log.info("7 task context recognised from the signals (%s)", "plain LOSO" if args.no_nested else "nested LOSO")
    Xall = sets["EEG+EMG"]
    if args.no_nested:
        Pa, Pe = Pfus
        ctx_inf = {r: loso_ridge(ctx_design(Pa, Pe[:, 1], tmin), Y[r], s) for r in RATINGS}
    else:
        from joblib import Parallel, delayed
        res = Parallel(n_jobs=jobs)(delayed(_nested_ctx)(Xall, a_idx, exo, s, p) for p in np.unique(s))
        ctx_inf = {r: np.zeros(len(s)) for r in RATINGS}
        from sklearn.linear_model import Ridge
        for p, Pa_, Pe_ in res:
            Xc = ctx_design(Pa_, Pe_[:, 1], tmin)
            for r in RATINGS:
                tr, te = s != p, s == p
                ctx_inf[r][te] = Ridge(alpha=1.0).fit(Xc[tr], Y[r][tr]).predict(Xc[te])
    onehot = np.eye(len(acts))[a_idx]
    ctx_true = {r: loso_ridge(ctx_design(onehot, exo.astype(float), tmin), Y[r], s) for r in RATINGS}
    rows = []
    PW = {}
    for r in RATINGS:
        y = Y[r]
        cand = {f"index: {nm}": SC[(r, nm)] for nm in fsets}
        cand["context logged (true task)"] = ctx_true[r]
        cand["context recognised from signals"] = ctx_inf[r]
        best = "EEG+EMG+cross-modal"
        for lab, c in (("logged context + index", ctx_true[r]), ("recognised context + index", ctx_inf[r])):
            cand[lab] = zw(c, s) + zw(SC[(r, best)], s)
        for nm, sc in cand.items():
            wT = per_subject(sc, y, s, cell=cellT)
            wA = per_subject(sc, y, s)
            PW[(r, nm)] = (wT, wA)
            lo_, hi_ = boot_ci(wT)
            rows.append(dict(rating=r, score=nm, within_task_auroc=wT.mean(), ci=f"[{lo_:.3f}, {hi_:.3f}]",
                             p_vs_chance=wil(wT.to_numpy(), 0.5), all_pairs_auroc=wA.mean(),
                             workers=len(wT)))
    t7 = pd.DataFrame(rows)
    # fusion gain of the index within task
    gains = []
    for r in RATINGS:
        f_ = PW[(r, "index: EEG+EMG+cross-modal")][0]
        for nm in ("index: EEG", "index: EMG", "index: EEG+EMG"):
            o = PW[(r, nm)][0]
            k = f_.index.intersection(o.index)
            dlt = f_[k] - o[k]
            gains.append(dict(rating=r, versus=nm, diff=dlt.mean(), better=f"{int((dlt > 0).sum())}/{len(k)}",
                              p=wil(dlt.to_numpy())))
        o = PW[(r, "context logged (true task)")][1]
        for nm in ("recognised context + index", "logged context + index"):
            f2 = PW[(r, nm)][1]
            k = f2.index.intersection(o.index)
            dlt = f2[k] - o[k]
            gains.append(dict(rating=r, versus=f"{nm} vs logged context (all pairs)", diff=dlt.mean(),
                              better=f"{int((dlt > 0).sum())}/{len(k)}", p=wil(dlt.to_numpy())))
    t7.to_csv(out / "s7_index_auroc.csv", index=False)
    g7 = pd.DataFrame(gains)
    g7.to_csv(out / "s7_comparisons.csv", index=False)
    rep_md.append("\n## 7. Signal fatigue index\n\nLinear (ridge) index learned only from within-task variation of the "
                  "training workers; applied to the held-out worker's signals with no task information. "
                  "within-task AUROC = Eq. 10 restricted to pairs of the same activity (chance 0.5); all-pairs = Eq. 10. "
                  "The last rows add the context, either logged or recognised from the signals (Section 1), as "
                  "equal-weight z-scores (no tuning).\n\n" + md_table(t7) + "\n\nComparisons (per worker, Wilcoxon):\n\n"
                  + md_table(g7) + "\n")
    # index weights -> what the index uses
    rows = []
    for r in RATINGS:
        c = coefs[(r, "EEG+EMG")]
        share_emg = np.abs(c[emg_c]).sum() / np.abs(c).sum()
        o = np.argsort(-np.abs(c))[:12]
        rows.append(f"**{r}** (EMG share of |weights| {share_emg:.0%}): " + "; ".join(
            f"{nLc[k][1]} {FEAT_TEXT.get(nLc[k][2], nLc[k][2])} {c[k]:+.3f}" for k in o))
        pd.DataFrame({"modality": [n[0] for n in nLc], "site": [n[1] for n in nLc], "feature": [n[2] for n in nLc],
                      "weight": c}).to_csv(out / f"s7_index_weights_{r}.csv", index=False)
    rep_md.append("\nLargest index weights (EEG+EMG, standardised, mean over folds):\n\n" + "\n\n".join(rows) + "\n")
    pd.DataFrame({"participant": s, "trial_key": D["d"]["trial_key"],
                  **{f"index__{nm}__{r}": SC[(r, nm)] for r in RATINGS for nm in fsets},
                  **{f"ctx_recognised__{r}": ctx_inf[r] for r in RATINGS}}).to_csv(out / "s7_scores.csv", index=False)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
        for ax, r in zip(axes, RATINGS):
            names = list(fsets)
            m = [PW[(r, f"index: {n}")][0].mean() for n in names]
            ci = [boot_ci(PW[(r, f"index: {n}")][0]) for n in names]
            ax.barh(range(len(names)), [v - 0.5 for v in m], left=0.5, color="#3b6fb6", height=0.55)
            ax.errorbar(m, range(len(names)), xerr=np.array([[v - a for v, (a, b) in zip(m, ci)],
                                                           [b - v for v, (a, b) in zip(m, ci)]]),
                        fmt="none", ecolor="#333", lw=1, capsize=2)
            ax.axvline(0.5, color="#888", lw=0.8, ls="--")
            ax.set_yticks(range(len(names)), names, fontsize=8)
            ax.set_title(f"{r}: within-task AUROC (signals only)", fontsize=9, loc="left")
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=8)
        fig.tight_layout()
        fig.savefig(out / "s7_index_auroc.png", dpi=200)
        plt.close(fig)
    except Exception as ex:
        log.warning("figure failed: %s", ex)
    (out / "signal_indicators.md").write_text("\n".join(rep_md), encoding="utf-8")
    log.info("written %s", out / "signal_indicators.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
