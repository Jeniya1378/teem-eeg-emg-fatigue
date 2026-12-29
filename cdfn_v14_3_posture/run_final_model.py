"""Earlier nested model-selection run (not a pipeline stage).

run_channel_fusion imports fit_xgb (gradient-boosted pairwise ranker for the xgb_ctx reference) from it.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import pickle
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from . import config as V9
from . import ablate_span as AB
from . import run_fusion_x as FX
from . import run_span_vas as RV

log = logging.getLogger("run_final_model")
TT = RV.TT
CANDS = ["span", "xgb_pairwise", "gbr_point", "linear_rank", "mlp_early", "actnorm_gbr"]
LABEL = {"final": "Final model: top-3 ensemble chosen by inner CV (pre-specified)",
         "best1": "Single best candidate chosen by inner CV",
         "span": "SPAN (joint, EEG+EMG)", "xgb_pairwise": "Gradient-boosted pairwise ranker (XGBoost)",
         "gbr_point": "Gradient-boosted regression trees", "linear_rank": "Linear pairwise ranker",
         "mlp_early": "Early fusion (MLP)", "actnorm_gbr": "Activity-normalised physiology + trees",
         "task_context": "Task context (activity + EXO)"}
N_INNER = 5
TOP_K = 3


# ================================================================== candidates
def _have_xgb():
    try:
        import xgboost  # noqa: F401
        return True
    except Exception:
        return False


def grades(y, s, k=10):
    g = np.zeros(len(y), dtype=int)
    for p in np.unique(s):
        m = s == p
        r = pd.Series(y[m]).rank(pct=True, method="average").to_numpy()
        g[m] = np.clip((r * k).astype(int), 0, k - 1)
    return g


def centred(y, s):
    return y - pd.Series(y).groupby(s).transform("mean").to_numpy()


def fit_xgb(X, y, s, seed):
    import xgboost as xgb
    codes = pd.factorize(s, sort=True)[0]
    o = np.argsort(codes, kind="stable")
    m = xgb.XGBRanker(objective="rank:pairwise", n_estimators=400, learning_rate=0.03, max_depth=3,
                      min_child_weight=5, subsample=0.8, colsample_bytree=0.3, reg_lambda=1.0,
                      lambdarank_pair_method="mean", lambdarank_num_pair_per_sample=8, tree_method="hist",
                      random_state=int(seed), n_jobs=1)
    m.fit(X[o], grades(y, s)[o], qid=codes[o])
    return lambda Xt: m.predict(Xt)


def fit_gbr(X, y, s, seed):
    from sklearn.ensemble import HistGradientBoostingRegressor
    m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=15,
                                      l2_regularization=1.0, random_state=int(seed))
    m.fit(X, centred(y, s))
    return lambda Xt: m.predict(Xt)


def fit_linear_rank(X, y, s, seed):
    from sklearn.linear_model import LogisticRegression
    pr = AB._pairs_within(y, s, None)
    if len(pr) < 20:
        return None
    rng = np.random.default_rng(int(seed))
    if len(pr) > 20000:
        pr = pr[rng.choice(len(pr), 20000, replace=False)]
    D = X[pr[:, 0]] - X[pr[:, 1]]
    m = LogisticRegression(C=0.05, fit_intercept=False, max_iter=3000)
    m.fit(np.vstack([D, -D]), np.r_[np.ones(len(D)), np.zeros(len(D))])
    w = m.coef_.ravel()
    return lambda Xt: Xt @ w


def fit_mlp(X, y, s, seed, base):
    net = RV.train_mlp(X, y, s, dict(base, seed=int(seed)))
    return None if net is None else (lambda Xt: RV.predict_mlp(net, Xt))


def _soft_deviation(X, s, P):
    out = np.zeros_like(X)
    for p in np.unique(s):
        i = np.where(s == p)[0]
        w = P[i]
        cen = (w.T @ X[i]) / np.maximum(w.sum(0), 1e-9)[:, None]       # activity centroids of this participant
        out[i] = X[i] - w @ cen
    return out


def fit_actnorm(X, y, s, act, n_act, seed):
    """Trees on activity-normalised physiology + population demand of the (inferred) activity."""
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(C=0.1, max_iter=3000).fit(X, act)
    yc = centred(y, s)
    norms_all = np.array([yc[act == a].mean() if (act == a).any() else 0.0 for a in range(n_act)])
    # leave-one-participant-out demand for training rows, so a participant's own ratings never feed its features
    A_tr = np.zeros(len(y))
    for p in np.unique(s):
        m = s == p
        o = ~m
        nm = np.array([yc[o & (act == a)].mean() if (o & (act == a)).any() else 0.0 for a in range(n_act)])
        A_tr[m] = nm[act[m]]
    onehot = np.eye(n_act)[act]
    F_tr = np.hstack([_soft_deviation(X, s, onehot), A_tr[:, None], onehot])
    g = fit_gbr(F_tr, y, s, seed)

    def pred(Xt, st):
        P = np.zeros((len(Xt), n_act))
        P[:, clf.classes_] = clf.predict_proba(Xt)
        F = np.hstack([_soft_deviation(Xt, st, P), (P @ norms_all)[:, None], P])
        return g(F)
    return pred


def fit_span(Vtr, Ytr, s, Mtr, seed, base):
    _, nx, _ = RV.train_joint(Vtr, Ytr, s, Mtr, dict(base, seed=int(seed)), stage2=True)
    return None if nx is None else (lambda Vt, Mt: RV.predict_heads(nx, Vt, Mt))


# ================================================================== one outer fold
_W: Dict = {}


def _worker_init(D, threads):
    AB._torch().set_num_threads(max(int(threads), 1))
    _W.update(D)


def _predict_all(tr, te, D, seeds, cands, span_outer=None):
    """Train every candidate on rows tr and score rows te; returns {(cand, outcome): scores}."""
    V, M, Y, subj, act, X, base = D["V"], D["M"], D["Y"], D["subj"], D["act"], D["X"], D["base"]
    out = {}
    if "span" in cands:
        if span_outer is not None:
            for t in TT:
                out[("span", t)] = span_outer[t][te]
        else:
            acc = {t: np.zeros(len(te)) for t in TT}
            k = 0
            for sd in seeds:
                f = fit_span([v[tr] for v in V], {t: Y[t][tr] for t in TT}, subj[tr], M[tr], sd, base)
                if f is None:
                    continue
                pr = f([v[te] for v in V], M[te])
                for t in TT:
                    acc[t] += pr[t]
                k += 1
            if k:
                for t in TT:
                    out[("span", t)] = acc[t] / k
    for t in TT:
        y = Y[t][tr]
        for c in cands:
            if c == "span":
                continue
            preds = []
            for sd in (seeds if c in ("xgb_pairwise", "mlp_early") else seeds[:1]):
                if c == "xgb_pairwise":
                    f = fit_xgb(X[tr], y, subj[tr], sd)
                    preds.append(f(X[te]))
                elif c == "gbr_point":
                    preds.append(fit_gbr(X[tr], y, subj[tr], sd)(X[te]))
                elif c == "linear_rank":
                    f = fit_linear_rank(X[tr], y, subj[tr], sd)
                    if f is not None:
                        preds.append(f(X[te]))
                elif c == "mlp_early":
                    f = fit_mlp(X[tr], y, subj[tr], sd, base)
                    if f is not None:
                        preds.append(f(X[te]))
                elif c == "actnorm_gbr":
                    f = fit_actnorm(X[tr], y, subj[tr], act[tr], D["n_act"], sd)
                    preds.append(f(X[te], subj[te]))
            if preds:
                out[(c, t)] = np.mean(preds, axis=0)
    return out


def _fold(k: int, s: str):
    D = _W
    subj, Y = D["subj"], D["Y"]
    tr_all, te = np.where(subj != s)[0], np.where(subj == s)[0]
    cands = D["cands"]
    res = {"participant": s, "inner": [], "outer": {}}
    # ---- inner CV over the training participants only
    workers = np.unique(subj[tr_all])
    rng = np.random.default_rng(10_000 + k)
    groups = np.array_split(rng.permutation(workers), N_INNER)
    inner_pred = {}
    inner_cands = [c for c in cands if c != "span" or D["span_inner"]]
    for g in groups:
        itr = tr_all[~np.isin(subj[tr_all], g)]
        ite = tr_all[np.isin(subj[tr_all], g)]
        pr = _predict_all(itr, ite, D, D["inner_seeds"], inner_cands)
        for key, v in pr.items():
            inner_pred.setdefault(key, np.full(len(subj), np.nan))[ite] = v
    for (c, t), v in inner_pred.items():
        m = ~np.isnan(v)
        auc = RV.per_subject(v[m], Y[t][m], subj[m])[0].mean()
        res["inner"].append({"participant": s, "candidate": c, "outcome": t, "inner_auroc": float(auc)})
    # ---- outer: every candidate trained on all 25 training participants, scored on the held-out participant
    res["outer"] = _predict_all(tr_all, te, D, D["outer_seeds"], cands, D.get("span_outer"))
    res["rows"] = te
    return res


# ================================================================== report
def report(out: Path, vas_dir: Path | None) -> None:
    f, sf = out / "scores_final.csv", out / "selection.csv"
    if not f.exists() or not sf.exists():
        log.error("no results in %s yet", out)
        return
    d = pd.read_csv(f)
    sel = pd.read_csv(sf)
    subj = d["participant"].astype(str).to_numpy()
    act, exo = d["activity"].astype(str).to_numpy(), d["exo"].astype(str).to_numpy()
    for t in TT:
        d[f"score__task_context__{t}"] = RV.task_context(d[f"y_{t}"].to_numpy(float), subj, act, exo)
    md = ["# Final model: nested selection among candidate model families", "",
          f"{len(d)} trials, {len(np.unique(subj))} held-out workers. Model choice used only the 25 training "
          "workers of each fold (inner 5-fold CV by worker); the held-out worker was never used to choose, tune "
          "or weight anything. Metric: Eq. (10), pairs >= 0.6 SD, workers with >= 3 pairs, participant bootstrap.", ""]
    T = {"main": [], "candidates": [], "selection": [], "pair_types": []}
    for t in TT:
        y = d[f"y_{t}"].to_numpy(float)
        col = lambda m: f"score__{m}__{t}"
        per = {m: RV.per_subject(d[col(m)].to_numpy(float), y, subj)[0]
               for m in ["final", "best1", *CANDS, "task_context"] if col(m) in d and d[col(m)].notna().any()}
        rows, ps, idx = [], [], []
        for m in ["final", "best1", "span", "mlp_early", "task_context"]:
            if m not in per:
                continue
            lo, hi = RV.boot_ci(per[m].values)
            r = {"outcome": RV.OUTCOME[t], "model": LABEL[m], "key": m, "auroc": per[m].mean(), "ci_lo": lo, "ci_hi": hi,
                 "gap_1.5sd": RV.per_subject(d[col(m)].to_numpy(float), y, subj, gap=1.5)[0].mean()}
            if m != "final":
                dm, dlo, dhi, nb, nn, p = RV.compare(per["final"], per[m])
                r.update({"final_minus": dm, "diff_lo": dlo, "diff_hi": dhi, "final_better": f"{nb}/{nn}", "p": p})
                idx.append(len(rows))
                ps.append(p)
            rows.append(r)
        for i, p in zip(idx, RV.holm(ps) if ps else []):
            rows[i]["p_holm"] = p
        T["main"] += rows
        st = sel[sel.outcome == t]
        for c in CANDS:
            if c not in per:
                continue
            lo, hi = RV.boot_ci(per[c].values)
            sc = st[st.candidate == c]
            T["candidates"].append({"outcome": RV.OUTCOME[t], "candidate": LABEL[c], "outer_auroc": per[c].mean(),
                                    "ci_lo": lo, "ci_hi": hi, "mean_inner_auroc": sc.inner_auroc.mean() if len(sc) else np.nan,
                                    "times_in_top3": int(sc.in_top3.sum()) if len(sc) else 0,
                                    "times_best": int(sc.best.sum()) if len(sc) else 0})
        for m in ["final", "span", "task_context"]:
            if col(m) not in d:
                continue
            from .run_span_h import pair_type_auroc
            for k, v in pair_type_auroc(d[col(m)].to_numpy(float), y, subj, act, exo).items():
                if v:
                    a = np.array([x[0] for x in v.values()])
                    lo, hi = RV.boot_ci(a)
                    T["pair_types"].append({"outcome": RV.OUTCOME[t], "pairs_of": k, "model": LABEL[m], "auroc": a.mean(),
                                            "ci_lo": lo, "ci_hi": hi, "participants": len(v),
                                            "pairs": int(sum(x[1] for x in v.values()))})
    T = {k: pd.DataFrame(v) for k, v in T.items()}
    for k, v in T.items():
        v.round(4).to_csv(out / f"results_final_{k}.csv", index=False)
    ci = lambda a, b: f"[{a:.3f}, {b:.3f}]"
    md += ["## 1. Final model and key comparators", "",
           "| Outcome | Model | AUROC [95% CI] | Gap >= 1.5 SD | Final minus model [95% CI] | Final better | p (Holm) |",
           "|---|---|---|---|---|---|---|"]
    for _, r in T["main"].iterrows():
        diff = "—" if r.key == "final" else f"{r.final_minus:+.3f} [{r.diff_lo:+.3f}, {r.diff_hi:+.3f}]"
        md.append(f"| {r.outcome} | {r.model} | {r.auroc:.3f} {ci(r.ci_lo, r.ci_hi)} | {r['gap_1.5sd']:.3f} | {diff} | "
                  f"{'—' if r.key == 'final' else r.final_better} | {RV.fp(r.get('p_holm', np.nan))} |")
    md += ["", "## 2. Candidates (held-out AUROC shown for transparency only; it was not used to choose)", "",
           "| Outcome | Candidate | Held-out AUROC [95% CI] | Mean inner-CV AUROC | In top 3 (folds) | Chosen best (folds) |",
           "|---|---|---|---|---|---|"]
    for _, r in T["candidates"].iterrows():
        md.append(f"| {r.outcome} | {r.candidate} | {r.outer_auroc:.3f} {ci(r.ci_lo, r.ci_hi)} | {r.mean_inner_auroc:.3f} | "
                  f"{r.times_in_top3}/{len(np.unique(subj))} | {r.times_best}/{len(np.unique(subj))} |")
    md += ["", "## 3. Final model by type of pair", "", "| Outcome | Pairs of | Model | AUROC [95% CI] | Participants | Pairs |",
           "|---|---|---|---|---|---|"]
    for _, r in T["pair_types"].iterrows():
        md.append(f"| {r.outcome} | {r.pairs_of} | {r.model} | {r.auroc:.3f} {ci(r.ci_lo, r.ci_hi)} | {r.participants} | {r.pairs} |")
    text = "\n".join(md)
    (out / "results_final.md").write_text(text, encoding="utf-8")
    print("\n" + text + f"\n\n-> {out / 'results_final.md'}")


def assemble(done, subj, keys, df, Y, exo, rep, out: Path) -> None:
    sdf = pd.DataFrame({"participant": subj, "trial_key": keys, "activity": df["posture"].astype(str).to_numpy(),
                        "exo": exo, "repetition": rep, "y_mental": Y["mental"], "y_physical": Y["physical"]})
    sel_rows = []
    for t in TT:
        for c in CANDS:
            sdf[f"score__{c}__{t}"] = np.nan
        sdf[f"score__final__{t}"] = np.nan
        sdf[f"score__best1__{t}"] = np.nan
    for r in done:
        te = r["rows"]
        inn = pd.DataFrame(r["inner"])
        for t in TT:
            avail = [c for c in CANDS if (c, t) in r["outer"]]
            for c in avail:
                sdf.loc[te, f"score__{c}__{t}"] = r["outer"][(c, t)]
            it = inn[(inn.outcome == t) & inn.candidate.isin(avail)].sort_values("inner_auroc", ascending=False)
            top = it.candidate.tolist()[:TOP_K]
            if not top:
                continue
            z = [RV.z_within(r["outer"][(c, t)], np.zeros(len(te))) for c in top]
            sdf.loc[te, f"score__final__{t}"] = np.mean(z, axis=0)
            sdf.loc[te, f"score__best1__{t}"] = r["outer"][(top[0], t)]
            for _, q in it.iterrows():
                sel_rows.append({"participant": r["participant"], "outcome": t, "candidate": q.candidate,
                                 "inner_auroc": q.inner_auroc, "in_top3": q.candidate in top, "best": q.candidate == top[0]})
    sdf.to_csv(out / "scores_final.csv", index=False)
    pd.DataFrame(sel_rows).to_csv(out / "selection.csv", index=False)


# ================================================================== driver
def main(argv=None) -> int:
    ap = argparse.ArgumentParser("run_final_model")
    ap.add_argument("--out-dir", default="./final_model")
    ap.add_argument("--vas-dir", default="./span_vas", help="run_span_vas output (held-out SPAN scores)")
    ap.add_argument("--outer-seeds", default="1337,1338,1339")
    ap.add_argument("--inner-seeds", default="1337")
    ap.add_argument("--no-span-inner", action="store_true", help="do not train SPAN inside the inner CV")
    ap.add_argument("--ratings", default=None)
    ap.add_argument("--mental-run", default="./span_mental")
    ap.add_argument("--mental-cache", default="./mental_features.pkl")
    ap.add_argument("--physical-run", default="./span_physical")
    ap.add_argument("--physical-cache", default="./physical_features.pkl")
    ap.add_argument("--jobs", type=int, default=0)
    ap.add_argument("--rerun", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, datefmt="%H:%M:%S", format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    vas_dir = Path(args.vas_dir) if args.vas_dir else None
    if args.report_only:
        report(out, vas_dir)
        return 0
    df, Xe, views, vnames, Yp, keys, vas, borg = RV.load_data(args, V9.make_config())
    subj = df["participant"].astype(str).to_numpy()
    rep = df["trial_index"].to_numpy(float)
    act_names = sorted(df["posture"].astype(str).unique())
    act = np.array([act_names.index(a) for a in df["posture"].astype(str)], dtype=np.int64)
    exo = RV.condition_of(df, keys)
    Y = {"mental": RV.outcome_from_rating(vas, rep, subj), "physical": Yp["physical"]}
    V = [FX.zscore_within(X, subj) for X in views]
    X = np.nan_to_num(np.hstack(V))
    midx, _, _ = FX.muscle_index(Xe.columns)
    M = FX.muscle_tokens(V[0], midx)
    base = AB.span_settings(Path(args.mental_run))
    cands = [c for c in CANDS if c != "xgb_pairwise" or _have_xgb()]
    if "xgb_pairwise" not in cands:
        log.warning("xgboost not installed: xgb_pairwise skipped (pip install xgboost to include it)")
    span_outer = None
    if vas_dir is not None and (vas_dir / "scores_vas.csv").exists():
        v = pd.read_csv(vas_dir / "scores_vas.csv")
        if (v["trial_key"].astype(str).to_numpy() == np.asarray(keys).astype(str)).all() and \
                all(f"score__span_joint__{t}" in v for t in TT):
            span_outer = {t: v[f"score__span_joint__{t}"].to_numpy(float) for t in TT}
            log.info("held-out SPAN scores read from %s", vas_dir)
    D = {"V": V, "M": M, "Y": Y, "subj": subj, "act": act, "n_act": len(act_names), "X": X, "base": base,
         "cands": cands, "span_inner": not args.no_span_inner, "span_outer": span_outer,
         "inner_seeds": [int(x) for x in args.inner_seeds.split(",")],
         "outer_seeds": [int(x) for x in args.outer_seeds.split(",")]}
    tag = {"cands": cands, "span_inner": D["span_inner"], "inner_seeds": D["inner_seeds"],
           "outer_seeds": D["outer_seeds"], "span_outer_from_vas": span_outer is not None, "n": len(subj), "version": 1}
    jobs = args.jobs if args.jobs > 0 else max((os.cpu_count() or 2) - 1, 1)
    log.info("%d trials, %d workers, %d features, candidates %s, SPAN in inner CV: %s, jobs %d", len(subj),
             len(np.unique(subj)), X.shape[1], cands, D["span_inner"], jobs)
    fdir = out / "folds"
    fdir.mkdir(exist_ok=True)
    subjects = list(np.unique(subj))
    todo, done = [], []
    for k, s in enumerate(subjects):
        f = fdir / f"fold_{s}.pkl"
        if f.exists() and not args.rerun:
            r = pickle.loads(f.read_bytes())
            if r.get("tag") == tag:
                done.append(r)
                continue
        todo.append((k, str(s)))
    log.info("%d folds saved, %d to run", len(done), len(todo))
    t0 = time.time()

    def keep(r):
        r["tag"] = tag
        (fdir / f"fold_{r['participant']}.pkl").write_bytes(pickle.dumps(r))
        done.append(r)
        n = len(done) - (len(subjects) - len(todo))
        el = time.time() - t0
        log.info("fold %d/%d (%s) | %.0f min elapsed, ~%.0f min left", n, len(todo), r["participant"], el / 60,
                 el / max(n, 1) * (len(todo) - n) / 60)

    if todo:
        if jobs <= 1:
            _worker_init(D, AB._torch().get_num_threads())
            for t_ in todo:
                keep(_fold(*t_))
        else:
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor, as_completed
            with ProcessPoolExecutor(max_workers=jobs, mp_context=mp.get_context("spawn"),
                                     initializer=_worker_init, initargs=(D, 1)) as ex:
                for fu in as_completed([ex.submit(_fold, *t_) for t_ in todo]):
                    keep(fu.result())
    assemble(done, subj, np.asarray(keys), df, Y, exo, rep, out)
    (out / "run_config.json").write_text(json.dumps({**tag, "top_k": TOP_K, "inner_folds": N_INNER}, indent=2))
    report(out, vas_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
