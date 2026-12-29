"""Earlier SPAN comparison on the survey outcomes (not a pipeline stage).

Its helpers are used throughout: load_data (trial table and raw VAS and Borg ratings from the stage 0b-0c outputs),
z_within (within-participant z-scoring of the targets), per_subject, boot_ci, compare, holm, and the MLP baseline
(train_mlp, predict_mlp).
"""
from __future__ import annotations

import argparse
import copy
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
from . import run_span_joint as SJ

log = logging.getLogger("run_span_vas")
TT = SJ.TT                     # internal head names: "mental" head = VAS, "physical" head = Borg
NAME = {"mental": "vas", "physical": "borg"}
OUTCOME = {"mental": "Mental fatigue (VAS)", "physical": "Physical fatigue (Borg CR10)"}
MARGIN = 0.6
LABEL = {"span_joint": "SPAN (joint, EEG+EMG)", "span_joint_s1": "SPAN stage 1 (EEG+EMG, no cross-modal)",
         "span_eeg": "SPAN, EEG only", "span_emg": "SPAN, EMG only", "span_avg": "Average of single-sensor SPANs",
         "span_sep": "SPAN, separate network per outcome", "mlp_eeg": "EEG only (MLP)", "mlp_emg": "EMG only (MLP)",
         "mlp_early": "Early fusion (MLP)", "mlp_late": "Late fusion (MLP)", "task_context": "Task context (activity + EXO)"}


# ================================================================== targets
def _pr(v):
    from scipy.stats import rankdata
    return (rankdata(v, method="average") - 0.5) / len(v)


def residualize(v, rep, tol=0.02, max_iter=50):
    """Within one participant: percentile rank, then remove the monotonic trend over repetitions."""
    from scipy.stats import spearmanr
    from sklearn.isotonic import IsotonicRegression
    x = _pr(np.asarray(v, float))
    best, best_rho = x.copy(), abs(np.nan_to_num(spearmanr(x, rep).statistic))
    for _ in range(max_iter):
        rho = spearmanr(x, rep).statistic
        if not np.isfinite(rho) or abs(rho) < tol:
            return x
        x = _pr(x - IsotonicRegression(increasing=bool(rho > 0)).fit_transform(rep, x))
        r = abs(np.nan_to_num(spearmanr(x, rep).statistic))
        if r < best_rho:
            best, best_rho = x.copy(), r
    return best


def outcome_from_rating(raw, rep, subj):
    out = np.full(len(raw), np.nan)
    for s in np.unique(subj):
        m = subj == s
        x = residualize(raw[m], rep[m])
        out[m] = x - x.mean()
    return out


def find_col(frame, names):
    if frame is None:
        return None
    low = {c.lower(): c for c in frame.columns}
    for n in names:
        if n in low:
            return frame[low[n]].to_numpy(float)
    return None


def load_data(args, cfg9):
    """As run_span_joint.load_both, plus the raw VAS and Borg ratings of the same trials."""
    dm, Xm, frm, tsm = AB.load_target("mental", Path(args.mental_run), Path(args.mental_cache))
    dp, Xp, frp, tsp = AB.load_target("physical", Path(args.physical_run), Path(args.physical_cache))
    km, kp = FX.trial_keys(dm), FX.trial_keys(dp)
    pos_p = {k: i for i, k in enumerate(kp)}
    rows_m = np.array([i for i, k in enumerate(km) if k in pos_p])
    rows_p = np.array([pos_p[km[i]] for i in rows_m])
    df = dm.iloc[rows_m].reset_index(drop=True)
    views, vnames = AB.view_list(Xm, frm, cfg9)
    views = [v[rows_m] for v in views]
    Y = {"mental": tsm["y_true"].to_numpy(float)[rows_m], "physical": tsp["y_true"].to_numpy(float)[rows_p]}
    keys = np.asarray(km)[rows_m]
    vas_names, borg_names = ["vas", "vas_raw", "mental_vas", "vas_score"], ["borg", "borg_raw", "borg_cr10", "cr10"]
    vas = next((c[rows_m] for c in (find_col(tsm, vas_names), find_col(dm, vas_names)) if c is not None), None)
    borg = next((c[rows_p] for c in (find_col(tsp, borg_names), find_col(dp, borg_names)) if c is not None), None)
    if borg is None:
        b2 = find_col(tsm, borg_names)
        borg = b2[rows_m] if b2 is not None else None
    if args.ratings:
        r = pd.read_csv(args.ratings).set_index("trial_key")
        vas = r.loc[keys, "vas"].to_numpy(float)
        borg = r.loc[keys, "borg"].to_numpy(float)
    if vas is None or borg is None:
        raise SystemExit("raw VAS/Borg ratings not found in the run folders (columns of the mental run: "
                         f"{list(tsm.columns)[:12]}...). Give them with --ratings ratings.csv "
                         "(columns trial_key, vas, borg).")
    return df, Xm, views, vnames, Y, keys, vas, borg


def condition_of(df, keys):
    k = pd.Series(np.asarray(keys).astype(str)).str.lower()
    c = np.where(k.str.contains("with_exo"), "with", np.where(k.str.contains("no_exo"), "without", ""))
    if (c == "").any():
        for col in ("exo", "condition", "exo_condition"):
            if col in df.columns:
                c = np.where(df[col].astype(str).str.lower().str.startswith("with"), "with", "without")
                break
    return np.asarray(c)


# ================================================================== SPAN training
def train_joint(V_tr, Y_tr, s_tr, M_tr, cfg, stage2=True):
    """run_span_joint.train_joint step by step (same seeding, split, loops), returning the stage-1
    network as well. With stage2=False it is the single-sensor SPAN (no cross-modal module)."""
    torch = AB._torch()
    w = {t: 1.0 for t in TT}
    rng = np.random.default_rng(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    uniq = np.unique(s_tr)
    n_val = int(min(cfg["inner_val_subjects"], max(len(uniq) // 5, 1)))
    val_s = set(rng.choice(uniq, size=n_val, replace=False).tolist())
    is_val = np.array([s in val_s for s in s_tr])
    fit_idx, val_idx = np.where(~is_val)[0], np.where(is_val)[0]
    sub_ids = {s: k for k, s in enumerate(np.unique(s_tr[fit_idx]))}
    y_sub = np.array([sub_ids.get(s, 0) for s in s_tr], dtype=np.int64)
    Mz = M_tr if M_tr is not None else np.zeros((len(s_tr), 1, 1))
    F = {"fit_idx": fit_idx, "val_idx": val_idx,
         "Vt": [torch.tensor(v, dtype=torch.float32) for v in V_tr],
         "Mt": torch.tensor(Mz, dtype=torch.float32),
         "st": torch.tensor(y_sub, dtype=torch.long),
         "pt": torch.zeros(len(s_tr), dtype=torch.long),
         "pf": {t: AB._pairs_within(Y_tr[t][fit_idx], s_tr[fit_idx], None) for t in TT},
         "pv": {t: AB._pairs_within(Y_tr[t][val_idx], s_tr[val_idx], None) for t in TT}}
    if any(len(F["pf"][t]) < 20 for t in TT):
        return None, None, {}
    net = SJ.build_joint([v.shape[1] for v in V_tr], len(sub_ids), 0, cfg)
    Vt, Mt = F["Vt"], F["Mt"]
    fwd = lambda n, rows, lamb: n([v[rows] for v in Vt], Mt[rows], lamb=lamb)
    fwd_all = lambda n: n([v for v in Vt], Mt, lamb=0.0)
    lamb_fn = lambda ep: cfg["adv_weight"] * (2.0 / (1.0 + np.exp(-10 * ep / cfg["epochs"])) - 1.0)
    b1 = SJ._joint_loop(net, fwd, fwd_all, F, cfg, rng, lamb_fn, w, 0.0)
    stage1 = copy.deepcopy(net)
    if not stage2:
        return stage1, None, {"stage1_val_mean": b1["mean"]}
    s2 = int(cfg["seed"]) + FX.STAGE2_OFFSET
    torch.manual_seed(s2)
    rng2 = np.random.default_rng(s2)
    jx = SJ.wrap_joint_x(copy.deepcopy(net), M_tr.shape[1], M_tr.shape[2], cfg)
    start = SJ._val(jx, fwd_all, F, TT)
    lam = cfg["adv_weight"] * (2.0 / (1.0 + np.exp(-10.0)) - 1.0)
    b2 = SJ._joint_loop(jx, fwd, fwd_all, F, cfg, rng2, lambda ep: lam, w, 0.0, start=start,
                        start_state=FX._state(jx), lr=cfg["lr"] * cfg.get("stage2_lr_mult", 1.0))
    return stage1, jx, {"stage1_val_mean": b1["mean"], "start_val_mean": start["mean"],
                        "best_val_mean": b2["mean"], "accepted": bool(b2["mean"] > start["mean"] + 1e-5)}


def predict_heads(net, V_te, M_te):
    Mz = M_te if M_te is not None else np.zeros((len(V_te[0]), 1, 1))
    return SJ.predict_joint(net, V_te, Mz)[0]


# ================================================================== perceptron baselines
def train_mlp(X_tr, y_tr, s_tr, cfg):
    torch = AB._torch()
    nn = torch.nn
    rng = np.random.default_rng(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    uniq = np.unique(s_tr)
    n_val = int(min(cfg["inner_val_subjects"], max(len(uniq) // 5, 1)))
    val_s = set(rng.choice(uniq, size=n_val, replace=False).tolist())
    is_val = np.array([s in val_s for s in s_tr])
    fit_idx, val_idx = np.where(~is_val)[0], np.where(is_val)[0]
    pf = AB._pairs_within(y_tr[fit_idx], s_tr[fit_idx], None)
    pv = AB._pairs_within(y_tr[val_idx], s_tr[val_idx], None)
    if len(pf) < 20:
        return None
    net = nn.Sequential(nn.Linear(X_tr.shape[1], cfg["hidden"]), nn.GELU(), nn.Dropout(cfg["dropout"]),
                        nn.Linear(cfg["hidden"], 1))
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    Xt = torch.tensor(np.nan_to_num(X_tr), dtype=torch.float32)
    sp = torch.nn.functional.softplus
    best, best_state, bad = -np.inf, None, 0
    for ep in range(cfg["epochs"]):
        net.train()
        sel = rng.choice(len(pf), size=int(min(cfg["batch_pairs"], len(pf))), replace=False)
        i = torch.tensor(fit_idx[pf[sel, 0]], dtype=torch.long)
        j = torch.tensor(fit_idx[pf[sel, 1]], dtype=torch.long)
        opt.zero_grad()
        loss = sp(-(net(Xt[i]) - net(Xt[j]))).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if ep % 2 == 0 and len(pv) >= 10:
            net.eval()
            with torch.no_grad():
                sc = net(Xt).squeeze(-1).numpy()
            a, b = sc[val_idx[pv[:, 0]]], sc[val_idx[pv[:, 1]]]
            acc = float((a > b).mean() + 0.5 * (a == b).mean())
            if acc > best + 1e-5:
                best, bad = acc, 0
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= cfg["patience"]:
                    break
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    return net


def predict_mlp(net, X):
    torch = AB._torch()
    with torch.no_grad():
        return net(torch.tensor(np.nan_to_num(X), dtype=torch.float32)).squeeze(-1).numpy()


# ================================================================== one fold
_W: Dict = {}


def _worker_init(D, threads):
    AB._torch().set_num_threads(max(int(threads), 1))
    _W.update(D)


def _fold(seed: int, s: str):
    D = _W
    V, M, Y, subj, base = D["V"], D["M"], D["Y"], D["subj"], D["base"]
    cfg = dict(base, seed=int(seed))
    te, tr = subj == s, subj != s
    Ytr = {t: Y[t][tr] for t in TT}
    res = {"seed": seed, "participant": s, "scores": {}, "info": []}
    sets = {"both": list(range(len(V))), "eeg": list(range(1, len(V))), "emg": [0]}

    def views(idx, rows):
        return [V[k][rows] for k in idx]

    # joint SPAN, EEG+EMG: stage 1 and final
    n1, nx, inf = train_joint(views(sets["both"], tr), Ytr, subj[tr], M[tr], cfg, stage2=True)
    if n1 is not None:
        for t, v in predict_heads(n1, views(sets["both"], te), M[te]).items():
            res["scores"][("span_joint_s1", t)] = v
        for t, v in predict_heads(nx, views(sets["both"], te), M[te]).items():
            res["scores"][("span_joint", t)] = v
        res["info"].append({"model": "span_joint", **inf})
    # single-sensor SPAN (joint objective, stage 1)
    for m, key in (("span_eeg", "eeg"), ("span_emg", "emg")):
        n1, _, inf = train_joint(views(sets[key], tr), Ytr, subj[tr], None, cfg, stage2=False)
        if n1 is not None:
            for t, v in predict_heads(n1, views(sets[key], te), None).items():
                res["scores"][(m, t)] = v
            res["info"].append({"model": m, **inf})
    # separate SPAN, one network per outcome
    if not D["skip_separate"]:
        for t in TT:
            net1, F1 = FX.train_span(views(sets["both"], tr), Ytr[t], subj[tr], cfg)
            if net1 is None:
                continue
            net2, inf = FX.train_stage2(net1, "full", F1, M[tr], cfg)
            res["scores"][("span_sep", t)] = FX.predict(net2, views(sets["both"], te), M[te])[0]
            res["info"].append({"model": "span_sep", "target": t, **inf})
    # perceptron baselines
    X = {"mlp_eeg": np.hstack(views(sets["eeg"], slice(None))), "mlp_emg": V[0],
         "mlp_early": np.hstack(views(sets["both"], slice(None)))}
    for m, Xm in X.items():
        for t in TT:
            net = train_mlp(Xm[tr], Ytr[t], subj[tr], cfg)
            if net is not None:
                res["scores"][(m, t)] = predict_mlp(net, Xm[te])
    return res


# ================================================================== evaluation
def z_within(v, subj):
    v = np.asarray(v, float)
    out = np.full(len(v), np.nan)
    for s in np.unique(subj):
        m = subj == s
        sd = np.nanstd(v[m])
        out[m] = (v[m] - np.nanmean(v[m])) / (sd if sd > 1e-12 else 1.0)
    return out


def per_subject(sc, y, subj, gap=MARGIN, min_pairs=3, cell=None):
    thr = gap * float(np.nanstd(y))
    out, npairs = {}, 0
    for s in np.unique(subj):
        idx = np.where(subj == s)[0]
        groups = [idx] if cell is None else [idx[cell[idx] == c] for c in np.unique(cell[idx])]
        hits = []
        for i in groups:
            d = y[i][:, None] - y[i][None, :]
            a, b = np.nonzero(d >= thr)
            hits += list((sc[i][a] > sc[i][b]) + 0.5 * (sc[i][a] == sc[i][b]))
        if len(hits) >= min_pairs:
            out[str(s)] = float(np.mean(hits))
            npairs += len(hits)
    return pd.Series(out, dtype=float), npairs


def boot_ci(v, n=10000, seed=0):
    v = np.asarray(v, float)
    m = v[np.random.default_rng(seed).integers(0, len(v), (n, len(v)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj, run = np.empty(len(p)), 0.0
    for i, j in enumerate(o):
        run = max(run, (len(p) - i) * p[j])
        adj[j] = min(run, 1.0)
    return adj


def compare(ref: pd.Series, other: pd.Series):
    from scipy.stats import wilcoxon
    ss = sorted(set(ref.index) & set(other.index))
    d = np.array([ref[s] - other[s] for s in ss])
    lo, hi = boot_ci(d)
    p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    return d.mean(), lo, hi, int((d > 0).sum()), len(d), p


def task_context(y, subj, post, cond):
    yc = y - pd.Series(y).groupby(subj).transform("mean").to_numpy()
    tc = np.full(len(y), np.nan)
    for i in range(len(y)):
        m = (post == post[i]) & (cond == cond[i]) & (subj != subj[i])
        tc[i] = np.nanmean(yc[m]) if m.any() else np.nan
    return tc


def add_derived(d: pd.DataFrame, subj, post, cond):
    for t in TT:
        if f"score__mlp_eeg__{t}" in d and f"score__mlp_emg__{t}" in d:
            d[f"score__mlp_late__{t}"] = (z_within(d[f"score__mlp_eeg__{t}"], subj)
                                          + z_within(d[f"score__mlp_emg__{t}"], subj)) / 2
        if f"score__span_eeg__{t}" in d and f"score__span_emg__{t}" in d:
            d[f"score__span_avg__{t}"] = (z_within(d[f"score__span_eeg__{t}"], subj)
                                          + z_within(d[f"score__span_emg__{t}"], subj)) / 2
        d[f"score__task_context__{t}"] = task_context(d[f"y_{t}"].to_numpy(float), subj, post, cond)
    return d


def fp(p):
    return "—" if p is None or not np.isfinite(p) else ("< 0.001" if p < 0.001 else f"{p:.3f}")


def report(out: Path, mental_target: str) -> None:
    f = out / "scores_vas.csv"
    if not f.exists():
        log.error("no %s yet", f)
        return
    d = pd.read_csv(f)
    if mental_target == "paper":
        OUTCOME["mental"] = "Mental fatigue (paper target: VAS + EEG marker)"
    subj = d["participant"].astype(str).to_numpy()
    post, cond = d["activity"].astype(str).to_numpy(), d["exo"].astype(str).to_numpy()
    cell = np.array([f"{a}|{b}" for a, b in zip(post, cond)])
    d = add_derived(d, subj, post, cond)
    bys = pd.read_csv(out / "scores_by_seed.csv") if (out / "scores_by_seed.csv").exists() else None
    md = [f"# SPAN on the survey outcomes ({'VAS' if mental_target == 'vas' else 'paper mental target'} and Borg)", "",
          f"{len(d)} trials, {len(np.unique(subj))} participants. Pairs: same participant, outcome differs by "
          f">= {MARGIN} SD. AUROC = Eq. (10), mean over participants with >= 3 pairs; 95% CI = participant "
          "bootstrap. Scores are three-seed ensembles (seed scores averaged, then scored).", ""]
    main_rows, matched_rows, js_rows, same_rows, seed_rows, raw_rows = [], [], [], [], [], []
    comps = ["span_eeg", "span_emg", "span_avg", "mlp_eeg", "mlp_emg", "mlp_early", "mlp_late"]
    for t in TT:
        y = d[f"y_{t}"].to_numpy(float)
        has = lambda m: f"score__{m}__{t}" in d and d[f"score__{m}__{t}"].notna().any()
        per = {}
        for m in ["span_joint", "span_joint_s1", "span_sep"] + comps + ["task_context"]:
            if has(m):
                per[m], n = per_subject(d[f"score__{m}__{t}"].to_numpy(float), y, subj)
                per[m + "@pairs"] = n
        per15 = {m: per_subject(d[f"score__{m}__{t}"].to_numpy(float), y, subj, gap=1.5)[0]
                 for m in per if not m.endswith("@pairs")}
        # ---- main table: SPAN vs comparators (Holm across the physiological comparators)
        rows, ps, idx = [], [], []
        for m in ["span_joint"] + comps + ["task_context"]:
            if m not in per:
                continue
            v = per[m]
            lo, hi = boot_ci(v.values)
            r = {"outcome": OUTCOME[t], "model": LABEL[m], "key": m, "auroc": v.mean(), "ci_lo": lo, "ci_hi": hi,
                 "gap_1.5sd": per15[m].mean(), "participants": len(v), "pairs": per[m + "@pairs"]}
            if m != "span_joint" and "span_joint" in per:
                dm, dlo, dhi, nb, nn, p = compare(per["span_joint"], v)
                r.update({"span_minus": dm, "diff_lo": dlo, "diff_hi": dhi, "span_better": f"{nb}/{nn}", "p": p})
                if m != "task_context":
                    idx.append(len(rows))
                    ps.append(p)
            rows.append(r)
        for i, p in zip(idx, holm(ps) if ps else []):
            rows[i]["p_holm"] = p
        for r in rows:
            if r["key"] == "task_context":
                r["p_holm"] = r.get("p")
        main_rows += rows
        # ---- matched sensor comparison: same architecture (stage 1), only the input changes
        if "span_joint_s1" in per:
            fam = []
            for m in ("span_eeg", "span_emg"):
                if m in per:
                    dm, dlo, dhi, nb, nn, p = compare(per["span_joint_s1"], per[m])
                    fam.append({"outcome": OUTCOME[t], "comparison": f"EEG+EMG minus {LABEL[m].split(', ')[1]}",
                                "eeg_emg": per["span_joint_s1"].mean(), "single": per[m].mean(), "diff": dm,
                                "diff_lo": dlo, "diff_hi": dhi, "eeg_emg_better": f"{nb}/{nn}", "p": p})
            for r, p in zip(fam, holm([r["p"] for r in fam])):
                r["p_holm"] = p
            matched_rows += fam
            if "span_joint" in per:
                dm, dlo, dhi, nb, nn, p = compare(per["span_joint"], per["span_joint_s1"])
                matched_rows.append({"outcome": OUTCOME[t], "comparison": "cross-modal stage: SPAN minus stage 1",
                                     "eeg_emg": per["span_joint"].mean(), "single": per["span_joint_s1"].mean(),
                                     "diff": dm, "diff_lo": dlo, "diff_hi": dhi, "eeg_emg_better": f"{nb}/{nn}",
                                     "p": p, "p_holm": p})
        # ---- joint vs separate
        if "span_sep" in per and "span_joint" in per:
            dm, dlo, dhi, nb, nn, p = compare(per["span_joint"], per["span_sep"])
            js_rows.append({"outcome": OUTCOME[t], "joint": per["span_joint"].mean(), "separate": per["span_sep"].mean(),
                            "joint_minus_separate": dm, "diff_lo": dlo, "diff_hi": dhi, "joint_better": f"{nb}/{nn}",
                            "p": p})
        # ---- same activity and EXO condition
        for m in ["span_joint", "span_eeg", "span_emg", "mlp_early", "mlp_late"]:
            if m in per:
                v, n = per_subject(d[f"score__{m}__{t}"].to_numpy(float), y, subj, min_pairs=1, cell=cell)
                lo, hi = boot_ci(v.values)
                same_rows.append({"outcome": OUTCOME[t], "model": LABEL[m], "auroc": v.mean(), "ci_lo": lo, "ci_hi": hi,
                                  "participants": len(v), "pairs": n})
        # ---- seed aggregation
        if bys is not None:
            for m in ["span_joint", "span_eeg", "span_emg", "span_sep", "mlp_early"]:
                cols = [c for c in bys.columns if c.startswith(f"score__{m}__{t}__seed")]
                if not cols:
                    continue
                seed_auc = [per_subject(bys[c].to_numpy(float), y, subj)[0].mean() for c in cols]
                seed_rows.append({"outcome": OUTCOME[t], "model": LABEL[m], "ensemble_then_score": per[m].mean(),
                                  "score_each_seed_then_average": float(np.mean(seed_auc)),
                                  "per_seed": ", ".join(f"{a:.3f}" for a in seed_auc)})
        # ---- raw ratings (secondary)
        yr = z_within(d[f"raw_{NAME[t]}"].to_numpy(float), subj)
        for m in ["span_joint", "span_eeg", "span_emg", "mlp_early", "mlp_late"]:
            if m in per:
                v, n = per_subject(d[f"score__{m}__{t}"].to_numpy(float), yr, subj)
                raw_rows.append({"outcome": OUTCOME[t] + ", raw rating", "model": LABEL[m], "auroc": v.mean(),
                                 "participants": len(v), "pairs": n})
        tcr, n = per_subject(task_context(yr, subj, post, cond), yr, subj)
        raw_rows.append({"outcome": OUTCOME[t] + ", raw rating", "model": LABEL["task_context"], "auroc": tcr.mean(),
                         "participants": len(tcr), "pairs": n})

    T = {"main": pd.DataFrame(main_rows), "matched": pd.DataFrame(matched_rows),
         "joint_vs_separate": pd.DataFrame(js_rows), "same_condition": pd.DataFrame(same_rows),
         "seed_aggregation": pd.DataFrame(seed_rows), "raw_ratings": pd.DataFrame(raw_rows)}
    for k, v in T.items():
        v.round(4).to_csv(out / f"results_{k}.csv", index=False)
    f3 = lambda x: "—" if x is None or not np.isfinite(x) else f"{x:.3f}"
    ci = lambda a, b: f"[{a:.3f}, {b:.3f}]"
    md += ["## 1. SPAN and comparators (Table 2 equivalent)", "",
           "| Outcome | Model | AUROC [95% CI] | Gap >= 1.5 SD | SPAN minus model [95% CI] | SPAN better | p (Holm) |",
           "|---|---|---|---|---|---|---|"]
    for _, r in T["main"].iterrows():
        diff = "—" if r.key == "span_joint" else f"{r.span_minus:+.3f} [{r.diff_lo:+.3f}, {r.diff_hi:+.3f}]"
        md.append(f"| {r.outcome} | {r.model} | {r.auroc:.3f} {ci(r.ci_lo, r.ci_hi)} | {f3(r['gap_1.5sd'])} | {diff} | "
                  f"{r.get('span_better', '—') if r.key != 'span_joint' else '—'} | {fp(r.get('p_holm', np.nan))} |")
    md += ["", "Holm across the seven physiological comparators within each outcome; task context unadjusted.", "",
           "## 2. Matched sensor comparison (same architecture, objective, folds, pairs and seeds)", "",
           "| Outcome | Comparison | EEG+EMG | Other | Difference [95% CI] | EEG+EMG better | p (Holm) |",
           "|---|---|---|---|---|---|---|"]
    for _, r in T["matched"].iterrows():
        md.append(f"| {r.outcome} | {r.comparison} | {r.eeg_emg:.3f} | {r.single:.3f} | {r['diff']:+.3f} "
                  f"[{r.diff_lo:+.3f}, {r.diff_hi:+.3f}] | {r.eeg_emg_better} | {fp(r.p_holm)} |")
    if len(T["joint_vs_separate"]):
        md += ["", "## 3. Joint vs separate learning (same EEG+EMG inputs)", "",
               "| Outcome | Joint | Separate | Joint minus separate [95% CI] | Joint better | p |", "|---|---|---|---|---|---|"]
        for _, r in T["joint_vs_separate"].iterrows():
            md.append(f"| {r.outcome} | {r.joint:.3f} | {r.separate:.3f} | {r.joint_minus_separate:+.3f} "
                      f"[{r.diff_lo:+.3f}, {r.diff_hi:+.3f}] | {r.joint_better} | {fp(r.p)} |")
    md += ["", "## 4. Same activity and same EXO condition (repetitions)", "",
           "Task context gives every trial of a cell the same score, so it cannot order these pairs (0.5).", "",
           "| Outcome | Model | AUROC [95% CI] | Participants | Pairs |", "|---|---|---|---|---|"]
    for _, r in T["same_condition"].iterrows():
        md.append(f"| {r.outcome} | {r.model} | {r.auroc:.3f} {ci(r.ci_lo, r.ci_hi)} | {r.participants} | {r.pairs} |")
    if len(T["seed_aggregation"]):
        md += ["", "## 5. Seed aggregation", "",
               "| Outcome | Model | Seeds averaged, then scored (reported) | Each seed scored, then averaged | Per seed |",
               "|---|---|---|---|---|"]
        for _, r in T["seed_aggregation"].iterrows():
            md.append(f"| {r.outcome} | {r.model} | {r.ensemble_then_score:.3f} | {r.score_each_seed_then_average:.3f} | "
                      f"{r.per_seed} |")
    md += ["", "## 6. Secondary: untransformed ratings (within-participant z, repetition trend kept)", "",
           "| Outcome | Model | AUROC | Participants | Pairs |", "|---|---|---|---|---|"]
    for _, r in T["raw_ratings"].iterrows():
        md.append(f"| {r.outcome} | {r.model} | {r.auroc:.3f} | {r.participants} | {r.pairs} |")
    ck = out / "target_check.json"
    if ck.exists():
        md += ["", "## Target check", "", "```", ck.read_text(), "```"]
    text = "\n".join(md)
    (out / "results.md").write_text(text, encoding="utf-8")
    print("\n" + text + f"\n\n-> {out / 'results.md'}")


# ================================================================== driver
def main(argv=None) -> int:
    ap = argparse.ArgumentParser("run_span_vas")
    ap.add_argument("--mental-target", choices=["vas", "paper"], default="vas")
    ap.add_argument("--seeds", default="1337,1338,1339")
    ap.add_argument("--out-dir", default=None, help="default ./span_vas (./span_paper_check with --mental-target paper)")
    ap.add_argument("--ratings", default=None, help="CSV with trial_key, vas, borg if not in the run folders")
    ap.add_argument("--paper-scores", default=None, help="span_joint/scores_joint.csv, for --mental-target paper")
    ap.add_argument("--skip-separate", action="store_true", help="skip the separate-network SPAN (saves ~40%%)")
    ap.add_argument("--mental-run", default="./span_mental")
    ap.add_argument("--mental-cache", default="./mental_features.pkl")
    ap.add_argument("--physical-run", default="./span_physical")
    ap.add_argument("--physical-cache", default="./physical_features.pkl")
    ap.add_argument("--stage2-lr-mult", type=float, default=1.0)
    ap.add_argument("--jobs", type=int, default=0, help="parallel processes (default cores-1)")
    ap.add_argument("--rerun", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, datefmt="%H:%M:%S", format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    out = Path(args.out_dir or ("./span_vas" if args.mental_target == "vas" else "./span_paper_check"))
    out.mkdir(parents=True, exist_ok=True)
    if args.report_only:
        report(out, args.mental_target)
        return 0

    df, Xe, views, vnames, Yp, keys, vas, borg = load_data(args, V9.make_config())
    subj = df["participant"].astype(str).to_numpy()
    rep = df["trial_index"].to_numpy(float)
    post = df["posture"].astype(str).to_numpy()
    cond = condition_of(df, keys)
    from scipy.stats import spearmanr
    # targets and the check that the transform reproduces the paper's Borg target
    y_vas = outcome_from_rating(vas, rep, subj)
    y_borg_rebuilt = outcome_from_rating(borg, rep, subj)
    chk = {"rho_rebuilt_borg_vs_paper_physical": [], "rho_vas_target_vs_paper_mental": [],
           "rho_vas_target_vs_repetition_abs_max": 0.0}
    for s in np.unique(subj):
        m = subj == s
        chk["rho_rebuilt_borg_vs_paper_physical"].append(spearmanr(y_borg_rebuilt[m], Yp["physical"][m]).statistic)
        chk["rho_vas_target_vs_paper_mental"].append(spearmanr(y_vas[m], Yp["mental"][m]).statistic)
        chk["rho_vas_target_vs_repetition_abs_max"] = max(chk["rho_vas_target_vs_repetition_abs_max"],
                                                          abs(np.nan_to_num(spearmanr(y_vas[m], rep[m]).statistic)))
    summary = {k: ({"mean": float(np.nanmean(v)), "min": float(np.nanmin(v))} if isinstance(v, list) else v)
               for k, v in chk.items()}
    summary["note"] = ("rebuilt-Borg vs paper physical target should be ~1 (the same transform); the VAS target "
                       "differs from the paper mental target by the EEG-marker component")
    (out / "target_check.json").write_text(json.dumps(summary, indent=2))
    log.info("target check: %s", json.dumps(summary))
    if summary["rho_rebuilt_borg_vs_paper_physical"]["mean"] < 0.97:
        log.warning("the rebuilt Borg target does not match the paper's physical target closely; the VAS "
                    "target may not be built the same way as yours. Check target_check.json before using results.")
    Y = {"mental": y_vas if args.mental_target == "vas" else Yp["mental"], "physical": Yp["physical"]}
    pd.DataFrame({"trial_key": keys, "participant": subj, "activity": post, "exo": cond, "repetition": rep,
                  "raw_vas": vas, "raw_borg": borg, "y_vas": y_vas, "y_borg": Yp["physical"],
                  "y_paper_mental": Yp["mental"]}).to_csv(out / "targets.csv", index=False)

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    jobs = args.jobs if args.jobs > 0 else max((os.cpu_count() or 2) - 1, 1)
    V = [FX.zscore_within(X, subj) for X in views]
    midx, _, _ = FX.muscle_index(Xe.columns)
    M = FX.muscle_tokens(V[0], midx)
    base = AB.span_settings(Path(args.mental_run))
    base["stage2_lr_mult"] = args.stage2_lr_mult
    tag = {"mental_target": args.mental_target, "skip_separate": args.skip_separate, "n": len(subj), "version": 1}
    log.info("%d trials, %d participants, views %s, mental target %s, seeds %s, jobs %d", len(subj),
             len(np.unique(subj)), [v.shape[1] for v in V], args.mental_target, seeds, jobs)
    fdir = out / "folds"
    fdir.mkdir(exist_ok=True)
    subjects = np.unique(subj)
    todo, done = [], []
    for seed in seeds:
        for s in subjects:
            f = fdir / f"fold_{seed}_{s}.pkl"
            if f.exists() and not args.rerun:
                r = pickle.loads(f.read_bytes())
                if r.get("tag") == tag:
                    done.append(r)
                    continue
            todo.append((seed, str(s)))
    log.info("%d folds saved, %d to run", len(done), len(todo))
    D = {"V": V, "M": M, "Y": Y, "subj": subj, "base": base, "skip_separate": args.skip_separate}
    t0 = time.time()

    def keep(r):
        r["tag"] = tag
        (fdir / f"fold_{r['seed']}_{r['participant']}.pkl").write_bytes(pickle.dumps(r))
        done.append(r)
        n = len(done) - (len(seeds) * len(subjects) - len(todo))
        el = time.time() - t0
        log.info("fold %d/%d (seed %s, %s) | %.0f min elapsed, ~%.0f min left", n, len(todo), r["seed"],
                 r["participant"], el / 60, el / max(n, 1) * (len(todo) - n) / 60)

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

    acc, cnt, byseed = {}, {}, {}
    for r in done:
        te = subj == r["participant"]
        for (m, t), sc in r["scores"].items():
            k = f"score__{m}__{t}"
            acc.setdefault(k, np.zeros(len(subj)))[te] += sc
            cnt.setdefault(k, np.zeros(len(subj)))[te] += 1
            byseed.setdefault(f"{k}__seed{r['seed']}", np.full(len(subj), np.nan))[te] = sc
    base_cols = {"participant": subj, "trial_key": keys, "activity": post, "exo": cond, "repetition": rep,
                 "y_mental": Y["mental"], "y_physical": Y["physical"], "raw_vas": vas, "raw_borg": borg}
    sdf = pd.DataFrame(base_cols)
    for k in sorted(acc):
        sdf[k] = np.where(cnt[k] > 0, acc[k] / np.maximum(cnt[k], 1), np.nan)
    sdf.to_csv(out / "scores_vas.csv", index=False)
    bdf = pd.DataFrame({"participant": subj, "trial_key": keys})
    for k in sorted(byseed):
        bdf[k] = byseed[k]
    bdf.to_csv(out / "scores_by_seed.csv", index=False)
    info = [{"seed": r["seed"], "participant": r["participant"], **i} for r in done for i in r["info"]]
    pd.DataFrame(info).to_csv(out / "valscores.csv", index=False)
    (out / "run_config.json").write_text(json.dumps(
        {**tag, "seeds": seeds, "settings": {k: v for k, v in base.items() if isinstance(v, (int, float, str))}},
        indent=2))
    if args.mental_target == "paper" and args.paper_scores and Path(args.paper_scores).exists():
        pj = pd.read_csv(args.paper_scores)
        if len(pj) == len(sdf) and (pj["trial_key"].astype(str).to_numpy() == keys.astype(str)).all():
            for t in TT:
                c = f"score__span_joint__{t}"
                if c in sdf:
                    r = np.corrcoef(sdf[c], pj[f"score__joint__{t}"])[0, 1]
                    log.info("reproduction check [%s]: r with scores_joint.csv = %.4f", t, r)
    report(out, args.mental_target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
