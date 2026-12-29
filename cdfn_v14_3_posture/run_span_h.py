"""Earlier hierarchical, session-aware SPAN variant (not a pipeline stage).

run_final_model imports pair_type_auroc from it.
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
from typing import Dict

import numpy as np
import pandas as pd

from . import config as V9
from . import ablate_span as AB
from . import run_fusion_x as FX
from . import run_span_joint as SJ
from . import run_span_vas as RV

log = logging.getLogger("run_span_h")
TT = RV.TT
OTHER = {"mental": "physical", "physical": "mental"}
COMP = ["A", "A_o", "B", "C", "E", "D", "B_o", "C_o", "E_o", "D_o"]
VARIANTS = {"spanh": COMP,
            "spanh_no_prior": [c for c in COMP if not c.startswith("A")],
            "spanh_no_borrow": ["A", "B", "C", "E", "D"],
            "spanh_no_exo": [c for c in COMP if c[0] not in "CE"]}
W0 = {"B": 1.0, "C": 1.0, "E": 1.0, "D": 1.0}
LABEL = {"spanh": "SPAN-H (proposed)", "spanh_no_prior": "SPAN-H without population prior",
         "spanh_no_borrow": "SPAN-H without cross-outcome borrowing", "spanh_no_exo": "SPAN-H without EXO input",
         "spanh_prior_only": "Population prior from inferred activity only", "spanh_true_act": "SPAN-H with true activity labels",
         "spanh_s1": "SPAN-H without cross-modal stage", "encoder": "SPAN encoder with activity head (no session levels)",
         **{f"vas:{k}": v for k, v in RV.LABEL.items()}}


# ================================================================== encoder: joint SPAN + activity head
def train_encoder(V_tr, Y_tr, s_tr, a_tr, M_tr, cfg, n_act, w_act):
    """run_span_joint.train_joint (joint_posture) step by step, returning both stages and the split."""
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
    F = {"fit_idx": fit_idx, "val_idx": val_idx,
         "Vt": [torch.tensor(v, dtype=torch.float32) for v in V_tr],
         "Mt": torch.tensor(M_tr, dtype=torch.float32),
         "st": torch.tensor(y_sub, dtype=torch.long),
         "pt": torch.tensor(a_tr, dtype=torch.long),
         "pf": {t: AB._pairs_within(Y_tr[t][fit_idx], s_tr[fit_idx], None) for t in TT},
         "pv": {t: AB._pairs_within(Y_tr[t][val_idx], s_tr[val_idx], None) for t in TT}}
    if any(len(F["pf"][t]) < 20 for t in TT):
        return None
    net = SJ.build_joint([v.shape[1] for v in V_tr], len(sub_ids), n_act, cfg)
    Vt, Mt = F["Vt"], F["Mt"]
    fwd = lambda n, rows, lamb: n([v[rows] for v in Vt], Mt[rows], lamb=lamb)
    fwd_all = lambda n: n([v for v in Vt], Mt, lamb=0.0)
    lamb_fn = lambda ep: cfg["adv_weight"] * (2.0 / (1.0 + np.exp(-10 * ep / cfg["epochs"])) - 1.0)
    b1 = SJ._joint_loop(net, fwd, fwd_all, F, cfg, rng, lamb_fn, w, w_act)
    stage1 = copy.deepcopy(net)
    s2 = int(cfg["seed"]) + FX.STAGE2_OFFSET
    torch.manual_seed(s2)
    rng2 = np.random.default_rng(s2)
    jx = SJ.wrap_joint_x(copy.deepcopy(net), M_tr.shape[1], M_tr.shape[2], cfg)
    start = SJ._val(jx, fwd_all, F, TT)
    lam = cfg["adv_weight"] * (2.0 / (1.0 + np.exp(-10.0)) - 1.0)
    b2 = SJ._joint_loop(jx, fwd, fwd_all, F, cfg, rng2, lambda ep: lam, w, w_act, start=start,
                        start_state=FX._state(jx), lr=cfg["lr"] * cfg.get("stage2_lr_mult", 1.0))
    info = {"stage1_val_mean": b1["mean"], "start_val_mean": start["mean"], "best_val_mean": b2["mean"],
            "accepted": bool(b2["mean"] > start["mean"] + 1e-5)}
    return stage1, jx, fit_idx, val_idx, info


def predict_encoder(net, V, M):
    torch = AB._torch()
    net.eval()
    with torch.no_grad():
        out, _, post = net([torch.tensor(v, dtype=torch.float32) for v in V],
                           torch.tensor(M, dtype=torch.float32), lamb=0.0)
        prob = torch.softmax(post, dim=1).numpy()
    return {t: out[t].numpy() for t in TT}, prob


# ================================================================== session decomposition
def decompose(score, P, exo, subj):
    """B, C, E, D of a score within each participant (soft activity assignment by P)."""
    n = len(score)
    B, C, E, D = (np.zeros(n) for _ in range(4))
    for s in np.unique(subj):
        i = np.where(subj == s)[0]
        z = score[i] - score[i].mean()
        sd = z.std()
        z = z / (sd if sd > 1e-12 else 1.0)
        p = P[i]
        wa = p.sum(0)
        m = (p * z[:, None]).sum(0) / np.where(wa > 1e-9, wa, 1.0)
        b = p @ m
        r = z - b
        c = np.zeros(len(i))
        for x in np.unique(exo[i]):
            k = exo[i] == x
            c[k] = r[k].mean()
        e = r - c
        ee = np.zeros(len(i))
        for x in np.unique(exo[i]):
            k = exo[i] == x
            wk = p[k].sum(0)
            cell = (p[k] * e[k][:, None]).sum(0) / np.where(wk > 1e-9, wk, 1.0)
            ee[k] = p[k] @ cell
        B[i], C[i], E[i], D[i] = b, c, ee, e - ee
    return B, C, E, D


def build_features(scores, P, exo, subj, norms, a_scale):
    """Component matrix per outcome: columns COMP (A scaled by a_scale, fixed from validation)."""
    parts = {t: decompose(scores[t], P, exo, subj) for t in TT}
    X = {}
    for t in TT:
        o = OTHER[t]
        A, A_o = P @ norms[t] / a_scale[t], P @ norms[o] / a_scale[o]
        B, C, E, D = parts[t]
        Bo, Co, Eo, Do = parts[o]
        X[t] = pd.DataFrame({"A": A, "A_o": A_o, "B": B, "C": C, "E": E, "D": D,
                             "B_o": Bo, "C_o": Co, "E_o": Eo, "D_o": Do})
    return X


def fit_combiner(X: pd.DataFrame, y, subj, cols, l2):
    from scipy.optimize import minimize
    pr = AB._pairs_within(y, subj, None)
    w0 = np.array([W0.get(c, 0.0) for c in cols])
    if len(pr) < 10:
        return w0
    Dm = X[cols].to_numpy(float)[pr[:, 0]] - X[cols].to_numpy(float)[pr[:, 1]]

    def f(w):
        m = Dm @ w
        loss = np.mean(np.logaddexp(0.0, -m)) + l2 * np.sum((w - w0) ** 2)
        g = -(Dm * (1.0 / (1.0 + np.exp(np.clip(m, -50, 50))))[:, None]).mean(0) + 2 * l2 * (w - w0)
        return loss, g
    return minimize(f, w0, jac=True, method="L-BFGS-B").x


# ================================================================== one fold
_W: Dict = {}


def _worker_init(D, threads):
    AB._torch().set_num_threads(max(int(threads), 1))
    _W.update(D)


def _fold(seed: int, s: str):
    D = _W
    V, M, Y, subj, act, exo, base = D["V"], D["M"], D["Y"], D["subj"], D["act"], D["exo"], D["base"]
    n_act = D["n_act"]
    cfg = dict(base, seed=int(seed))
    tr_rows, te_rows = np.where(subj != s)[0], np.where(subj == s)[0]
    res = {"seed": seed, "participant": s, "scores": {}, "comps": None, "weights": [], "info": []}
    enc = train_encoder([v[tr_rows] for v in V], {t: Y[t][tr_rows] for t in TT}, subj[tr_rows], act[tr_rows],
                        M[tr_rows], cfg, n_act, D["w_act"])
    if enc is None:
        return res
    stage1, stage2, fit_idx, val_idx, info = enc
    res["info"].append(info)
    fit_rows, val_rows = tr_rows[fit_idx], tr_rows[val_idx]
    # population demand of each activity, from the fit participants only (within-participant centred ratings)
    norms = {}
    for t in TT:
        yc = Y[t][fit_rows] - pd.Series(Y[t][fit_rows]).groupby(subj[fit_rows]).transform("mean").to_numpy()
        norms[t] = np.array([yc[act[fit_rows] == a].mean() if (act[fit_rows] == a).any() else 0.0
                             for a in range(n_act)])
    onehot = np.eye(n_act)
    rows = np.concatenate([val_rows, te_rows])
    nv = len(val_rows)
    for tag, net in (("", stage2), ("_s1", stage1)):
        sc, P = predict_encoder(net, [v[rows] for v in V], M[rows])
        a_scale = {t: max(float(np.std(P[:nv] @ norms[t])), 1e-6) for t in TT}
        for act_mode in (("pred", P), ("true", onehot[act[rows]])) if tag == "" else (("pred", P),):
            name, PP = act_mode
            X = build_features(sc, PP, exo[rows], subj[rows], norms, a_scale)
            for t in TT:
                Xv, Xt = X[t].iloc[:nv], X[t].iloc[nv:]
                variants = VARIANTS if (tag == "" and name == "pred") else {"spanh": COMP}
                for v, cols in variants.items():
                    w = fit_combiner(Xv, Y[t][val_rows], subj[val_rows], cols, D["l2"])
                    key = v + tag if name == "pred" else "spanh_true_act"
                    res["scores"][(key, t)] = Xt[cols].to_numpy(float) @ w
                    res["weights"].append({"variant": key, "target": t, **dict(zip(cols, w))})
                if tag == "" and name == "pred":
                    res["scores"][("spanh_prior_only", t)] = Xt["A"].to_numpy(float)
                    res["scores"][("encoder", t)] = sc[t][nv:]
            if tag == "" and name == "pred":
                comp = pd.concat({t: X[t].iloc[nv:].reset_index(drop=True) for t in TT}, axis=1)
                comp.columns = [f"{a}__{b}" for a, b in comp.columns]
                comp["row"] = te_rows
                for a in range(n_act):
                    comp[f"p_act{a}"] = P[nv:, a]
                res["comps"] = comp
    return res


# ================================================================== evaluation
def pair_type_auroc(sc, y, subj, act, exo):
    thr = RV.MARGIN * float(np.nanstd(y))
    out = {"different activity": {}, "same activity, different EXO": {}, "same activity and EXO": {}}
    for s in np.unique(subj):
        i = np.where(subj == s)[0]
        d = y[i][:, None] - y[i][None, :]
        a, b = np.nonzero(d >= thr)
        same_a = act[i][a] == act[i][b]
        same_e = exo[i][a] == exo[i][b]
        hit = (sc[i][a] > sc[i][b]) + 0.5 * (sc[i][a] == sc[i][b])
        for k, m, mn in (("different activity", ~same_a, 3), ("same activity, different EXO", same_a & ~same_e, 3),
                         ("same activity and EXO", same_a & same_e, 1)):
            if m.sum() >= mn:
                out[k][str(s)] = (float(hit[m].mean()), int(m.sum()))
    return out


def level_agreement(sc, y, subj, act, exo):
    """Spearman between model and ratings at the participant-specific levels (true activity, for evaluation)."""
    from scipy.stats import spearmanr

    def lev(v):
        d = pd.DataFrame({"s": subj, "a": act, "e": exo, "v": RV.z_within(v, subj)})
        pop = d.groupby("a").v.transform("mean")
        pa = d.groupby(["s", "a"]).v.transform("mean")
        pae = d.groupby(["s", "a", "e"]).v.transform("mean")
        blk = d.assign(x=pae - pa).groupby(["s", "e"]).x.transform("mean")
        d = d.assign(fit=pa - pop, blk=blk)
        return d.groupby(["s", "a"]).fit.mean(), d[d.e == d.e.max()].groupby("s").blk.mean() - \
            d[d.e == d.e.min()].groupby("s").blk.mean()
    fy, by = lev(y)
    fm, bm = lev(sc)
    return {"individual activity difficulty (worker x activity units)": spearmanr(fy, fm.loc[fy.index]).statistic,
            "EXO-half shift (worker units)": spearmanr(by, bm.loc[by.index]).statistic}


def report(out: Path, vas_dir: Path | None) -> None:
    f = out / "scores_h.csv"
    if not f.exists():
        log.error("no %s yet", f)
        return
    d = pd.read_csv(f)
    subj = d["participant"].astype(str).to_numpy()
    act, exo = d["activity"].astype(str).to_numpy(), d["exo"].astype(str).to_numpy()
    if vas_dir is not None and (vas_dir / "scores_vas.csv").exists():
        v = pd.read_csv(vas_dir / "scores_vas.csv")
        if (v["trial_key"].astype(str).to_numpy() == d["trial_key"].astype(str).to_numpy()).all():
            v = RV.add_derived(v, subj, act, exo)
            for c in v.columns:
                if c.startswith("score__"):
                    d["score__vas:" + c[len("score__"):]] = v[c].to_numpy()
        else:
            log.warning("%s rows differ from span_h; comparators from run_span_vas skipped", vas_dir)
    else:
        d = RV.add_derived(d, subj, act, exo)       # task context only
        for t in TT:
            d[f"score__vas:task_context__{t}"] = d.pop(f"score__task_context__{t}")
    md = ["# SPAN-H on the survey outcomes", "",
          f"{len(d)} trials, {len(np.unique(subj))} participants; same folds, seeds, pairs and metric as run_span_vas "
          "(Eq. 10, >= 0.6 SD, participants with >= 3 pairs, participant bootstrap; three-seed ensembles).", ""]
    T = {k: [] for k in ("main", "ablation", "pair_types", "levels", "seeds")}
    main_models = ["spanh", "vas:span_joint", "encoder", "vas:span_eeg", "vas:span_emg", "vas:span_avg",
                   "vas:mlp_eeg", "vas:mlp_emg", "vas:mlp_early", "vas:mlp_late", "vas:task_context"]
    abl_models = ["spanh_no_prior", "spanh_no_borrow", "spanh_no_exo", "spanh_s1", "spanh_prior_only", "encoder",
                  "spanh_true_act"]
    bys = pd.read_csv(out / "scores_h_by_seed.csv") if (out / "scores_h_by_seed.csv").exists() else None
    for t in TT:
        y = d[f"y_{t}"].to_numpy(float)
        col = lambda m: f"score__{m}__{t}"
        per = {m: RV.per_subject(d[col(m)].to_numpy(float), y, subj)[0] for m in set(main_models + abl_models)
               if col(m) in d and d[col(m)].notna().any()}
        npairs = RV.per_subject(d[col("spanh")].to_numpy(float), y, subj)[1]
        rows, ps, idx = [], [], []
        for m in main_models:
            if m not in per:
                continue
            lo, hi = RV.boot_ci(per[m].values)
            r = {"outcome": RV.OUTCOME[t], "model": LABEL.get(m, m), "key": m, "auroc": per[m].mean(), "ci_lo": lo,
                 "ci_hi": hi, "gap_1.5sd": RV.per_subject(d[col(m)].to_numpy(float), y, subj, gap=1.5)[0].mean(),
                 "participants": len(per[m]), "pairs": npairs}
            if m != "spanh":
                dm, dlo, dhi, nb, nn, p = RV.compare(per["spanh"], per[m])
                r.update({"spanh_minus": dm, "diff_lo": dlo, "diff_hi": dhi, "spanh_better": f"{nb}/{nn}", "p": p})
                if m != "vas:task_context":
                    idx.append(len(rows))
                    ps.append(p)
            rows.append(r)
        for i, p in zip(idx, RV.holm(ps) if ps else []):
            rows[i]["p_holm"] = p
        for r in rows:
            if r["key"] == "vas:task_context":
                r["p_holm"] = r.get("p")
        T["main"] += rows
        for m in abl_models:
            if m in per:
                dm, dlo, dhi, nb, nn, p = RV.compare(per["spanh"], per[m])
                T["ablation"].append({"outcome": RV.OUTCOME[t], "variant": LABEL[m], "auroc": per[m].mean(),
                                      "spanh_minus": dm, "diff_lo": dlo, "diff_hi": dhi, "spanh_better": f"{nb}/{nn}",
                                      "p": p})
        for m in ["spanh", "vas:span_joint", "encoder", "vas:mlp_late", "vas:task_context"]:
            if col(m) not in d:
                continue
            pt = pair_type_auroc(d[col(m)].to_numpy(float), y, subj, act, exo)
            for k, v in pt.items():
                if v:
                    a = np.array([x[0] for x in v.values()])
                    lo, hi = RV.boot_ci(a)
                    T["pair_types"].append({"outcome": RV.OUTCOME[t], "pairs_of": k, "model": LABEL.get(m, m),
                                            "auroc": a.mean(), "ci_lo": lo, "ci_hi": hi, "participants": len(v),
                                            "pairs": int(sum(x[1] for x in v.values()))})
        for m in ["spanh", "vas:span_joint", "encoder"]:
            if col(m) in d:
                for k, v in level_agreement(d[col(m)].to_numpy(float), y, subj, act, exo).items():
                    T["levels"].append({"outcome": RV.OUTCOME[t], "model": LABEL.get(m, m), "level": k, "spearman": v})
        if bys is not None:
            cs = [c for c in bys.columns if c.startswith(f"score__spanh__{t}__seed")]
            if cs:
                sa = [RV.per_subject(bys[c].to_numpy(float), y, subj)[0].mean() for c in cs]
                T["seeds"].append({"outcome": RV.OUTCOME[t], "ensemble_then_score": per["spanh"].mean(),
                                   "score_each_seed_then_average": float(np.mean(sa)),
                                   "per_seed": ", ".join(f"{a:.3f}" for a in sa)})
    T = {k: pd.DataFrame(v) for k, v in T.items()}
    for k, v in T.items():
        v.round(4).to_csv(out / f"results_h_{k}.csv", index=False)
    ci = lambda a, b: f"[{a:.3f}, {b:.3f}]"
    md += ["## 1. SPAN-H and comparators", "",
           "| Outcome | Model | AUROC [95% CI] | Gap >= 1.5 SD | SPAN-H minus model [95% CI] | SPAN-H better | p (Holm) |",
           "|---|---|---|---|---|---|---|"]
    for _, r in T["main"].iterrows():
        diff = "—" if r.key == "spanh" else f"{r.spanh_minus:+.3f} [{r.diff_lo:+.3f}, {r.diff_hi:+.3f}]"
        md.append(f"| {r.outcome} | {r.model} | {r.auroc:.3f} {ci(r.ci_lo, r.ci_hi)} | {r['gap_1.5sd']:.3f} | {diff} | "
                  f"{'—' if r.key == 'spanh' else r.spanh_better} | {RV.fp(r.get('p_holm', np.nan))} |")
    md += ["", "Holm across the physiological comparators within each outcome; task context unadjusted.", "",
           "## 2. Ablations (SPAN-H minus variant)", "",
           "| Outcome | Variant | AUROC | SPAN-H minus variant [95% CI] | SPAN-H better | p |", "|---|---|---|---|---|---|"]
    for _, r in T["ablation"].iterrows():
        md.append(f"| {r.outcome} | {r.variant} | {r.auroc:.3f} | {r.spanh_minus:+.3f} [{r.diff_lo:+.3f}, {r.diff_hi:+.3f}] | "
                  f"{r.spanh_better} | {RV.fp(r.p)} |")
    md += ["", "## 3. Where the ranking comes from (AUROC by type of pair)", "",
           "| Outcome | Pairs of | Model | AUROC [95% CI] | Participants | Pairs |", "|---|---|---|---|---|---|"]
    for _, r in T["pair_types"].iterrows():
        md.append(f"| {r.outcome} | {r.pairs_of} | {r.model} | {r.auroc:.3f} {ci(r.ci_lo, r.ci_hi)} | {r.participants} | {r.pairs} |")
    md += ["", "## 4. Worker-specific outputs vs the ratings (Spearman, true activity used only for evaluation)", "",
           "| Outcome | Model | Level | Spearman rho |", "|---|---|---|---|"]
    for _, r in T["levels"].iterrows():
        md.append(f"| {r.outcome} | {r.model} | {r.level} | {r.spearman:+.2f} |")
    wf = out / "combiner_weights.csv"
    if wf.exists():
        w = pd.read_csv(wf)
        w = w[w.variant == "spanh"].groupby("target")[COMP].mean()
        md += ["", "## 5. Mean combiner weights (SPAN-H, over folds and seeds; plain SPAN = 1 on B, C, E, D)", "",
               "| Outcome | " + " | ".join(COMP) + " |", "|---|" + "---|" * len(COMP)]
        for t, r in w.iterrows():
            md.append(f"| {RV.OUTCOME[t]} | " + " | ".join(f"{r[c]:+.2f}" for c in COMP) + " |")
    if len(T["seeds"]):
        md += ["", "## 6. Seed aggregation (SPAN-H)", "", "| Outcome | Seeds averaged, then scored | Each seed scored, then averaged | Per seed |",
               "|---|---|---|---|"]
        for _, r in T["seeds"].iterrows():
            md.append(f"| {r.outcome} | {r.ensemble_then_score:.3f} | {r.score_each_seed_then_average:.3f} | {r.per_seed} |")
    text = "\n".join(md)
    (out / "results_h.md").write_text(text, encoding="utf-8")
    print("\n" + text + f"\n\n-> {out / 'results_h.md'}")


# ================================================================== driver
def main(argv=None) -> int:
    ap = argparse.ArgumentParser("run_span_h")
    ap.add_argument("--mental-target", choices=["vas", "paper"], default="vas")
    ap.add_argument("--seeds", default="1337,1338,1339")
    ap.add_argument("--out-dir", default="./span_h")
    ap.add_argument("--vas-dir", default="./span_vas", help="run_span_vas output, for the comparators")
    ap.add_argument("--w-activity", type=float, default=0.3)
    ap.add_argument("--l2", type=float, default=0.02, help="pull of the combiner toward plain SPAN (fixed)")
    ap.add_argument("--ratings", default=None)
    ap.add_argument("--mental-run", default="./span_mental")
    ap.add_argument("--mental-cache", default="./mental_features.pkl")
    ap.add_argument("--physical-run", default="./span_physical")
    ap.add_argument("--physical-cache", default="./physical_features.pkl")
    ap.add_argument("--stage2-lr-mult", type=float, default=1.0)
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

    cfg9 = V9.make_config()
    df, Xe, views, vnames, Yp, keys, vas, borg = RV.load_data(args, cfg9)
    subj = df["participant"].astype(str).to_numpy()
    rep = df["trial_index"].to_numpy(float)
    act_names = sorted(df["posture"].astype(str).unique())
    act = np.array([act_names.index(a) for a in df["posture"].astype(str)], dtype=np.int64)
    exo = RV.condition_of(df, keys)
    Y = {"mental": RV.outcome_from_rating(vas, rep, subj) if args.mental_target == "vas" else Yp["mental"],
         "physical": Yp["physical"]}
    with open(out / "feature_columns.txt", "w", encoding="utf-8") as fh:
        fh.write(f"views: {list(vnames)} sizes {[v.shape[1] for v in views]}\n")
        fh.write("EMG columns:\n" + "\n".join(map(str, getattr(Xe, "columns", []))) + "\n")
    V = [FX.zscore_within(X, subj) for X in views]
    midx, _, _ = FX.muscle_index(Xe.columns)
    M = FX.muscle_tokens(V[0], midx)
    base = AB.span_settings(Path(args.mental_run))
    base["stage2_lr_mult"] = args.stage2_lr_mult
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    jobs = args.jobs if args.jobs > 0 else max((os.cpu_count() or 2) - 1, 1)
    tag = {"mental_target": args.mental_target, "w_act": args.w_activity, "l2": args.l2, "n": len(subj), "version": 1}
    log.info("%d trials, %d participants, %d activities, seeds %s, jobs %d", len(subj), len(np.unique(subj)),
             len(act_names), seeds, jobs)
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
    D = {"V": V, "M": M, "Y": Y, "subj": subj, "act": act, "exo": exo, "base": base, "n_act": len(act_names),
         "w_act": args.w_activity, "l2": args.l2}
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

    acc, cnt, byseed, comps, weights, info = {}, {}, {}, [], [], []
    for r in done:
        te = subj == r["participant"]
        for (m, t), sc in r["scores"].items():
            k = f"score__{m}__{t}"
            acc.setdefault(k, np.zeros(len(subj)))[te] += sc
            cnt.setdefault(k, np.zeros(len(subj)))[te] += 1
            byseed.setdefault(f"{k}__seed{r['seed']}", np.full(len(subj), np.nan))[te] = sc
        if r["comps"] is not None:
            comps.append(r["comps"].assign(seed=r["seed"]))
        weights += [{"seed": r["seed"], "participant": r["participant"], **w} for w in r["weights"]]
        info += [{"seed": r["seed"], "participant": r["participant"], **i} for i in r["info"]]
    sdf = pd.DataFrame({"participant": subj, "trial_key": keys, "activity": df["posture"].astype(str).to_numpy(),
                        "exo": exo, "repetition": rep, "y_mental": Y["mental"], "y_physical": Y["physical"],
                        "raw_vas": vas, "raw_borg": borg})
    for k in sorted(acc):
        sdf[k] = np.where(cnt[k] > 0, acc[k] / np.maximum(cnt[k], 1), np.nan)
    sdf.to_csv(out / "scores_h.csv", index=False)
    bdf = pd.DataFrame({"participant": subj, "trial_key": keys})
    for k in sorted(byseed):
        bdf[k] = byseed[k]
    bdf.to_csv(out / "scores_h_by_seed.csv", index=False)
    if comps:
        c = pd.concat(comps).groupby("row").mean(numeric_only=True).drop(columns="seed")
        c.insert(0, "trial_key", keys[c.index.to_numpy()])
        c.insert(1, "participant", subj[c.index.to_numpy()])
        c.rename(columns={f"p_act{a}": f"p_{n}" for a, n in enumerate(act_names)}).to_csv(out / "components_h.csv", index=False)
    pd.DataFrame(weights).to_csv(out / "combiner_weights.csv", index=False)
    pd.DataFrame(info).to_csv(out / "valscores_h.csv", index=False)
    (out / "run_config.json").write_text(json.dumps(
        {**tag, "seeds": seeds, "activities": act_names,
         "settings": {k: v for k, v in base.items() if isinstance(v, (int, float, str))}}, indent=2))
    report(out, vas_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
