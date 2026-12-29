"""Earlier SPAN evaluation with time-symmetric pairs (not a pipeline stage).

run_fusion_x and run_span_joint import the SPAN builder and statistics helpers from it.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from . import config as V9
from . import ablate_span as AB

log = logging.getLogger("cdfn_v9.run_span_v2")

MARGIN_SD = 0.6
TARGETS = ["mental", "physical"]
SPAN_VARIANTS = ["span", "span_ct", "span_c", "no_adversary", "no_attention",
                 "eeg_one_view", "eeg_only", "emg_only", "pointwise_loss"]
NICE = {"span": "SPAN (corrected)", "span_ct": "SPAN (original, CT pairs)",
        "span_c": "SPAN-C (condition-aware)",
        "no_adversary": "- subject adversary", "no_attention": "- view attention",
        "eeg_one_view": "- EEG multi-view (one view)", "eeg_only": "- EMG (EEG only)",
        "emg_only": "- EEG (EMG only)", "pointwise_loss": "- pairwise loss (squared error)",
        "EMG_only": "EMG only (ridge)", "Head_direct": "EEG only (ridge)",
        "EarlyFusion": "Early fusion", "LateFusion": "Late fusion",
        "Fusion_intermediate": "Intermediate fusion", "Fusion_mvs": "MVS (stacking)",
        "cond_only": "Condition only (no physiology)",
        "cond_rep": "Condition + repetition (no physiology)"}
BASELINES = ["EMG_only", "Head_direct", "EarlyFusion", "LateFusion", "Fusion_intermediate",
             "Fusion_mvs"]


# ================================================================== SPAN with condition input
def _build(n_feats: List[int], n_subjects: int, n_cond: int, cfg: Dict):
    """span.py's network plus an optional condition pathway. With n_cond = 0 it creates the
    same layers in the same order as span.py, so the time-symmetric and counter-temporal
    variants are the original architecture exactly."""
    torch = AB._torch()
    nn = torch.nn

    class GradReverse(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, lamb):
            ctx.lamb = lamb
            return x.view_as(x)

        @staticmethod
        def backward(ctx, g):
            return -ctx.lamb * g, None

    uniform = cfg.get("attention", "learned") == "uniform"

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            d = cfg["embed_dim"]
            self.enc = nn.ModuleList([nn.Linear(n, d) for n in n_feats])
            self.norm = nn.ModuleList([nn.LayerNorm(d) for _ in n_feats])
            self.att_q = nn.Parameter(torch.randn(d) * 0.1)
            self.att_k = nn.Linear(d, d)
            self.drop = nn.Dropout(cfg["dropout"])
            self.head = nn.Sequential(
                nn.Linear(d, cfg["hidden"]), nn.GELU(),
                nn.Dropout(cfg["dropout"]), nn.Linear(cfg["hidden"], 1))
            self.subj = nn.Sequential(
                nn.Linear(d, cfg["hidden"]), nn.GELU(),
                nn.Linear(cfg["hidden"], n_subjects))
            if n_cond:
                # zero-initialised, created last: training starts from plain SPAN and the
                # other layers get exactly the initial weights they get in SPAN
                self.cond_q = nn.Parameter(torch.zeros(n_cond, d))
                self.cond_h = nn.Parameter(torch.zeros(n_cond, d))
            self.n_cond = n_cond

        def forward(self, views, cond=None, lamb=0.0):
            z = [nm(en(v)) for en, nm, v in zip(self.enc, self.norm, views)]
            Z = torch.stack(z, dim=1)                                    # [B, V, d]
            if uniform:
                a = torch.full(Z.shape[:2], 1.0 / Z.shape[1], dtype=Z.dtype)
            else:
                k = self.att_k(Z)                                        # [B, V, d]
                if self.n_cond and cond is not None:
                    q = self.att_q.unsqueeze(0) + cond @ self.cond_q     # [B, d]
                    e = (k * q.unsqueeze(1)).sum(-1)                     # [B, V]
                else:
                    e = k @ self.att_q                                   # exactly span.py
                a = torch.softmax(e / (Z.shape[-1] ** 0.5), dim=1)
            h = self.drop((Z * a.unsqueeze(-1)).sum(1))                  # physiology
            hc = h + cond @ self.cond_h if (self.n_cond and cond is not None) else h
            score = self.head(hc).squeeze(-1)
            sub = self.subj(GradReverse.apply(h, lamb)) if lamb > 0 else None
            return score, sub, a

    return Net()


def _fit_one(V_tr, y_tr, s_tr, ti_tr, C_tr, V_te, C_te, cfg) -> Tuple[np.ndarray, np.ndarray]:
    torch = AB._torch()
    rng = np.random.default_rng(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    uniq = np.unique(s_tr)
    n_val = int(min(cfg["inner_val_subjects"], max(len(uniq) // 5, 1)))
    val_s = set(rng.choice(uniq, size=n_val, replace=False).tolist())
    is_val = np.array([s in val_s for s in s_tr])
    fit_idx, val_idx = np.where(~is_val)[0], np.where(is_val)[0]
    sub_ids = {s: k for k, s in enumerate(np.unique(s_tr[fit_idx]))}
    y_sub = np.array([sub_ids.get(s, 0) for s in s_tr], dtype=np.int64)

    Vt = [torch.tensor(v, dtype=torch.float32) for v in V_tr]
    Ve = [torch.tensor(v, dtype=torch.float32) for v in V_te]
    Ct = torch.tensor(C_tr, dtype=torch.float32) if C_tr is not None else None
    Ce = torch.tensor(C_te, dtype=torch.float32) if C_te is not None else None
    st = torch.tensor(y_sub, dtype=torch.long)
    pointwise = cfg.get("loss", "pairwise") == "pointwise"
    yz = torch.tensor(AB._wz(np.asarray(y_tr, float), s_tr), dtype=torch.float32)

    pf = AB._pairs_within(y_tr[fit_idx], s_tr[fit_idx],
                          ti_tr[fit_idx] if ti_tr is not None else None)
    pv = AB._pairs_within(y_tr[val_idx], s_tr[val_idx],
                          ti_tr[val_idx] if ti_tr is not None else None)
    if len(pf) < 20:
        return np.zeros(len(V_te[0])), np.full((len(V_te[0]), len(V_te)), np.nan)

    model = _build([v.shape[1] for v in V_tr], len(sub_ids),
                   0 if C_tr is None else C_tr.shape[1], cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    ce = torch.nn.CrossEntropyLoss()
    best, best_state, bad = -np.inf, None, 0
    for ep in range(cfg["epochs"]):
        model.train()
        lamb = cfg["adv_weight"] * (2.0 / (1.0 + np.exp(-10 * ep / cfg["epochs"])) - 1.0)
        sel = rng.choice(len(pf), size=int(min(cfg["batch_pairs"], len(pf))), replace=False)
        pi = torch.tensor(fit_idx[pf[sel, 0]], dtype=torch.long)
        pj = torch.tensor(fit_idx[pf[sel, 1]], dtype=torch.long)
        rows = torch.unique(torch.cat([pi, pj]))
        opt.zero_grad()
        score, sub, _ = model([v[rows] for v in Vt], Ct[rows] if Ct is not None else None,
                              lamb=lamb)
        if pointwise:
            loss = torch.mean((score - yz[rows]) ** 2)
        else:
            pos = {int(r): k for k, r in enumerate(rows.tolist())}
            si = score[torch.tensor([pos[int(x)] for x in pi], dtype=torch.long)]
            sj = score[torch.tensor([pos[int(x)] for x in pj], dtype=torch.long)]
            loss = torch.nn.functional.softplus(-(si - sj)).mean()
        if sub is not None:
            loss = loss + ce(sub, st[rows])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if ep % 2 == 0 and len(pv) >= 10:
            model.eval()
            with torch.no_grad():
                sc, _, _ = model([v for v in Vt], Ct, lamb=0.0)
            sc = sc.numpy()
            a, b = sc[val_idx[pv[:, 0]]], sc[val_idx[pv[:, 1]]]
            acc = float((a > b).mean() + 0.5 * (a == b).mean())
            if acc > best + 1e-5:
                best, bad = acc, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= cfg["patience"]:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        out, _, att = model(Ve, Ce, lamb=0.0)
    return out.numpy(), att.numpy()


def span_run(views, y, subj, ti, cfg, C=None) -> Tuple[np.ndarray, np.ndarray]:
    """LOSO, per-participant label-free feature standardisation, as span.run."""
    V = []
    for X in views:
        Z = np.nan_to_num(np.asarray(X, float)).copy()
        for s in np.unique(subj):
            m = subj == s
            Z[m] = (Z[m] - Z[m].mean(0)) / (Z[m].std(0) + 1e-8)
        V.append(np.nan_to_num(Z))
    out = np.zeros(len(y))
    att = np.full((len(y), len(V)), np.nan)
    for s in np.unique(subj):
        te, tr = subj == s, subj != s
        if tr.sum() < 20 or np.nanstd(y[tr]) < 1e-9:
            continue
        o, a = _fit_one([v[tr] for v in V], y[tr], subj[tr],
                        ti[tr] if ti is not None else None,
                        C[tr] if C is not None else None,
                        [v[te] for v in V], C[te] if C is not None else None, cfg)
        out[te], att[te] = o, a
    return out, att


# ================================================================== metrics
def pair_sets(y, subj, ti, post, exo):
    thr = MARGIN_SD * float(np.nanstd(y))
    kinds = {k: {} for k in ("all", "same_rep", "within_cond", "ct")}
    for s in np.unique(subj):
        m = np.where(subj == s)[0]
        L = {k: [] for k in kinds}
        for a in m:
            for b in m:
                if y[a] - y[b] < thr:
                    continue
                L["all"].append((a, b))
                if ti[a] == ti[b]:
                    L["same_rep"].append((a, b))
                if post[a] == post[b] and exo[a] == exo[b]:
                    L["within_cond"].append((a, b))
                if ti[a] < ti[b]:
                    L["ct"].append((a, b))
        for k in kinds:
            kinds[k][s] = L[k]
    return kinds


def per_subject(sc, PR, min_pairs=3) -> Dict[str, float]:
    out = {}
    for s, L in PR.items():
        if len(L) < min_pairs:
            continue
        h = [1.0 if sc[a] > sc[b] else (0.5 if sc[a] == sc[b] else 0.0) for a, b in L]
        out[str(s)] = float(np.mean(h))
    return out


def rep_trend(sc, subj, ti) -> float:
    from scipy.stats import spearmanr
    r = [spearmanr(ti[subj == s], sc[subj == s]).statistic for s in np.unique(subj)]
    return float(np.nanmean(r))


def rho_bar(sc, y, subj) -> float:
    from scipy.stats import spearmanr
    return float(np.nanmean([spearmanr(sc[subj == s], y[subj == s]).statistic
                             for s in np.unique(subj)]))


def boot_mean_ci(v, n=10000, seed=0):
    v = np.asarray(v, float)
    b = v[np.random.default_rng(seed).integers(0, len(v), (n, len(v)))].mean(1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def paired(a: Dict[str, float], b: Dict[str, float]) -> Dict:
    from scipy.stats import wilcoxon
    ss = sorted(set(a) & set(b))
    d = np.array([a[s] - b[s] for s in ss])
    lo, hi = boot_mean_ci(d)
    try:
        p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    except Exception:
        p = 1.0
    return {"delta": float(d.mean()), "ci_lo": lo, "ci_hi": hi,
            "n_better": int((d > 0).sum()), "n_worse": int((d < 0).sum()),
            "n_subjects": len(d), "p_wilcoxon": p}


# ================================================================== conditions
def condition_matrix(df: pd.DataFrame) -> Tuple[np.ndarray, List[str]]:
    post = pd.get_dummies(df["posture"].astype(str)).astype(float)
    cols = [f"posture={c}" for c in post.columns]
    X = post.to_numpy()
    if "exo" in df.columns and df["exo"].nunique() > 1:
        X = np.column_stack([X, df["exo"].to_numpy(float)])
        cols.append("exo")
    return X, cols


def ridge_loso(X, y, subj):
    from sklearn.linear_model import RidgeCV
    out = np.zeros(len(y))
    for s in np.unique(subj):
        te = subj == s
        out[te] = RidgeCV(alphas=[0.1, 1.0, 10.0, 100.0]).fit(X[~te], y[~te]).predict(X[te])
    return out


# ================================================================== per target
def run_target(t: str, args, cfg9: Dict, seeds: List[int], variants: List[str], out: Path):
    run_dir, cache = Path(getattr(args, f"{t}_run")), Path(getattr(args, f"{t}_cache"))
    df, Xe, frames, ts = AB.load_target(t, run_dir, cache)
    views, vnames = AB.view_list(Xe, frames, cfg9)
    base = AB.span_settings(run_dir)
    subj = df["participant"].astype(str).to_numpy()
    ti = df["trial_index"].to_numpy(float)
    post = df["posture"].astype(str).to_numpy()
    exo = df["exo"].to_numpy() if "exo" in df.columns else np.zeros(len(df))
    y = ts["y_true"].to_numpy(float)
    C, ccols = condition_matrix(df)
    PR = pair_sets(y, subj, ti, post, exo)
    td = out / t
    td.mkdir(parents=True, exist_ok=True)
    log.info("[%s] %d trials, %d participants, %d views, condition columns %s", t, len(y),
             len(np.unique(subj)), len(views), ccols)
    log.info("[%s] pairs: all %d | same repetition %d | within condition %d | CT %d", t,
             *[sum(len(v) for v in PR[k].values()) for k in ("all", "same_rep", "within_cond", "ct")])

    scores: Dict[str, np.ndarray] = {}
    for m in BASELINES:
        col = f"score__{m}"
        if col in ts.columns:
            scores[m] = ts[col].to_numpy(float)
    scores["cond_only"] = ridge_loso(C, y, subj)
    scores["cond_rep"] = ridge_loso(np.column_stack([C, ti]), y, subj)

    seed_rows, att_rows = [], []
    for var in variants:
        t0 = time.time()
        vv, vn = AB.variant_views(views, vnames, var)
        c = AB.variant_cfg(base, var)
        tpass = ti if var == "span_ct" else None          # only span_ct keeps the old rule
        Cpass = C if var == "span_c" else None
        outs, atts = [], []
        for s in seeds:
            o, a = span_run(vv, y, subj, tpass, dict(c, seed=int(s)), C=Cpass)
            outs.append(o)
            atts.append(a)
            seed_rows.append({"target": t, "variant": var, "seed": s,
                              "wp_auroc": float(np.mean(list(per_subject(o, PR["all"]).values())))})
        scores[var] = np.mean(np.column_stack(outs), axis=1)
        if var in ("span", "span_c"):
            A = np.nanmean(np.stack(atts), 0)
            for k, nm in enumerate(vn):
                att_rows.append({"target": t, "variant": var, "view": nm,
                                 "mean_attention": float(np.nanmean(A[:, k]))})
        log.info("[%s] %-15s wp-AUROC %.4f  (%.0f s)", t, var,
                 np.mean(list(per_subject(scores[var], PR["all"]).values())), time.time() - t0)

    # sanity: span_ct should reproduce the published SPAN scores
    sanity = None
    if "span_ct" in scores and "score__SPAN" in ts.columns:
        sanity = float(np.corrcoef(scores["span_ct"], ts["score__SPAN"].to_numpy(float))[0, 1])
        (log.info if sanity > 0.98 else log.warning)(
            "[%s] span_ct vs published SPAN scores: r = %.3f", t, sanity)

    # ---- per-subject metrics and the model table
    per = {k: {m: per_subject(sc, PR[k]) for m, sc in scores.items()} for k in PR}
    rows = []
    for m, sc in scores.items():
        v = np.array(list(per["all"][m].values()))
        lo, hi = boot_mean_ci(v)
        rows.append({"target": t, "model": m, "label": NICE.get(m, m),
                     "wp_auroc": v.mean(), "wp_ci_lo": lo, "wp_ci_hi": hi,
                     "median_subject": float(np.median(v)), "worst_subject": float(v.min()),
                     "best_subject": float(v.max()), "n_above_0.5": int((v > .5).sum()),
                     "same_rep_auroc": np.mean(list(per["same_rep"][m].values())),
                     "within_cond_auroc": np.mean(list(per["within_cond"][m].values())),
                     "ct_auroc_legacy": np.mean(list(per["ct"][m].values())),
                     "rho_bar": rho_bar(sc, y, subj), "repetition_trend": rep_trend(sc, subj, ti)})
    table = pd.DataFrame(rows)

    # ---- comparisons (Holm within each family)
    def family(pairs_, name):
        r = []
        for a, b in pairs_:
            if a in scores and b in scores:
                for k in ("all", "within_cond"):
                    r.append({"target": t, "family": name, "metric": k,
                              "comparison": f"{NICE.get(a, a)} - {NICE.get(b, b)}",
                              **paired(per[k][a], per[k][b])})
        f = pd.DataFrame(r)
        if len(f):
            for k in f.metric.unique():
                mk = f.metric == k
                f.loc[mk, "p_holm"] = AB.holm(f.loc[mk, "p_wilcoxon"].tolist())
        return f
    best_uni = max([m for m in ("EMG_only", "Head_direct") if m in scores],
                   key=lambda m: np.mean(list(per["all"][m].values())), default=None)
    main_pairs = [("span", "Fusion_mvs"), ("span", best_uni), ("span", "cond_only"),
                  ("span_c", "cond_only"), ("span_c", "Fusion_mvs"), ("span_c", "span"),
                  ("span", "span_ct")]
    abl_pairs = [("span", v) for v in ("no_adversary", "no_attention", "eeg_one_view",
                                       "eeg_only", "emg_only", "pointwise_loss")]
    comps = pd.concat([family(main_pairs, "main"), family(abl_pairs, "ablation")],
                      ignore_index=True)

    sdf = pd.DataFrame({"participant": subj, "trial_index": ti, "posture": post, "exo": exo,
                        "y_true": y, **{f"score__{k}": v for k, v in scores.items()}})
    sdf.to_csv(td / "scores_v2.csv", index=False)
    pd.DataFrame(per["all"]).to_csv(td / "per_subject_wp_auroc.csv")
    return table, comps, pd.DataFrame(seed_rows), pd.DataFrame(att_rows), sanity


# ================================================================== driver
def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser("cdfn_v9.run_span_v2")
    ap.add_argument("--targets", default="mental,physical")
    ap.add_argument("--variants", default=",".join(SPAN_VARIANTS))
    ap.add_argument("--seeds", default="1337,1338,1339")
    ap.add_argument("--out-dir", default="./span_v2")
    ap.add_argument("--mental-run", default="./span_mental")
    ap.add_argument("--mental-cache", default="./mental_features.pkl")
    ap.add_argument("--physical-run", default="./span_physical")
    ap.add_argument("--physical-cache", default="./physical_features.pkl")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    targets = [x.strip() for x in args.targets.split(",") if x.strip()]
    variants = [x.strip() for x in args.variants.split(",") if x.strip()]
    bad = [x for x in targets if x not in TARGETS] + [x for x in variants if x not in SPAN_VARIANTS]
    if bad:
        log.error("unknown target/variant: %s", bad)
        return 2
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if args.threads:
        AB._torch().set_num_threads(args.threads)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg9 = V9.make_config()

    T, Cm, Sd, At, San = [], [], [], [], {}
    for t in targets:
        tab, comp, sd, at, san = run_target(t, args, cfg9, seeds, variants, out)
        T.append(tab); Cm.append(comp); Sd.append(sd); At.append(at); San[t] = san
        pd.concat(T).round(4).to_csv(out / "model_table_v2.csv", index=False)
        pd.concat(Cm).round(4).to_csv(out / "comparisons_v2.csv", index=False)
        pd.concat(Sd).round(4).to_csv(out / "seed_scores_v2.csv", index=False)
        pd.concat(At).round(4).to_csv(out / "attention_v2.csv", index=False)
    (out / "run_config_v2.json").write_text(json.dumps(
        {"targets": targets, "variants": variants, "seeds": seeds, "margin_sd": MARGIN_SD,
         "primary_metric": "order-free within-participant pairwise AUROC",
         "sanity_span_ct_vs_published": San}, indent=2))

    tab, comp = pd.concat(T).round(4), pd.concat(Cm).round(4)
    pd.set_option("display.width", 200)
    print("\n" + "=" * 110)
    print("CORRECTED SPAN — primary metric: order-free within-participant pairwise AUROC (wp-AUROC)")
    print("=" * 110)
    cols = ["target", "label", "wp_auroc", "wp_ci_lo", "wp_ci_hi", "same_rep_auroc",
            "within_cond_auroc", "ct_auroc_legacy", "rho_bar", "repetition_trend"]
    print(tab[cols].to_string(index=False))
    print("\nPaired comparisons (wp-AUROC = all pairs; within_cond = same posture and exo):")
    print(comp[["target", "family", "metric", "comparison", "delta", "ci_lo", "ci_hi",
                "n_better", "p_holm"]].to_string(index=False))
    sd = pd.concat(Sd)
    if len(sd):
        print("\nSeed-to-seed variation (wp-AUROC of each single seed):")
        print(sd.groupby(["target", "variant"])["wp_auroc"].agg(["mean", "std", "min", "max"])
              .round(4).to_string())
    print(f"\nsanity (span_ct vs published SPAN, should be ~1.0): {San}")
    print(f"-> {out}")
    print("=" * 110)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
