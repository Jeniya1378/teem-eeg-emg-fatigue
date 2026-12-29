"""Earlier Table 2 builder (not a pipeline stage).

run_baselines_plain imports prepare (trial table, targets, task context and folds) from it.
"""
from __future__ import annotations

import argparse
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
from . import run_span_vas as RV
from . import run_channel_fusion as RCF

log = logging.getLogger("run_paper_table")
OUT = ["VAS", "Borg"]
RAW = ["tryon_cnn", "frfnet"]
TREE = ["mehmood_dt"]
# (key, label, fusion level, block); key = column in scores_channel.csv / scores_published.csv or derived
ROWS = [
    ("eeg", "EEG only", "—", "Single modality and fusion level (same network, context and fatigue memory)"),
    ("emg", "EMG only", "—", None),
    ("early", "Early fusion", "Feature", None),
    ("late", "Late fusion", "Decision", None),
    ("tryon_cnn", "(Tryon and Trejos 2021)", "Input", "Published EEG–EMG fusion models (retrained, same context)"),
    ("frfnet", "(Cao et al. 2026)", "Intermediate", None),
    ("mehmood_dt", "(Mehmood et al. 2023)", "Feature", None),
    ("prev_fusion", "SPAN (with context and fatigue memory)", "Intermediate", "Earlier model"),
    ("xgb_ctx", "Gradient-boosted ranker (XGBoost)", "Feature", "General-purpose learner (signals + context)"),
    ("ctx_logged", "Task context (no signals)", "—", "Reference without physiological signals"),
    ("fusion", "Proposed: channel fusion + fatigue memory", "Intermediate", "Proposed"),
]
PRIMARY = "fusion"
CONTEXT_REF = "ctx_logged"


# ================================================================== data
def prepare(args, jobs):
    cfg9 = V9.make_config()
    df, Xe, views, vnames, Yp, keys, vas, borg = RV.load_data(args, cfg9)
    s = df["participant"].astype(str).to_numpy()
    act_names = sorted(df["posture"].astype(str).unique())
    act = np.array([act_names.index(a) for a in df["posture"].astype(str)], dtype=np.int64)
    exo01 = (RV.condition_of(df, keys) == "with").astype(float)
    o = pd.read_csv(args.order_csv)
    name_of = lambda q: Path(str(q).replace("\\", "/")).name
    tmap = dict(zip(o["trial_key"].map(name_of), [RCF.scalar_time(v) for v in o["start_time"]]))
    tsec = np.array([np.nan if tmap.get(name_of(k)) is None else tmap[name_of(k)] for k in keys], float)
    if np.isnan(tsec).any():
        raise SystemExit(f"{int(np.isnan(tsec).sum())} trials have no start time in {args.order_csv}")
    tmin = (tsec - pd.Series(tsec).groupby(s).transform("min").to_numpy()) / 60.0
    if pd.Series(tmin).groupby(s).max().median() / 60.0 > 200:
        tmin = tmin / 1000.0
    order = [np.where(s == p)[0][np.argsort(tmin[s == p], kind="stable")] for p in np.unique(s)]
    rep = np.zeros(len(s))
    for idx in order:
        rep[idx] = RCF.run_position(idx, act, exo01)
    C = RCF.context_matrix(np.eye(int(act.max()) + 1)[act], exo01, rep, tmin, order).astype(np.float32)
    emg_raw, eeg_raw, *_ = RCF.channel_features(df, keys, Path(args.windows_root),
                                                Path(args.channel_dir) / "channel_features.npz", jobs)
    X = np.c_[RCF.z_tokens(emg_raw, s).reshape(len(s), -1), RCF.z_tokens(eeg_raw, s).reshape(len(s), -1)]
    return {"cfg9": cfg9, "keys": np.asarray(keys).astype(str), "s": s, "C": C, "X": X,
            "Y": {"VAS": RV.z_within(vas, s), "Borg": RV.z_within(borg, s)}}


def ls_fit(C, y, rows):
    return np.linalg.lstsq(np.c_[C[rows], np.ones(len(rows))], y[rows], rcond=None)[0]


def ls_pred(C, w, rows):
    return np.c_[C[rows], np.ones(len(rows))] @ w


# ================================================================== Mehmood et al. (2023) + context
def fit_tree_ctx(X, C, y, s, tr, te, seed):
    from sklearn.tree import DecisionTreeRegressor
    BL = _bl()
    fit, val, _ = BL.inner_split(s[tr], seed)
    fit, val = tr[fit], tr[val]
    pv = AB._pairs_within(y[val], s[val], None)
    grid = [None] + [dict(max_depth=d, min_samples_leaf=l) for d in (3, 5, 8, 12) for l in (5, 20)]
    w = ls_fit(C, y, fit)
    r = y[fit] - ls_pred(C, w, fit)
    best, bg = -np.inf, None
    for g in grid:
        sc = ls_pred(C, w, val) + (0.0 if g is None else
                                   DecisionTreeRegressor(random_state=seed, **g).fit(X[fit], r).predict(X[val]))
        acc = BL.pair_acc(sc, pv)
        if acc > best + 1e-9:
            best, bg = acc, g
    w = ls_fit(C, y, tr)
    out = ls_pred(C, w, te)
    if bg is not None:
        out = out + DecisionTreeRegressor(random_state=seed, **bg).fit(X[tr], y[tr] - ls_pred(C, w, tr)).predict(X[te])
    return out, best, bg is not None


def _bl():
    from . import run_baselines_lit as BL
    return BL


# ================================================================== raw-signal models + context
def train_raw_ctx(kind, D, S, C, tr, te, y, subj, seed, device):
    """run_baselines_lit.train_raw_model with the context path added (see module docstring)."""
    import torch
    BL = _bl()
    nn, Fn = torch.nn, torch.nn.functional
    rc = BL.RAW_CFG
    c = rc["tryon" if kind == "tryon_cnn" else "frfnet"]
    fit, val, rng = BL.inner_split(subj[tr], seed)
    fit, val = tr[fit], tr[val]
    pf = AB._pairs_within(y[fit], subj[fit], None)
    pv = AB._pairs_within(y[val], subj[val], None)
    torch.manual_seed(seed)
    body = BL.make_tryon(S[0].shape[1], c["size"], c["dropout"]) if kind == "tryon_cnn" else BL.make_frfnet(D.Ce, D.Cm, c)

    class WithContext(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = body
            self.ctx = nn.Linear(C.shape[1], 1)
            self.gamma = nn.Parameter(torch.zeros(1))
    net = WithContext().to(device)
    w = ls_fit(C, y, fit)
    with torch.no_grad():
        net.ctx.weight.copy_(torch.tensor(w[:-1][None, :], dtype=torch.float32))
        net.ctx.bias.copy_(torch.tensor(w[-1:], dtype=torch.float32))
    opt = torch.optim.AdamW(net.parameters(), lr=c["lr"], weight_decay=rc["weight_decay"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=c["steps"]) if kind == "frfnet" else None
    t2 = lambda x: torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(device)
    Ct = t2(C)

    def batch(trials, train):
        if kind == "tryon_cnn":
            return (t2(np.stack([S[t][int(rng.integers(0, len(S[t])))] for t in trials])),)
        E, M = D.crops(trials, rng, c["crop_sec"])
        if train:
            E, M = BL.time_mask(E, rng), BL.time_mask(M, rng)
        return t2(np.swapaxes(E, 1, 2)), t2(np.swapaxes(M, 1, 2))

    def scores(trials, max_w=None):
        net.eval()
        items = []
        for i, t in enumerate(trials):
            nw = len(S[t]) if kind == "tryon_cnn" else len(D.E[t])
            ws = range(nw) if not max_w or nw <= max_w else np.unique(np.linspace(0, nw - 1, max_w).round().astype(int))
            items += [(i, wi) for wi in ws]
        tot, cnt = np.zeros(len(trials)), np.zeros(len(trials))
        with torch.no_grad():
            for a in range(0, len(items), rc["chunk"]):
                part = items[a:a + rc["chunk"]]
                if kind == "tryon_cnn":
                    o = net.net(t2(np.stack([S[trials[i]][wi] for i, wi in part])))
                else:
                    o = net.net(t2(np.swapaxes(np.stack([D.E[trials[i]][wi] for i, wi in part]), 1, 2)),
                                t2(np.swapaxes(np.stack([D.M[trials[i]][wi] for i, wi in part]), 1, 2)))
                for (i, _), v in zip(part, o["score"].cpu().numpy()):
                    tot[i] += v
                    cnt[i] += 1
            phys = tot / np.maximum(cnt, 1)
            ctx = net.ctx(Ct[torch.as_tensor(np.asarray(trials), dtype=torch.long, device=device)]).squeeze(-1).cpu().numpy()
            return ctx + float(net.gamma.item()) * phys

    if len(pf) < 20:
        return ls_pred(C, ls_fit(C, y, tr), te), np.nan, False
    best = BL.pair_acc(scores(val, rc["val_windows"]), pv) if len(pv) >= 10 else -np.inf
    state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    bad, moved = 0, False
    for step in range(c["steps"]):
        net.train()
        sel = rng.choice(len(pf), size=int(min(rc["batch_pairs"], len(pf))), replace=False)
        rows = np.unique(np.concatenate([pf[sel, 0], pf[sel, 1]]))
        pos = {int(r): k for k, r in enumerate(rows)}
        ii = torch.tensor([pos[int(a)] for a in pf[sel, 0]], device=device)
        jj = torch.tensor([pos[int(b)] for b in pf[sel, 1]], device=device)
        opt.zero_grad()
        o = net.net(*batch(fit[rows], True))
        sc = net.ctx(Ct[torch.as_tensor(fit[rows], dtype=torch.long, device=device)]).squeeze(-1) + net.gamma * o["score"]
        loss = Fn.softplus(-(sc[ii] - sc[jj])).mean()
        if kind == "frfnet":                                   # FRFNet's auxiliary terms, unchanged
            for u, cf in (("uE", "cE"), ("uM", "cM")):
                du = o[u][ii] - o[u][jj]
                loss = loss + c["lam_u"] * Fn.softplus(-du).mean()
                ok = (du.detach() > 0).float()
                conf = 0.5 * (o[cf][ii] + o[cf][jj]).clamp(1e-4, 1 - 1e-4)
                loss = loss + c["lam_q"] * Fn.binary_cross_entropy(conf, ok)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if sch is not None:
            sch.step()
        if (step + 1) % rc["eval_every"] == 0 and len(pv) >= 10:
            acc = BL.pair_acc(scores(val, rc["val_windows"]), pv)
            if acc > best + 1e-5:
                best, bad, moved = acc, 0, True
                state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= rc["patience"]:
                    break
    net.load_state_dict(state)
    return scores(list(te)), float(best), moved


_RW: Dict = {}


def _rinit(raw_file, spec_file, keys, C, Y, subj, threads, raw_steps=0):
    import torch
    torch.set_num_threads(max(int(threads), 1))
    if raw_steps > 0:                                  # quick test runs only
        BL = _bl()
        BL.RAW_CFG["tryon"]["steps"] = BL.RAW_CFG["frfnet"]["steps"] = int(raw_steps)
    blob = pickle.load(open(raw_file, "rb"))
    _RW.update(D=FX.RawData(blob, keys), C=C, Y=Y, subj=subj, S=None)
    if spec_file:
        sc = pickle.load(open(spec_file, "rb"))
        _RW["S"] = [sc["data"][k].astype(np.float32) for k in keys]
    del blob


def _rtask(m, rating, seed, p, device):
    subj, y = _RW["subj"], _RW["Y"][rating]
    te, tr = np.where(subj == p)[0], np.where(subj != p)[0]
    t1 = time.time()
    sc, bv, moved = train_raw_ctx(m, _RW["D"], _RW["S"], _RW["C"], tr, te, y, subj, int(seed), device)
    return pd.DataFrame({"model": m, "rating": rating, "seed": seed, "participant": p, "row": te, "score": sc,
                         "inner_val": bv, "signals_used": moved}), time.time() - t1


def run_published(P, models, seeds, raw_seeds, args, out, device):
    part = out / "partial_published.csv"
    done = pd.read_csv(part) if part.exists() else pd.DataFrame()
    dk = set(zip(done["model"], done["rating"], done["seed"], done["participant"].astype(str))) if len(done) else set()
    s, X, C, Y = P["s"], P["X"], P["C"], P["Y"]

    def keep(df):
        df.to_csv(part, mode="a", header=not part.exists(), index=False)

    # decision tree (fast)
    for m in [x for x in models if x in TREE]:
        todo = [(r, sd, p) for r in OUT for sd in seeds for p in np.unique(s) if (m, r, sd, str(p)) not in dk]
        log.info("%s: %d folds to run", m, len(todo))
        for r, sd, p in todo:
            te, tr = np.where(s == p)[0], np.where(s != p)[0]
            sc, bv, used = fit_tree_ctx(X, C, Y[r], s, tr, te, int(sd))
            keep(pd.DataFrame({"model": m, "rating": r, "seed": sd, "participant": p, "row": te, "score": sc,
                               "inner_val": bv, "signals_used": used}))
    rm = [x for x in models if x in RAW]
    if not rm:
        return
    BL = _bl()
    raw_dir = Path(args.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    blob = FX.build_raw(list(P["keys"]), argparse.Namespace(manifest=args.manifest, emg_decim=args.emg_decim,
                                                            no_cache=False), P["cfg9"], raw_dir)
    raw_file = raw_dir / f"raw_signals_emgdec{blob['emg_decim']}.pkl"
    have = np.array([k in blob["data"] for k in P["keys"]])
    if not have.all():
        log.warning("%d trials have no raw signal: they get the context score", int((~have).sum()))
    idx = np.where(have)[0]
    keys = P["keys"][have]
    spec_file = ""
    if "tryon_cnn" in rm:
        sdir = Path(args.spec_dir)
        sdir.mkdir(parents=True, exist_ok=True)
        BL.spectrogram_cache(blob, list(keys), sdir, BL.RAW_CFG["tryon"]["size"], dict(zip(keys, s[have])))
        spec_file = str(sdir / f"spectrograms_{BL.RAW_CFG['tryon']['size']}_dec{blob['emg_decim']}.pkl")
    del blob
    Yh = {r: Y[r][have] for r in OUT}
    sh = s[have]
    todo = [(m, r, sd, str(p)) for m in rm for r in OUT for sd in raw_seeds for p in np.unique(sh)
            if (m, r, sd, str(p)) not in dk]
    log.info("raw-signal models %s on %s: %d folds to run", rm, device, len(todo))
    t0, k = time.time(), 0

    def keep_raw(res):
        nonlocal k
        r, sec = res
        r["row"] = idx[r["row"].to_numpy()]
        keep(r)
        k += 1
        el = (time.time() - t0) / 60
        log.info("%-9s %s seed %s %s: inner-val %.3f (%.0f s) | %d/%d, %.0f min, ~%.0f min left", r["model"].iloc[0],
                 r["rating"].iloc[0], r["seed"].iloc[0], r["participant"].iloc[0], r["inner_val"].iloc[0], sec, k,
                 len(todo), el, el / k * (len(todo) - k))
    if not todo:
        return
    if args.raw_jobs <= 1:
        _rinit(raw_file, spec_file, keys, P["C"][have], Yh, sh, args.threads or (os.cpu_count() or 1), args.raw_steps)
        for x in todo:
            keep_raw(_rtask(*x, device))
    else:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor, as_completed
        thr = args.threads or max((os.cpu_count() or 2) // args.raw_jobs, 1)
        with ProcessPoolExecutor(max_workers=args.raw_jobs, mp_context=mp.get_context("spawn"), initializer=_rinit,
                                 initargs=(raw_file, spec_file, keys, P["C"][have], Yh, sh, thr, args.raw_steps)) as ex:
            for fu in as_completed([ex.submit(_rtask, *x, device) for x in todo]):
                keep_raw(fu.result())


def assemble_published(P, out):
    part = out / "partial_published.csv"
    sdf = pd.DataFrame({"participant": P["s"], "trial_key": P["keys"]})
    if not part.exists():
        return sdf
    D = pd.read_csv(part)
    for (m, r), g in D.groupby(["model", "rating"]):
        v = g.groupby("row").score.mean()
        col = np.full(len(sdf), np.nan)
        col[v.index.to_numpy(int)] = v.to_numpy()
        if np.isnan(col).any():                     # trials without raw signal: context score
            miss = np.where(np.isnan(col))[0]
            for p in np.unique(P["s"][miss]):
                tr = np.where(P["s"] != p)[0]
                mm = miss[P["s"][miss] == p]
                col[mm] = ls_pred(P["C"], ls_fit(P["C"], P["Y"][r], tr), mm)
        sdf[f"score__{m}__{r}"] = col
    used = D.groupby("model").signals_used.mean()
    sdf.to_csv(out / "scores_published.csv", index=False)
    used.to_csv(out / "published_signals_used.csv")
    return sdf


# ================================================================== table
def build_table(P, out, channel_dir):
    from scipy.stats import wilcoxon
    f = Path(channel_dir) / "scores_channel.csv"
    if not f.exists():
        raise SystemExit(f"{f} not found: run run_channel_fusion first (or give --channel-dir)")
    d = pd.read_csv(f)
    if not (d["trial_key"].astype(str).to_numpy() == P["keys"]).all():
        raise SystemExit(f"{f} has a different trial order")
    s = d["participant"].astype(str).to_numpy()
    pub = pd.read_csv(out / "scores_published.csv") if (out / "scores_published.csv").exists() else None
    for r in OUT:
        if f"score__eeg__{r}" in d and f"score__emg__{r}" in d:
            d[f"score__late__{r}"] = (RV.z_within(d[f"score__eeg__{r}"], s) + RV.z_within(d[f"score__emg__{r}"], s)) / 2
        if pub is not None:
            for m in RAW + TREE:
                if f"score__{m}__{r}" in pub:
                    d[f"score__{m}__{r}"] = pub[f"score__{m}__{r}"].to_numpy()
    recs = []
    for r in OUT:
        y = d[f"y_{r}"].to_numpy(float)
        per, gap = {}, {}
        for key, *_ in ROWS:
            c = f"score__{key}__{r}"
            if c in d and d[c].notna().all():
                per[key] = RV.per_subject(d[c].to_numpy(float), y, s)[0]
                gap[key] = RV.per_subject(d[c].to_numpy(float), y, s, gap=1.5)[0].mean()
        rows, phys_p = [], []
        for key, label, level, block in ROWS:
            if key not in per:
                rows.append({"rating": r, "key": key, "model": label, "level": level, "block": block, "auroc": np.nan})
                continue
            lo, hi = RV.boot_ci(per[key].values)
            rec = {"rating": r, "key": key, "model": label, "level": level, "block": block, "auroc": per[key].mean(),
                   "lo": lo, "hi": hi, "gap15": gap[key]}
            if key != PRIMARY and PRIMARY in per:
                dm, dlo, dhi, nb, nn, p = RV.compare(per[PRIMARY], per[key])
                rec.update({"diff": dm, "diff_lo": dlo, "diff_hi": dhi, "better": nb, "n": nn, "p_raw": p})
                if key != CONTEXT_REF:
                    phys_p.append((len(rows), p))
                else:
                    rec["p"] = p
            rows.append(rec)
        for (i, _), a in zip(phys_p, RV.holm([p for _, p in phys_p]) if phys_p else []):
            rows[i]["p"] = a
        recs += rows
    T = pd.DataFrame(recs)
    T.to_csv(out / "table2.csv", index=False)
    f3 = lambda x: "—" if x is None or not np.isfinite(x) else f"{x:.3f}"
    md = ["# Table 2. Fatigue ranking: proposed model, single modality, fusion level, published models and task context",
          "", "| Model | Fusion level | VAS AUROC [95% CI] | VAS gap ≥ 1.5 SD | VAS p vs. proposed | Borg AUROC [95% CI] | "
          "Borg gap ≥ 1.5 SD | Borg p vs. proposed |", "|---|---|---|---|---|---|---|---|"]
    for key, label, level, block in ROWS:
        if block:
            md.append(f"| *{block}* | | | | | | | |")
        cells = []
        for r in OUT:
            x = T[(T.rating == r) & (T.key == key)].iloc[0]
            if not np.isfinite(x.auroc):
                cells += ["not run", "", ""]
                continue
            cells += [f"{x.auroc:.3f} [{x.lo:.3f}, {x.hi:.3f}]", f3(x.gap15),
                      "—" if key == PRIMARY else RV.fp(x.get("p", np.nan))]
        md.append(f"| {label} | {level} | " + " | ".join(cells) + " |")
    used = out / "published_signals_used.csv"
    md += ["", "Note: AUROC = within-participant pairwise AUROC (pairs ≥ 0.6 SD) averaged over participants, "
               "participant-bootstrap 95% CI. Gap ≥ 1.5 SD = AUROC on pairs whose ratings differ by at least 1.5 SD. "
               "p vs. proposed = two-sided Wilcoxon signed-rank test on per-participant AUROC, Holm-adjusted across the "
               "physiological comparators within each rating; task context is the planned test of whether the signals "
               "add to context and is not adjusted. All models use the same labels, leave-one-participant-out folds, "
               "inner-validation participants and task context (activity × exoskeleton, repetition, session time). "
               "Late fusion = mean of the within-participant z-scored EEG-only and EMG-only scores. Published models "
               "were retrained with the same ranking loss and context path."]
    if used.exists():
        u = pd.read_csv(used, index_col=0).iloc[:, 0]
        md.append("Share of published-model trainings in which the signals improved inner-validation participants "
                  "beyond the context start: " + ", ".join(f"{k} {v:.0%}" for k, v in u.items()) + ".")
    text = "\n".join(md)
    (out / "table2.md").write_text(text, encoding="utf-8")
    print("\n" + text + f"\n\n-> {out / 'table2.md'}")


# ================================================================== driver
def main(argv=None) -> int:
    ap = argparse.ArgumentParser("run_paper_table")
    ap.add_argument("--order-csv", default="trial_times/trial_order.csv")
    ap.add_argument("--channel-dir", default="./channel_fusion")
    ap.add_argument("--windows-root", default="cdfn_v9_data")
    ap.add_argument("--out-dir", default="./paper_table")
    ap.add_argument("--models", default="mehmood_dt,tryon_cnn,frfnet")
    ap.add_argument("--seeds", default=",".join(str(1337 + i) for i in range(10)))
    ap.add_argument("--raw-seeds", default="1337,1338,1339")
    ap.add_argument("--raw-dir", default="./fusion_x")
    ap.add_argument("--spec-dir", default="./baselines_lit")
    ap.add_argument("--manifest", default="", help="only needed if the raw-signal cache must be rebuilt")
    ap.add_argument("--emg-decim", type=int, default=3)
    ap.add_argument("--raw-jobs", type=int, default=1, help="parallel CNN trainings (each loads the raw cache)")
    ap.add_argument("--raw-steps", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--ratings", default=None)
    ap.add_argument("--mental-run", default="./span_mental")
    ap.add_argument("--mental-cache", default="./mental_features.pkl")
    ap.add_argument("--physical-run", default="./span_physical")
    ap.add_argument("--physical-cache", default="./physical_features.pkl")
    ap.add_argument("--table-only", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, datefmt="%H:%M:%S", format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    jobs = max((os.cpu_count() or 2) - 1, 1)
    P = prepare(args, jobs)
    log.info("%d trials, %d participants, %d context columns, %d features", len(P["s"]), len(np.unique(P["s"])),
             P["C"].shape[1], P["X"].shape[1])
    if not args.table_only:
        models = [m.strip() for m in args.models.split(",") if m.strip()]
        seeds = [int(x) for x in args.seeds.split(",")]
        raw_seeds = [int(x) for x in args.raw_seeds.split(",")]
        device = "cpu"
        if any(m in RAW for m in models):
            import torch
            device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
        run_published(P, models, seeds, raw_seeds, args, out, device)
    assemble_published(P, out)
    build_table(P, out, args.channel_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
