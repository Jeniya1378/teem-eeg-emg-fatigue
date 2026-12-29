"""Earlier joint (VAS + Borg) training of SPAN (not a pipeline stage).

run_span_vas and run_span_h import the joint SPAN builders and training loop from it.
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
from . import run_span_v2 as R2
from . import run_fusion_x as FX

log = logging.getLogger("run_span_joint")
TT = ["mental", "physical"]
VARIANTS = ["separate", "joint", "joint_posture"]
MARGIN_SD = 0.6


# ================================================================== networks
def build_joint(n_feats: List[int], n_sub: int, n_post: int, cfg: Dict):
    """SPAN backbone (R2._build, same layers and init order as the separate model) plus a
    physical ranking head and an optional posture head, both created after the backbone."""
    torch = AB._torch()
    nn = torch.nn
    GRL = FX._grl()
    base = R2._build(n_feats, n_sub, 0, cfg)
    d, hd = cfg["embed_dim"], cfg["hidden"]

    class Joint(nn.Module):
        def __init__(self):
            super().__init__()
            self.base = base                      # base.head = mental head
            self.head_p = nn.Sequential(nn.Linear(d, hd), nn.GELU(),
                                        nn.Dropout(cfg["dropout"]), nn.Linear(hd, 1))
            self.post = (nn.Sequential(nn.Linear(d, hd), nn.GELU(), nn.Linear(hd, n_post))
                         if n_post else None)

        def tokens(self, views):
            b = self.base
            return torch.stack([nm(en(v)) for en, nm, v in zip(b.enc, b.norm, views)], dim=1)

        def pool(self, Z):
            b = self.base
            a = torch.softmax((b.att_k(Z) @ b.att_q) / (Z.shape[-1] ** 0.5), dim=1)
            return b.drop((Z * a.unsqueeze(-1)).sum(1))

        def outputs(self, h, lamb):
            out = {"mental": self.base.head(h).squeeze(-1),
                   "physical": self.head_p(h).squeeze(-1)}
            sub = self.base.subj(GRL.apply(h, lamb)) if lamb > 0 else None
            post = self.post(h) if self.post is not None else None
            return out, sub, post

        def forward(self, views, mus=None, lamb=0.0):
            return self.outputs(self.pool(self.tokens(views)), lamb)

    return Joint()


def wrap_joint_x(jnet, n_mus: int, f_mus: int, cfg: Dict):
    """Stage 2: SPAN-X cross-modal attention + bilinear term on the joint backbone. Output
    projections start at zero, so at creation it computes exactly what `jnet` computes."""
    torch = AB._torch()
    nn = torch.nn
    d = cfg["embed_dim"]

    class XAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))
            nn.init.zeros_(self.o.weight)
            nn.init.zeros_(self.o.bias)

        def forward(self, A, B):
            att = torch.softmax(self.q(A) @ self.k(B).transpose(1, 2) / d ** 0.5, dim=-1)
            return self.o(att @ self.v(B))

    class JointX(nn.Module):
        def __init__(self):
            super().__init__()
            self.j = jnet
            self.mus_enc = nn.Linear(f_mus, d)
            self.mus_pos = nn.Parameter(torch.randn(n_mus, d) * 0.1)
            self.mus_norm = nn.LayerNorm(d)
            self.e_from_m, self.m_from_e = XAttn(), XAttn()
            self.bu, self.bv, self.bo = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
            nn.init.zeros_(self.bo.weight)
            nn.init.zeros_(self.bo.bias)

        def forward(self, views, mus=None, lamb=0.0):
            Z = self.j.tokens(views)
            m = self.mus_norm(self.mus_enc(mus) + self.mus_pos)
            E = Z[:, 1:]
            dE, dM = self.e_from_m(E, m), self.m_from_e(m, E)
            Z = torch.cat([Z[:, :1] + dM.mean(1, keepdim=True), E + dE], dim=1)
            h = self.j.pool(Z)
            h = h + self.bo(self.bu(Z[:, 0]) * self.bv(Z[:, 1:].mean(1)))
            return self.j.outputs(h, lamb)

    return JointX()


# ================================================================== joint training
def _val(net, fwd_all, F, targets) -> Dict[str, float]:
    torch = AB._torch()
    net.eval()
    with torch.no_grad():
        out = fwd_all(net)[0]
    acc = {}
    for t in targets:
        pv = F["pv"][t]
        sc = out[t].numpy()
        a, b = sc[F["val_idx"][pv[:, 0]]], sc[F["val_idx"][pv[:, 1]]]
        acc[t] = float((a > b).mean() + 0.5 * (a == b).mean()) if len(pv) else np.nan
    acc["mean"] = float(np.nanmean([acc[t] for t in targets]))
    return acc


def _joint_loop(net, fwd, fwd_all, F, cfg, rng, lamb_fn, w, w_post, start=None,
                start_state=None, lr=None):
    torch = AB._torch()
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"] if lr is None else lr,
                            weight_decay=cfg["weight_decay"])
    ce = torch.nn.CrossEntropyLoss()
    sp = torch.nn.functional.softplus
    fit_idx = F["fit_idx"]
    targets = [t for t in TT if w[t] > 0]
    best = start if start is not None else {"mean": -np.inf}
    best_state, bad = start_state, 0
    for ep in range(cfg["epochs"]):
        net.train()
        lamb = lamb_fn(ep)
        pairs = {}
        for t in targets:
            pf = F["pf"][t]
            sel = rng.choice(len(pf), size=int(min(cfg["batch_pairs"], len(pf))), replace=False)
            pairs[t] = (fit_idx[pf[sel, 0]], fit_idx[pf[sel, 1]])
        rows = np.unique(np.concatenate([np.concatenate(p) for p in pairs.values()]))
        rows_t = torch.tensor(rows, dtype=torch.long)
        opt.zero_grad()
        out, sub, post = fwd(net, rows_t, lamb)
        loss = 0.0
        for t, (pi, pj) in pairs.items():
            ii = torch.tensor(np.searchsorted(rows, pi), dtype=torch.long)
            jj = torch.tensor(np.searchsorted(rows, pj), dtype=torch.long)
            loss = loss + w[t] * sp(-(out[t][ii] - out[t][jj])).mean()
        if sub is not None:
            loss = loss + ce(sub, F["st"][rows_t])
        if post is not None and w_post > 0:
            loss = loss + w_post * ce(post, F["pt"][rows_t])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if ep % 2 == 0 and all(len(F["pv"][t]) >= 10 for t in targets):
            acc = _val(net, fwd_all, F, targets)
            if acc["mean"] > best["mean"] + 1e-5:
                best, bad = acc, 0
                best_state = FX._state(net)
            else:
                bad += 1
                if bad >= cfg["patience"]:
                    break
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    return best


def train_joint(V_tr, Y_tr: Dict[str, np.ndarray], s_tr, p_tr, M_tr, cfg, w, w_post, n_post):
    """Stage 1 (joint SPAN) then stage 2 (joint SPAN-X). Same seeding and inner-validation
    split as run_fusion_x.train_span, so separate and joint models see the same validation
    participants and start from the same backbone weights."""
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
    F = {"fit_idx": fit_idx, "val_idx": val_idx,
         "Vt": [torch.tensor(v, dtype=torch.float32) for v in V_tr],
         "Mt": torch.tensor(M_tr, dtype=torch.float32),
         "st": torch.tensor(y_sub, dtype=torch.long),
         "pt": torch.tensor(p_tr, dtype=torch.long),
         "pf": {t: AB._pairs_within(Y_tr[t][fit_idx], s_tr[fit_idx], None) for t in TT},
         "pv": {t: AB._pairs_within(Y_tr[t][val_idx], s_tr[val_idx], None) for t in TT}}
    if any(len(F["pf"][t]) < 20 for t in TT if w[t] > 0):
        return None, {}
    net = build_joint([v.shape[1] for v in V_tr], len(sub_ids), n_post if w_post > 0 else 0, cfg)
    Vt, Mt = F["Vt"], F["Mt"]
    fwd = lambda n, rows, lamb: n([v[rows] for v in Vt], Mt[rows], lamb=lamb)
    fwd_all = lambda n: n([v for v in Vt], Mt, lamb=0.0)
    lamb_fn = lambda ep: cfg["adv_weight"] * (2.0 / (1.0 + np.exp(-10 * ep / cfg["epochs"]))
                                              - 1.0)
    b1 = _joint_loop(net, fwd, fwd_all, F, cfg, rng, lamb_fn, w, w_post)
    # stage 2: same offset as run_fusion_x
    s2 = int(cfg["seed"]) + FX.STAGE2_OFFSET
    torch.manual_seed(s2)
    rng2 = np.random.default_rng(s2)
    jx = wrap_joint_x(copy.deepcopy(net), M_tr.shape[1], M_tr.shape[2], cfg)
    start = _val(jx, fwd_all, F, [t for t in TT if w[t] > 0])
    lam = cfg["adv_weight"] * (2.0 / (1.0 + np.exp(-10.0)) - 1.0)
    b2 = _joint_loop(jx, fwd, fwd_all, F, cfg, rng2, lambda ep: lam, w, w_post, start=start,
                     start_state=FX._state(jx), lr=cfg["lr"] * cfg.get("stage2_lr_mult", 1.0))
    info = {"stage1_val_mean": b1["mean"], "start_val_mean": start["mean"],
            "best_val_mean": b2["mean"], "accepted": bool(b2["mean"] > start["mean"] + 1e-5),
            **{f"best_val_{t}": b2.get(t, np.nan) for t in TT}}
    return jx, info


def predict_joint(net, V_te, M_te):
    torch = AB._torch()
    net.eval()
    with torch.no_grad():
        out, _, post = net([torch.tensor(v, dtype=torch.float32) for v in V_te],
                           torch.tensor(M_te, dtype=torch.float32), lamb=0.0)
    return {t: out[t].numpy() for t in TT}, (post.argmax(1).numpy() if post is not None else None)


# ================================================================== one LOSO fold
_W: Dict = {}


def _worker_init(D, threads):
    AB._torch().set_num_threads(max(int(threads), 1))
    _W.update(D)


def _fold(seed: int, s: str):
    D = _W
    V, M, Y, subj, post, base = D["V"], D["M"], D["Y"], D["subj"], D["post"], D["base"]
    cfg = dict(base, seed=int(seed))
    te, tr = subj == s, subj != s
    res = {"seed": seed, "participant": s, "scores": {}, "post_pred": None, "info": []}
    V_tr, V_te = [v[tr] for v in V], [v[te] for v in V]
    if "separate" in D["variants"]:
        for t in TT:
            net1, F1 = FX.train_span(V_tr, Y[t][tr], subj[tr], cfg)
            if net1 is None:
                continue
            net2, inf = FX.train_stage2(net1, "full", F1, M[tr], cfg)
            res["scores"][("separate", t)] = FX.predict(net2, V_te, M[te])[0]
            res["info"].append({"variant": "separate", "target": t, **inf})
    for var, wp in (("joint", 0.0), ("joint_posture", D["w_post"])):
        if var not in D["variants"]:
            continue
        net, inf = train_joint(V_tr, {t: Y[t][tr] for t in TT}, subj[tr], post[tr], M[tr], cfg,
                               D["w"], wp, D["n_post"])
        if net is None:
            continue
        sc, pp = predict_joint(net, V_te, M[te])
        for t in TT:
            res["scores"][(var, t)] = sc[t]
        if var == "joint_posture":
            res["post_pred"] = pp
        res["info"].append({"variant": var, "target": "both", **inf})
    return res


# ================================================================== data
def load_both(args, cfg9):
    """Both targets on the trials that have both ratings, features from the mental cache."""
    dm, Xm, frm, tsm = AB.load_target("mental", Path(args.mental_run), Path(args.mental_cache))
    dp, Xp, frp, tsp = AB.load_target("physical", Path(args.physical_run),
                                      Path(args.physical_cache))
    km, kp = FX.trial_keys(dm), FX.trial_keys(dp)
    pos_p = {k: i for i, k in enumerate(kp)}
    rows_m = np.array([i for i, k in enumerate(km) if k in pos_p])
    rows_p = np.array([pos_p[km[i]] for i in rows_m])
    log.info("trials: mental %d, physical %d, both %d", len(km), len(kp), len(rows_m))
    a, b = Xm.to_numpy(float)[rows_m], Xp.to_numpy(float)[rows_p]
    if a.shape != b.shape or not np.allclose(np.nan_to_num(a), np.nan_to_num(b), atol=1e-6):
        log.warning("EMG features differ between the mental and physical caches; using the "
                    "mental cache for both targets")
    df = dm.iloc[rows_m].reset_index(drop=True)
    views, vnames = AB.view_list(Xm, frm, cfg9)
    views = [v[rows_m] for v in views]
    Y = {"mental": tsm["y_true"].to_numpy(float)[rows_m],
         "physical": tsp["y_true"].to_numpy(float)[rows_p]}
    return df, Xm, views, vnames, Y, km[rows_m]


# ================================================================== report
def wp_auroc(sc, y, subj) -> Dict[str, float]:
    thr = MARGIN_SD * float(np.nanstd(y))
    out = {}
    for s in np.unique(subj):
        i = np.where(subj == s)[0]
        d = y[i][:, None] - y[i][None, :]
        a, b = np.nonzero(d >= thr)
        if len(a) >= 3:
            sa, sb = sc[i][a], sc[i][b]
            out[str(s)] = float(np.mean((sa > sb) + 0.5 * (sa == sb)))
    return out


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


def report(out: Path, fusion_dir: Path) -> None:
    from scipy.stats import wilcoxon
    f = out / "scores_joint.csv"
    if not f.exists():
        log.error("no %s yet", f)
        return
    d = pd.read_csv(f)
    subj = d["participant"].astype(str).to_numpy()
    rows = []
    for t in TT:
        y = d[f"y_{t}"].to_numpy(float)
        per = {}
        for var in VARIANTS:
            c = f"score__{var}__{t}"
            if c not in d.columns:
                continue
            ps = wp_auroc(d[c].to_numpy(float), y, subj)
            per[var] = ps
            v = np.array(list(ps.values()))
            lo, hi = boot_ci(v)
            rows.append({"target": t, "variant": var, "auroc": v.mean(), "ci_lo": lo, "ci_hi": hi,
                         "median": float(np.median(v)), "n_gt_0.5": int((v > .5).sum()),
                         "n_subjects": len(v)})
        if "separate" in per:
            idx, ps_ = [], []
            for i, r in enumerate(rows):
                if r["target"] != t or r["variant"] == "separate":
                    continue
                ss = sorted(set(per[r["variant"]]) & set(per["separate"]))
                dl = np.array([per[r["variant"]][s] - per["separate"][s] for s in ss])
                lo, hi = boot_ci(dl)
                p = float(wilcoxon(dl).pvalue) if np.any(dl != 0) else 1.0
                r.update({"delta_vs_separate": dl.mean(), "delta_ci_lo": lo, "delta_ci_hi": hi,
                          "n_better_than_separate": int((dl > 0).sum()), "p_wilcoxon": p})
                idx.append(i)
                ps_.append(p)
            for i, p in zip(idx, holm(ps_) if ps_ else []):
                rows[i]["p_holm"] = p
        # sanity: 'separate' should match run_fusion_x spanx on the same trials
        ref = fusion_dir / t / "scores_spanx.csv"
        if ref.exists() and f"score__separate__{t}" in d.columns:
            r0 = pd.read_csv(ref)
            if "score__spanx" in r0.columns:
                # both files follow the feature-cache row order; trial_index alone is not
                # unique within a participant, so compare row by row when the rows line up
                same_rows = (len(r0) == len(d) and np.array_equal(
                    r0["participant"].astype(str).to_numpy(), subj) and np.allclose(
                    r0["y_true"].to_numpy(float), d[f"y_{t}"].to_numpy(float)))
                if same_rows:
                    rr = np.corrcoef(d[f"score__separate__{t}"], r0["score__spanx"])[0, 1]
                    ref_ps = wp_auroc(r0["score__spanx"].to_numpy(float),
                                      r0["y_true"].to_numpy(float), subj)
                    log.info("[%s] 'separate' vs run_fusion_x spanx (%d trials, row by row): "
                             "r = %.4f, AUROC %.4f vs %.4f", t, len(d), rr,
                             np.mean(list(per.get("separate", {}).values()) or [np.nan]),
                             np.mean(list(ref_ps.values())))
                else:
                    log.info("[%s] rows differ from %s; skipping the reproduction check", t, ref)
    tab = pd.DataFrame(rows).round(4)
    tab.to_csv(out / "joint_vs_separate.csv", index=False)
    try:
        (out / "joint_vs_separate.md").write_text(tab.to_markdown(index=False))
    except Exception:
        pass
    print("\n" + "=" * 96)
    print("JOINT vs SEPARATE SPAN — within-participant pairwise AUROC, LOSO "
          "(delta = variant minus separate, same participants)")
    print("=" * 96)
    print(tab.to_string(index=False))
    if "post_pred" in d.columns and d["post_pred"].notna().any():
        from sklearn.metrics import accuracy_score, f1_score
        m = d["post_pred"].notna()
        acc = accuracy_score(d.loc[m, "post_true"], d.loc[m, "post_pred"])
        f1 = f1_score(d.loc[m, "post_true"], d.loc[m, "post_pred"], average="macro")
        pd.DataFrame([{"variant": "joint_posture", "accuracy": acc, "macro_f1": f1,
                       "n_trials": int(m.sum())}]).round(4).to_csv(out / "posture_joint.csv",
                                                                     index=False)
        print(f"\njoint_posture head: posture accuracy {acc:.3f}, macro-F1 {f1:.3f}")
    print(f"\n-> {out / 'joint_vs_separate.csv'}")


# ================================================================== driver
def main(argv=None) -> int:
    ap = argparse.ArgumentParser("run_span_joint")
    ap.add_argument("--variants", default=",".join(VARIANTS), help=",".join(VARIANTS))
    ap.add_argument("--seeds", default="1337,1338,1339")
    ap.add_argument("--w-mental", type=float, default=1.0)
    ap.add_argument("--w-physical", type=float, default=1.0)
    ap.add_argument("--w-posture", type=float, default=0.3)
    ap.add_argument("--out-dir", default="./span_joint")
    ap.add_argument("--fusion-dir", default="./fusion_x", help="for the 'separate' check")
    ap.add_argument("--mental-run", default="./span_mental")
    ap.add_argument("--mental-cache", default="./mental_features.pkl")
    ap.add_argument("--physical-run", default="./span_physical")
    ap.add_argument("--physical-cache", default="./physical_features.pkl")
    ap.add_argument("--stage2-lr-mult", type=float, default=1.0)
    ap.add_argument("--jobs", type=int, default=0, help="parallel processes (default cores-1)")
    ap.add_argument("--rerun", action="store_true", help="ignore finished folds")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, datefmt="%H:%M:%S",
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if args.report_only:
        report(out, Path(args.fusion_dir))
        return 0
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    bad = [v for v in variants if v not in VARIANTS]
    if bad:
        log.error("unknown variant(s) %s; choose from %s", bad, VARIANTS)
        return 2
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    jobs = args.jobs if args.jobs > 0 else max((os.cpu_count() or 2) - 1, 1)
    cfg9 = V9.make_config()

    df, Xe, views, vnames, Y, keys = load_both(args, cfg9)
    subj = df["participant"].astype(str).to_numpy()
    post_names = sorted(df["posture"].astype(str).unique())
    post = np.array([post_names.index(p) for p in df["posture"].astype(str)], dtype=np.int64)
    if "joint_posture" in variants and len(post_names) < 2:
        log.warning("fewer than 2 postures: dropping joint_posture")
        variants.remove("joint_posture")
    V = [FX.zscore_within(X, subj) for X in views]
    midx, _, _ = FX.muscle_index(Xe.columns)
    M = FX.muscle_tokens(V[0], midx)
    base = AB.span_settings(Path(args.mental_run))
    base["stage2_lr_mult"] = args.stage2_lr_mult
    w = {"mental": args.w_mental, "physical": args.w_physical}
    tag = {"variants": sorted(variants), "w": w, "w_post": args.w_posture, "n": len(subj)}
    log.info("%d trials, %d participants, views %s, variants %s, seeds %s, jobs %d",
             len(subj), len(np.unique(subj)), [v.shape[1] for v in V], variants, seeds, jobs)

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
    D = {"V": V, "M": M, "Y": Y, "subj": subj, "post": post, "base": base, "w": w,
         "w_post": args.w_posture, "n_post": len(post_names), "variants": variants}
    t0 = time.time()

    def keep(r):
        r["tag"] = tag
        (fdir / f"fold_{r['seed']}_{r['participant']}.pkl").write_bytes(pickle.dumps(r))
        done.append(r)
        n = len(done) - (len(seeds) * len(subjects) - len(todo))
        el = time.time() - t0
        log.info("fold %d/%d (seed %s, %s) | %.0f min elapsed, ~%.0f min left", n, len(todo),
                 r["seed"], r["participant"], el / 60, el / max(n, 1) * (len(todo) - n) / 60)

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

    # seed-average and write
    acc, cnt, pp = {}, {}, {}
    info = []
    for r in done:
        te = subj == r["participant"]
        for (var, t), sc in r["scores"].items():
            k = f"score__{var}__{t}"
            acc.setdefault(k, np.zeros(len(subj)))[te] += sc
            cnt.setdefault(k, np.zeros(len(subj)))[te] += 1
        if r["post_pred"] is not None and r["seed"] == seeds[0]:
            pp[r["participant"]] = r["post_pred"]
        info += [{"seed": r["seed"], "participant": r["participant"], **i} for i in r["info"]]
    sdf = pd.DataFrame({"participant": subj, "trial_index": df["trial_index"].to_numpy(float),
                        "trial_key": keys, "posture": df["posture"].astype(str).to_numpy(),
                        "y_mental": Y["mental"], "y_physical": Y["physical"]})
    for k in sorted(acc):
        sdf[k] = np.where(cnt[k] > 0, acc[k] / np.maximum(cnt[k], 1), np.nan)
    if pp:
        sdf["post_true"] = post
        sdf["post_pred"] = np.nan
        for s, p in pp.items():
            sdf.loc[subj == s, "post_pred"] = p
    sdf.to_csv(out / "scores_joint.csv", index=False)
    pd.DataFrame(info).to_csv(out / "valscores_joint.csv", index=False)
    (out / "run_config.json").write_text(json.dumps(
        {**tag, "seeds": seeds, "settings": {k: v for k, v in base.items()
                                             if isinstance(v, (int, float, str))},
         "postures": post_names}, indent=2))
    report(out, Path(args.fusion_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
