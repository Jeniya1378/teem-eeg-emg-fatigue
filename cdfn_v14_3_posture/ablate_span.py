"""Component ablation of the earlier SPAN model (not a pipeline stage).

Provides shared helpers to the other modules: _torch (PyTorch import and thread settings), _pairs_within
(within-participant training pairs), span_settings, load_target, view_list and holm.
"""
from __future__ import annotations

import argparse
import json
import logging
import pickle
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from . import config as V9
from . import span as SPAN_MAIN

log = logging.getLogger("cdfn_v9.ablate_span")

MARGIN_SD = 0.6
MDE = 0.0274                       # minimum detectable effect, AUROC metric only
VARIANTS = ["full", "no_adversary", "no_attention", "eeg_one_view", "eeg_only",
            "emg_only", "pointwise_loss", "pair_rule"]
NICE = {"full": "SPAN (full)",
        "no_adversary": "- subject adversary",
        "no_attention": "- view attention (plain average)",
        "eeg_one_view": "- EEG multi-view (one EEG view)",
        "eeg_only": "- EMG view (EEG only)",
        "emg_only": "- EEG views (EMG only)",
        "pointwise_loss": "- pairwise loss (squared error)",
        "pair_rule": "pair rule flipped"}
TARGETS = ["mental", "physical", "posture"]


# ================================================================== SPAN with switches
# A copy of span.py's model and training loop with four switches. With the default
# switches it performs the same operations in the same order as span.py, so `full`
# reproduces the main runs.
def _torch():
    try:
        import torch
        return torch
    except ImportError as e:
        raise ImportError("SPAN needs PyTorch: pip install torch") from e


def _build(n_feats: List[int], n_subjects: int, cfg: Dict):
    torch = _torch()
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

    class SPANNet(nn.Module):
        def __init__(self):
            super().__init__()
            d = cfg["embed_dim"]
            self.enc = nn.ModuleList([nn.Linear(n, d) for n in n_feats])
            self.norm = nn.ModuleList([nn.LayerNorm(d) for _ in n_feats])
            # created even when unused, so every other layer gets the same init as `full`
            self.att_q = nn.Parameter(torch.randn(d) * 0.1)
            self.att_k = nn.Linear(d, d)
            self.drop = nn.Dropout(cfg["dropout"])
            self.head = nn.Sequential(
                nn.Linear(d, cfg["hidden"]), nn.GELU(),
                nn.Dropout(cfg["dropout"]), nn.Linear(cfg["hidden"], 1))
            self.subj = nn.Sequential(
                nn.Linear(d, cfg["hidden"]), nn.GELU(),
                nn.Linear(cfg["hidden"], n_subjects))

        def embed(self, views):
            z = [nm(en(v)) for en, nm, v in zip(self.enc, self.norm, views)]
            Z = torch.stack(z, dim=1)                      # [B, V, d]
            if uniform:
                a = torch.full(Z.shape[:2], 1.0 / Z.shape[1], dtype=Z.dtype)
            else:
                k = self.att_k(Z)
                a = torch.softmax((k @ self.att_q) / (Z.shape[-1] ** 0.5), dim=1)
            return self.drop((Z * a.unsqueeze(-1)).sum(1)), a

        def forward(self, views, lamb=0.0):
            h, a = self.embed(views)
            score = self.head(h).squeeze(-1)
            sub = self.subj(GradReverse.apply(h, lamb)) if lamb > 0 else None
            return score, sub, a

    return SPANNet()


def _pairs_within(y: np.ndarray, subj: np.ndarray, ti: Optional[np.ndarray],
                  margin_sd: float = MARGIN_SD) -> np.ndarray:
    thr = margin_sd * float(np.nanstd(y))
    out = []
    for s in np.unique(subj):
        m = np.where(subj == s)[0]
        for a in m:
            for b in m:
                if y[a] - y[b] < thr:
                    continue
                if ti is not None and not (ti[a] < ti[b]):
                    continue
                out.append((a, b))
    return np.array(out, dtype=np.int64) if out else np.zeros((0, 2), np.int64)


def _wz(v: np.ndarray, subj: np.ndarray) -> np.ndarray:
    out = np.zeros(len(v), float)
    for s in np.unique(subj):
        m = subj == s
        out[m] = (v[m] - v[m].mean()) / (v[m].std() + 1e-9)
    return out


def _fit_one(views_tr, y_tr, subj_tr, ti_tr, views_te, cfg) -> Tuple[np.ndarray, np.ndarray]:
    torch = _torch()
    rng = np.random.default_rng(cfg["seed"])
    torch.manual_seed(cfg["seed"])

    uniq = np.unique(subj_tr)
    n_val = int(min(cfg["inner_val_subjects"], max(len(uniq) // 5, 1)))
    val_s = set(rng.choice(uniq, size=n_val, replace=False).tolist())
    is_val = np.array([s in val_s for s in subj_tr])
    fit_idx, val_idx = np.where(~is_val)[0], np.where(is_val)[0]

    sub_ids = {s: k for k, s in enumerate(np.unique(subj_tr[fit_idx]))}
    y_sub = np.array([sub_ids.get(s, 0) for s in subj_tr], dtype=np.int64)

    Vt = [torch.tensor(v, dtype=torch.float32) for v in views_tr]
    Ve = [torch.tensor(v, dtype=torch.float32) for v in views_te]
    st = torch.tensor(y_sub, dtype=torch.long)
    pointwise = cfg.get("loss", "pairwise") == "pointwise"
    yz = torch.tensor(_wz(np.asarray(y_tr, float), subj_tr), dtype=torch.float32)

    pairs_fit = _pairs_within(y_tr[fit_idx], subj_tr[fit_idx],
                              ti_tr[fit_idx] if ti_tr is not None else None)
    pairs_val = _pairs_within(y_tr[val_idx], subj_tr[val_idx],
                              ti_tr[val_idx] if ti_tr is not None else None)
    if len(pairs_fit) < 20:
        log.warning("only %d training pairs — returning zeros", len(pairs_fit))
        return np.zeros(len(views_te[0])), np.full((len(views_te[0]), len(views_te)), np.nan)

    model = _build([v.shape[1] for v in views_tr], len(sub_ids), cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                            weight_decay=cfg["weight_decay"])
    ce = torch.nn.CrossEntropyLoss()
    best, best_state, bad = -np.inf, None, 0

    for ep in range(cfg["epochs"]):
        model.train()
        lamb = cfg["adv_weight"] * (2.0 / (1.0 + np.exp(-10 * ep / cfg["epochs"])) - 1.0)
        sel = rng.choice(len(pairs_fit),
                         size=int(min(cfg["batch_pairs"], len(pairs_fit))), replace=False)
        pi = torch.tensor(fit_idx[pairs_fit[sel, 0]], dtype=torch.long)
        pj = torch.tensor(fit_idx[pairs_fit[sel, 1]], dtype=torch.long)
        rows = torch.unique(torch.cat([pi, pj]))

        opt.zero_grad()
        score, sub, _ = model([v[rows] for v in Vt], lamb=lamb)
        if pointwise:
            # same rows the pairwise loss would have seen, scored against the target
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

        if ep % 2 == 0 and len(pairs_val) >= 10:
            model.eval()
            with torch.no_grad():
                sc, _, _ = model([v for v in Vt], lamb=0.0)
            sc = sc.numpy()
            a = sc[val_idx[pairs_val[:, 0]]]
            b = sc[val_idx[pairs_val[:, 1]]]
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
        out, _, att = model(Ve, lamb=0.0)
    return out.numpy(), att.numpy()


def span_run(views: List[np.ndarray], y: np.ndarray, subj: np.ndarray,
             ti: Optional[np.ndarray], cfg: Dict) -> Tuple[np.ndarray, np.ndarray]:
    """LOSO predictions and per-trial attention, as span.run does."""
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
        try:
            o, a = _fit_one([v[tr] for v in V], y[tr], subj[tr],
                            ti[tr] if ti is not None else None, [v[te] for v in V], cfg)
            out[te], att[te] = o, a
        except Exception as e:
            log.warning("fold %s failed (%s: %s) — that subject keeps a zero score",
                        s, type(e).__name__, e)
    return out, att


# ================================================================== data
def view_list(Xe: pd.DataFrame, frames: Dict, cfg: Dict) -> Tuple[List[np.ndarray], List[str]]:
    """EMG block plus the retained head views, in the order the main runs use."""
    drop = set(cfg["v9"].get("mvs_drop_views", []))
    out, names = [Xe.to_numpy(float)], ["EMG"]
    for scheme, vd in frames.items():
        for vname, fr in vd.items():
            if f"{scheme}:{vname}" in drop or not len(fr.columns):
                continue
            out.append(fr.to_numpy(float))
            names.append(f"EEG {scheme}:{vname}")
    return out, names


def variant_views(views: List[np.ndarray], names: List[str],
                  variant: str) -> Tuple[List[np.ndarray], List[str]]:
    if variant == "eeg_one_view":
        return [views[0], np.column_stack(views[1:])], [names[0], "EEG (all views, concatenated)"]
    if variant == "eeg_only":
        return views[1:], names[1:]
    if variant == "emg_only":
        return views[:1], names[:1]
    return views, names


def variant_cfg(base: Dict, variant: str) -> Dict:
    c = dict(base)
    if variant == "no_adversary":
        c["adv_weight"] = 0.0
    if variant == "no_attention":
        c["attention"] = "uniform"
    if variant == "pointwise_loss":
        c["loss"] = "pointwise"
    return c


def load_target(name: str, run_dir: Path, cache: Path):
    """Features from the cache, target from the main run, with a row-alignment check."""
    if not cache.exists():
        raise SystemExit(f"[{name}] feature cache not found: {cache}  (use --{name}-cache)")
    b = pickle.load(cache.open("rb"))
    df, Xe, frames = b["df"], b["Xemg"], b["frames"]
    f = run_dir / "results" / "trial_scores_all.csv"
    ts = pd.read_csv(f) if f.exists() else None
    if ts is None:
        if name != "posture":
            raise SystemExit(f"[{name}] main-run scores not found: {f}  (use --{name}-run)")
        log.warning("[posture] %s not found — taking posture labels from the cache and "
                    "skipping the sanity check", f)
    else:
        if len(ts) != len(df) or not np.array_equal(
                ts["participant"].astype(str).to_numpy(),
                df["participant"].astype(str).to_numpy()):
            raise SystemExit(f"[{name}] rows of {f} do not line up with {cache} — the cache "
                             "and the main run must come from the same feature extraction")
        if "trial_index" in ts.columns and "trial_index" in df.columns and not np.allclose(
                ts["trial_index"].to_numpy(float), df["trial_index"].to_numpy(float)):
            raise SystemExit(f"[{name}] trial_index differs between {f} and {cache}")
    return df, Xe, frames, ts


def span_settings(run_dir: Path) -> Dict:
    c = dict(SPAN_MAIN.DEFAULTS)
    f = run_dir / "results" / "span_config.json"
    if f.exists():
        got = json.loads(f.read_text())
        for k in ("epochs", "adv_weight", "embed_dim", "dropout", "hidden", "lr",
                  "weight_decay", "patience", "batch_pairs", "inner_val_subjects"):
            if k in got:
                c[k] = got[k]
    return c


# ================================================================== metrics
def ct_auroc_per_subject(sc, y, subj, ti) -> Dict[str, float]:
    """Identical to metrics_all.ct_auroc."""
    thr = MARGIN_SD * float(np.nanstd(y))
    acc = {}
    for s in np.unique(subj):
        m = np.where(subj == s)[0]
        hits = []
        for a in m:
            for b in m:
                if y[a] - y[b] < thr:
                    continue
                if ti is not None and not (ti[a] < ti[b]):
                    continue
                hits.append(1.0 if sc[a] > sc[b] else (0.5 if sc[a] == sc[b] else 0.0))
        if len(hits) >= 3:
            acc[str(s)] = float(np.mean(hits))
    return acc


def posture_accuracy_per_subject(S: np.ndarray, true: np.ndarray, levels: List[str],
                                 subj: np.ndarray) -> Dict[str, float]:
    """Identical to metrics_all.classification_row: standardise each level, argmax."""
    Z = (S - S.mean(0)) / (S.std(0) + 1e-9)
    pred = np.array(levels)[Z.argmax(1)]
    ok = (pred == true).astype(float)
    return {str(k): float(v) for k, v in pd.Series(ok).groupby(subj).mean().items()}


def ovr_auroc_per_subject(S: np.ndarray, true: np.ndarray, levels: List[str],
                          subj: np.ndarray) -> Dict[str, float]:
    """Within-subject one-vs-rest AUROC on all pairs, averaged over postures."""
    out = {}
    for s in np.unique(subj):
        m = subj == s
        vals = []
        for k, lv in enumerate(levels):
            pos, neg = S[m & (true == lv), k], S[m & (true != lv), k]
            if len(pos) and len(neg):
                d = pos[:, None] - neg[None, :]
                vals.append(float((d > 0).mean() + 0.5 * (d == 0).mean()))
        if vals:
            out[str(s)] = float(np.mean(vals))
    return out


def contrast(ref: Dict[str, float], var: Dict[str, float], n_boot: int = 10000,
             seed: int = 0) -> Dict:
    from scipy.stats import wilcoxon
    subs = sorted(set(ref) & set(var))
    d = np.array([ref[s] - var[s] for s in subs])
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    try:
        p = float(wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue) \
            if np.any(d != 0) else 1.0
    except Exception:
        p = 1.0
    return {"delta_full_minus_variant": float(d.mean()),
            "ci_lo": float(np.percentile(boots, 2.5)),
            "ci_hi": float(np.percentile(boots, 97.5)),
            "n_subjects_worse": int((d > 0).sum()), "n_subjects": int(len(d)),
            "p_wilcoxon": p}


def holm(p: List[float]) -> List[float]:
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(run, 1.0)
    return adj.tolist()


def summarise(per: Dict[str, Dict[str, float]]) -> Dict:
    v = np.array(list(per.values()))
    return {"mean": float(v.mean()), "median_subject": float(np.median(v)),
            "worst_subject": float(v.min()), "best_subject": float(v.max())}


# ================================================================== per target
def run_target(name: str, args, cfg_v9: Dict, seeds: List[int], variants: List[str],
               out: Path) -> Tuple[pd.DataFrame, List[Dict], List[Dict]]:
    run_dir = Path(getattr(args, f"{name}_run"))
    cache = Path(getattr(args, f"{name}_cache"))
    df, Xe, frames, ts = load_target(name, run_dir, cache)
    views, vnames = view_list(Xe, frames, cfg_v9)
    base = span_settings(run_dir)
    subj = df["participant"].astype(str).to_numpy()
    ti = df["trial_index"].to_numpy(float) if "trial_index" in df.columns else None
    tdir = out / name
    tdir.mkdir(parents=True, exist_ok=True)
    log.info("[%s] %d trials, %d subjects, %d views (%s) | settings %s", name, len(df),
             len(np.unique(subj)), len(views), ", ".join(vnames),
             {k: base[k] for k in ("epochs", "adv_weight", "embed_dim", "dropout")})

    if name == "posture":
        true = (ts["posture"] if ts is not None and "posture" in ts.columns
                else df["posture"]).astype(str).to_numpy()
        levels = sorted(np.unique(true).tolist())
        targets = [(lv, (true == lv).astype(float)) for lv in levels]
        default_rule = "all"          # matches the fixed posture runner
    else:
        y = ts["y_true"].to_numpy(float)
        targets = [("", y)]
        default_rule = "counter_temporal"

    scores: Dict[str, np.ndarray] = {}
    att_rows, sanity = [], []
    per_subject: Dict[str, Dict[str, float]] = {}
    per_subject_auc: Dict[str, Dict[str, float]] = {}
    for var in variants:
        t0 = time.time()
        vv, vn = variant_views(views, vnames, var)
        c = variant_cfg(base, var)
        rule = default_rule
        if var == "pair_rule":
            rule = "all" if default_rule == "counter_temporal" else "counter_temporal"
        tpass = ti if rule == "counter_temporal" else None
        S_levels = []
        for lv, yv in targets:
            outs, atts = [], []
            for s in seeds:
                o, a = span_run(vv, yv, subj, tpass, dict(c, seed=int(s)))
                outs.append(o)
                atts.append(a)
            sc = np.mean(np.column_stack(outs), axis=1)
            S_levels.append(sc)
            scores[f"{var}__{lv}" if lv else var] = sc
            if var == "full":
                A = np.nanmean(np.stack(atts), axis=0)
                for k, vname in enumerate(vn):
                    att_rows.append({"target": name, "level": lv or "-", "view": vname,
                                     "mean_attention": float(np.nanmean(A[:, k])),
                                     "sd_attention": float(np.nanstd(A[:, k]))})
                adf = pd.DataFrame(A, columns=[f"att__{v}" for v in vn])
                adf.insert(0, "participant", subj)
                if ti is not None:
                    adf.insert(1, "trial_index", ti)
                adf.to_csv(tdir / (f"attention_trials_{lv}.csv" if lv
                                   else "attention_trials.csv"), index=False)
                # sanity check against the main run's SPAN scores
                col = f"score__SPAN__{lv}" if lv else "score__SPAN"
                if ts is not None and col in ts.columns:
                    ref = ts[col].to_numpy(float)
                    r = float(np.corrcoef(ref, sc)[0, 1])
                    sanity.append({"target": name, "level": lv or "-", "corr_with_main_run": r})
                    if r < 0.98:
                        log.warning("[%s%s] full variant correlates %.3f with the main run's "
                                    "SPAN scores — check the setup matches the main run",
                                    name, f"/{lv}" if lv else "", r)
        if name == "posture":
            S = np.column_stack(S_levels)
            per_subject[var] = posture_accuracy_per_subject(S, true, levels, subj)
            per_subject_auc[var] = ovr_auroc_per_subject(S, true, levels, subj)
        else:
            per_subject[var] = ct_auroc_per_subject(S_levels[0], targets[0][1], subj, ti)
        log.info("[%s] %-15s pairs=%-16s %s %.4f  (%.0f s)", name, var, rule,
                 "accuracy" if name == "posture" else "CT-AUROC",
                 np.mean(list(per_subject[var].values())), time.time() - t0)

    # ---- outputs
    sdf = pd.DataFrame({"participant": subj})
    if ti is not None:
        sdf["trial_index"] = ti
    if name == "posture":
        sdf["posture"] = true
    else:
        sdf["y_true"] = targets[0][1]
    for k, v in scores.items():
        sdf[f"score__{k}"] = v
    sdf.to_csv(tdir / "ablation_scores.csv", index=False)
    pd.DataFrame(per_subject).to_csv(tdir / "ablation_per_subject.csv")

    rows = []
    metric = "accuracy" if name == "posture" else "ct_wsub_auroc"
    for var in variants:
        r = {"target": name, "variant": var, "description": NICE[var], "metric": metric}
        r.update(summarise(per_subject[var]))
        if name == "posture":
            r["ovr_auroc_mean"] = float(np.mean(list(per_subject_auc[var].values())))
        if var != "full" and "full" in per_subject:
            r.update(contrast(per_subject["full"], per_subject[var]))
            if name != "posture":
                r["resolvable"] = ("yes" if abs(r["delta_full_minus_variant"]) >= MDE
                                   else f"below MDE ({MDE})")
        rows.append(r)
    tab = pd.DataFrame(rows)
    if "p_wilcoxon" in tab.columns:
        m = tab["p_wilcoxon"].notna()
        tab.loc[m, "p_holm"] = holm(tab.loc[m, "p_wilcoxon"].tolist())
    return tab, att_rows, sanity


# ================================================================== driver
def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser("cdfn_v9.ablate_span")
    ap.add_argument("--targets", default="mental,physical,posture")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--seeds", default="1337,1338,1339")
    ap.add_argument("--out-dir", default="./span_ablation")
    ap.add_argument("--mental-run", default="./span_mental")
    ap.add_argument("--mental-cache", default="./mental_features.pkl")
    ap.add_argument("--physical-run", default="./span_physical")
    ap.add_argument("--physical-cache", default="./physical_features.pkl")
    ap.add_argument("--posture-run", default="./span_posture_allpairs")
    ap.add_argument("--posture-cache", default="./posture_features.pkl")
    ap.add_argument("--threads", type=int, default=0,
                    help="torch CPU threads (0 = torch default)")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    bad = [t for t in targets if t not in TARGETS] + [v for v in variants if v not in VARIANTS]
    if bad:
        log.error("unknown target/variant: %s", bad)
        return 2
    if "full" in variants:                      # reference first
        variants = ["full"] + [v for v in variants if v != "full"]
    else:
        log.warning("'full' not requested — no contrasts or sanity check will be computed")
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if args.threads:
        _torch().set_num_threads(args.threads)

    cfg_v9 = V9.make_config()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    def combine(fname: str) -> pd.DataFrame:
        """Merge the per-target files that exist, so targets can be run in separate
        sessions (e.g. fatigue now, posture later) without overwriting each other."""
        parts = [pd.read_csv(out / t / fname) for t in TARGETS
                 if (out / t / fname).exists() and (out / t / fname).stat().st_size > 1]
        return pd.concat(parts, ignore_index=True).round(4) if parts else pd.DataFrame()

    for t in targets:
        tab, att, san = run_target(t, args, cfg_v9, seeds, variants, out)
        # write after every target so a long run keeps what it has finished
        tab.round(4).to_csv(out / t / "ablation_table.csv", index=False)
        pd.DataFrame(att).round(4).to_csv(out / t / "attention_summary.csv", index=False)
        pd.DataFrame(san).round(4).to_csv(out / t / "sanity_check.csv", index=False)
        (out / t / "ablation_config.json").write_text(json.dumps(
            {"variants": variants, "seeds": seeds, "run": getattr(args, f"{t}_run"),
             "cache": getattr(args, f"{t}_cache")}, indent=2))
        allt = combine("ablation_table.csv")
        allt.to_csv(out / "ablation_table.csv", index=False)
        (out / "ablation_table.md").write_text(allt.to_markdown(index=False))
        combine("attention_summary.csv").to_csv(out / "attention_summary.csv", index=False)
        combine("sanity_check.csv").to_csv(out / "sanity_check.csv", index=False)

    full = combine("ablation_table.csv")
    sans = combine("sanity_check.csv").to_dict("records")
    atts = combine("attention_summary.csv").to_dict("records")
    print("\n" + "=" * 100)
    print("SPAN ABLATION  (delta = full minus variant; positive = the removed part helped)")
    print("=" * 100)
    cols = ["target", "description", "mean", "delta_full_minus_variant", "ci_lo", "ci_hi",
            "n_subjects_worse", "p_holm"]
    print(full[[c for c in cols if c in full.columns]].to_string(index=False))
    if sans:
        print("\nsanity check — full variant vs main-run SPAN scores (should be ~1.0):")
        print(pd.DataFrame(sans).round(3).to_string(index=False))
    if atts:
        a = pd.DataFrame(atts).groupby(["target", "view"])["mean_attention"].mean().round(3)
        print("\nmean attention per view (full variant):")
        print(a.to_string())
    print(f"\n-> {out/'ablation_table.csv'}")
    print("=" * 100)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
