"""Stage 0c: trial list, ratings and feature cache (physical).

Extracts the window features of every trial (EEG feature views and EMG), builds the trial table with the survey
ratings, and trains the earlier SPAN model and its baselines on that version's composite physical target
(Borg CR10 combined with an accelerometer marker; column y_true). TEEM uses only the trial list and the raw `vas` and `borg` columns of these
outputs (stage 2); the composite target and these models are not part of TEEM.

Outputs: span_physical/results/trial_scores_all.csv (one row per trial) and physical_features.pkl (feature cache).
Run:     python -m cdfn_v9.run_span_physical --manifest cdfn_v9_data/v9_manifest.csv
         Without --manifest the script uses synthetic development data.
"""
from __future__ import annotations

import argparse
import json
import logging
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from . import config as V9
from . import data as D
from . import labels as LB
from .evaluate import metrics as MT
from .evaluate import stats as ST
from .features import emg as FE, head as FH, views as FV
from .fusion import intermediate as INTER, mvs as MVS
from . import span as SPAN

log = logging.getLogger("cdfn_v9.run_span_physical")
MDE = 0.0274


# ------------------------------------------------------------------ features
def load(args, cfg):
    cache = Path(args.cache)
    if cache.exists() and not args.no_cache:
        log.info("cached features <- %s", cache)
        b = pickle.load(cache.open("rb"))
        return (b["df"], b["Xemg"], b["hf"], b["frames"],
                b.get("meta", pd.DataFrame()), b.get("marker"))
    if args.manifest:
        df0, provider, _ = D.load_trials(args.manifest, float(cfg["fs"]))
    else:
        log.warning("no --manifest — synthetic development data")
        df0, provider, _ = D.make_synthetic(n_subjects=12, trials_per=24,
                                            fs=float(cfg["fs"]), seed=int(cfg["seed"]))
    ef = FE.extract(df0, provider, cfg, limit=args.limit)
    hfe = FH.extract(df0, provider, cfg, limit=args.limit)
    keep = [i for i in ef["index"] if i in set(hfe["index"])]
    if len(keep) < 8:
        raise SystemExit(f"only {len(keep)} trials survive both extractions")
    df = df0.loc[keep].reset_index(drop=True)
    Xe = ef["X"].loc[keep].reset_index(drop=True)
    hfe["index"] = keep
    hfe["df"] = df0.loc[keep]
    v = FV.build_views(hfe, cfg)
    frames = {s: {vw: fr.loc[keep].reset_index(drop=True) for vw, fr in vd.items()}
              for s, vd in v["views"].items()}
    # `or` is wrong on a DataFrame — pandas refuses to evaluate one as a truth value,
    # so the fallback has to be an explicit None check.
    Xh = frames[cfg["head_schemes"][0]].get("detrended+withintrial")
    if Xh is None:
        Xh = next(iter(frames[cfg["head_schemes"][0]].values()))
    meta = (hfe["metadata"].loc[keep].reset_index(drop=True)
            if len(hfe["metadata"]) else pd.DataFrame())
    marker = None
    if args.target == "physical":
        from .run_physical_fatigue import acc_marker
        marker = acc_marker(df0.loc[keep], provider, cfg).reset_index(drop=True)
    if not args.no_cache:
        pickle.dump({"df": df, "Xemg": Xe, "hf": Xh, "frames": frames,
                     "meta": meta, "marker": marker}, cache.open("wb"))
    return df, Xe, Xh, frames, meta, marker


def view_list(Xe: pd.DataFrame, frames: Dict, cfg: Dict) -> List[np.ndarray]:
    """EMG block plus the retained head views — the inputs SPAN attends over."""
    drop = set(cfg["v9"].get("mvs_drop_views", []))
    out = [Xe.to_numpy(float)]
    for scheme, vd in frames.items():
        for vname, fr in vd.items():
            if f"{scheme}:{vname}" in drop or not len(fr.columns):
                continue
            out.append(fr.to_numpy(float))
    return out


# ------------------------------------------------------------------ baselines
def ridge_loso(X: np.ndarray, y: np.ndarray, subj: np.ndarray) -> np.ndarray:
    from sklearn.linear_model import RidgeCV
    Z = np.nan_to_num(np.asarray(X, float)).copy()
    for s in np.unique(subj):
        m = subj == s
        Z[m] = (Z[m] - Z[m].mean(0)) / (Z[m].std(0) + 1e-8)
    Z = np.nan_to_num(Z)
    out = np.zeros(len(y))
    for s in np.unique(subj):
        te, tr = subj == s, subj != s
        if tr.sum() < 8 or np.nanstd(y[tr]) < 1e-9:
            continue
        mu, sd = Z[tr].mean(0), Z[tr].std(0) + 1e-8
        out[te] = RidgeCV(alphas=[10., 30., 100., 300., 1000.]).fit(
            (Z[tr] - mu) / sd, y[tr]).predict((Z[te] - mu) / sd)
    return out


def all_models(Xe, Xh, views, y, df, cfg, meta, frames, seeds, target,
               span_cfg) -> Dict[str, np.ndarray]:
    subj = df["participant"].to_numpy()
    ti = df["trial_index"].to_numpy(float) if "trial_index" in df.columns else None
    sc: Dict[str, np.ndarray] = {}
    z = lambda v: (v - v.mean()) / (v.std() + 1e-9)

    log.info("  EMG_only / Head_direct / EarlyFusion / LateFusion")
    sc["EMG_only"] = ridge_loso(Xe.to_numpy(float), y, subj)
    sc["Head_direct"] = ridge_loso(Xh.to_numpy(float), y, subj)
    sc["EarlyFusion"] = ridge_loso(
        np.column_stack([Xe.to_numpy(float), Xh.to_numpy(float)]), y, subj)
    sc["LateFusion"] = 0.5 * z(sc["EMG_only"]) + 0.5 * z(sc["Head_direct"])

    log.info("  Fusion_intermediate")
    sc["Fusion_intermediate"] = np.mean(np.column_stack(
        [INTER.run(Xe, Xh, y, df, cfg, s, metadata=meta)[0] for s in seeds]), axis=1)

    log.info("  Fusion_mvs")
    sc["Fusion_mvs"] = np.mean(np.column_stack(
        [MVS.run(Xe, Xh, y, df, cfg, s, metadata=meta, head_frames=frames,
                 target=target)[0] for s in seeds]), axis=1)

    log.info("  SPAN (%d views)", len(views))
    outs = []
    for s in seeds:
        o, dg = SPAN.run(views, y, subj, ti, cfg=dict(span_cfg, seed=int(s)))
        log.info("    seed %s: %d folds", s, dg["n_folds_fit"])
        outs.append(o)
    sc["SPAN"] = np.mean(np.column_stack(outs), axis=1)
    return sc


# ------------------------------------------------------------------ evaluation
def evaluate_all(sc: Dict[str, np.ndarray], y, df, pairs, cfg):
    rows, vecs = [], {}
    for name, v in sc.items():
        ps = MT.per_subject_ct(v, df, pairs)
        vecs[name] = ps
        vals = list(ps.values())
        rows.append({"model": name,
                     "ct_wsub_auroc": float(np.mean(vals)) if vals else np.nan,
                     "worst_subject": float(min(vals)) if vals else np.nan,
                     "sd_across_subjects": float(np.std(vals)) if vals else np.nan,
                     "n_below_chance": int(sum(x < .5 for x in vals))})
    return pd.DataFrame(rows).round(4), vecs


def contrasts(vecs: Dict[str, Dict[str, float]], ref: str = "SPAN") -> pd.DataFrame:
    rows = []
    for name in vecs:
        if name == ref:
            continue
        subs = sorted(set(vecs[ref]) & set(vecs[name]))
        if len(subs) < 4:
            continue
        d = np.array([vecs[ref][s] for s in subs]) - np.array([vecs[name][s] for s in subs])
        _, lo, hi = ST.bootstrap_ci(d, n_resamples=10000)
        try:
            p = float(ST.wilcoxon([vecs[ref][s] for s in subs],
                                  [vecs[name][s] for s in subs]).pvalue)
        except Exception:
            p = 1.0
        rows.append({"comparison": f"{ref} - {name}", "delta_mean": float(d.mean()),
                     "ci_lo": float(lo), "ci_hi": float(hi),
                     "n_improved": int((d > 0).sum()), "n_harmed": int((d < 0).sum()),
                     "p_wilcoxon": p,
                     "resolvable": "yes" if abs(d.mean()) >= MDE
                     else f"below MDE ({MDE})"})
    t = pd.DataFrame(rows)
    if len(t):
        hp = ST.holm(dict(zip(t.comparison, t.p_wilcoxon)))
        t["p_holm"] = [hp[c] for c in t.comparison]
    return t.round(4)


# ------------------------------------------------------------------ driver
def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser("cdfn_v9.run_span_physical")
    ap.add_argument("--manifest", default="")
    ap.add_argument("--target", default="physical",
                    choices=["physical"], help="fixed for this script")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--cache", default="")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--seeds", default="1337,1338,1339")
    ap.add_argument("--levels", default="", help="posture levels; default all")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--adv-weight", type=float, default=0.3)
    ap.add_argument("--embed-dim", type=int, default=16)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)
    if not args.out_dir:
        args.out_dir = f"./span_{args.target}"
    if not args.cache:
        args.cache = f"./{args.target}_features.pkl"

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")

    cfg = V9.make_config()
    cfg["v9"]["posture_targets"] = args.target == "posture"
    cfg["v9"]["posture_free_targets"] = False
    if args.target == "posture":
        cfg["v9"]["posture_target_levels"] = [x.strip() for x in args.levels.split(",")
                                              if x.strip()]
    out = Path(args.out_dir)
    (out / "results").mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    span_cfg = dict(epochs=args.epochs, adv_weight=args.adv_weight,
                    embed_dim=args.embed_dim, dropout=args.dropout)

    df, Xe, Xh, frames, meta, marker = load(args, cfg)
    views = view_list(Xe, frames, cfg)
    Y, pairs_all, _ = LB.build_targets(df, cfg, head_frames=frames)

    # ---- assemble the requested target
    if args.target == "physical":
        from .run_physical_fatigue import build_physical
        cfg["v9"]["physical_w_borg"], cfg["v9"]["physical_w_acc"] = 0.4, 0.6
        Y["y_span"] = build_physical(df, Y, marker, cfg)
        targets = ["y_span"]
    elif args.target == "mental":
        from .run_mental_fatigue import build_mental
        cfg["v9"]["mental_w_vas"], cfg["v9"]["mental_w_central"] = 0.7, 0.3
        Y["y_span"] = build_mental(df, Y, cfg)
        targets = ["y_span"]
    elif args.target == "composite":
        targets = ["y_composite"]
    else:
        targets = sorted(c for c in Y.columns if c.startswith("y_post_"))
        if not targets:
            log.error("no posture targets were built")
            return 2

    log.info("%d trials, %d subjects | %d views | target=%s (%d column%s)",
             len(df), df.participant.nunique(), len(views), args.target,
             len(targets), "" if len(targets) == 1 else "s")

    per_target, all_scores = [], {}
    for tgt in targets:
        y = Y[tgt].to_numpy()
        pairs = pairs_all[tgt] if tgt in pairs_all else LB.make_pairs(
            df, y, float(cfg["labels"]["margin_sd"]) * float(np.std(y)))
        log.info("=== %s ===", tgt)
        sc = all_models(Xe, Xh, views, y, df, cfg, meta, frames, seeds, tgt, span_cfg)
        tab, vecs = evaluate_all(sc, y, df, pairs, cfg)
        tab.insert(0, "target", tgt)
        per_target.append(tab)
        if len(targets) == 1:
            all_scores = sc
            ta = pd.DataFrame({"participant": df["participant"].to_numpy(), "y_true": y})
            for src, dst in (("borg", "borg"), ("vas", "vas"),
                             ("borg_cr10", "borg"), ("vas_value", "vas")):
                if src in df.columns and dst not in ta.columns:
                    ta[dst] = pd.to_numeric(df[src], errors="coerce").to_numpy()
            if "trial_index" in df.columns:
                ta["trial_index"] = df["trial_index"].to_numpy()
            for k, v in sc.items():
                ta[f"score__{k}"] = v
            ta.to_csv(out / "results" / "trial_scores_all.csv", index=False)
            contrasts(vecs).to_csv(out / "results" / "span_contrast.csv", index=False)

    full = pd.concat(per_target, ignore_index=True)
    full.to_csv(out / "results" / "model_table_by_target.csv", index=False)
    summ = (full.groupby("model")[["ct_wsub_auroc", "worst_subject",
                                   "sd_across_subjects"]].mean().round(4)
            .sort_values("ct_wsub_auroc", ascending=False))
    summ.to_csv(out / "results" / "model_table.csv")
    (out / "results" / "model_table.md").write_text(summ.to_markdown())
    (out / "results" / "span_config.json").write_text(json.dumps(span_cfg, indent=2))

    print("\n" + "=" * 74)
    print(f"SPAN vs BASELINES — {args.target}"
          + (f" (macro over {len(targets)} levels)" if len(targets) > 1 else ""))
    print("=" * 74)
    print(summ.to_string())
    cf = out / "results" / "span_contrast.csv"
    if cf.exists():
        c = pd.read_csv(cf)
        print("\n--- SPAN against each baseline (positive = SPAN better) ---")
        print(c[["comparison", "delta_mean", "ci_lo", "ci_hi", "n_improved",
                 "n_harmed", "p_holm", "resolvable"]].to_string(index=False))
    print(f"\nRatings and trial list for TEEM -> {out}/results/trial_scores_all.csv, {args.cache}")
    print("=" * 74)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
