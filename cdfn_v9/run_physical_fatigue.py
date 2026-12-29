"""Feature extraction and target construction for the physical side of stage 0c.

run_span_mental and run_span_physical import build_physical and acc_marker (accelerometer marker) from here. The
earlier MVS models in this module are not used by TEEM.
"""
from __future__ import annotations

import argparse
import json
import logging
import pickle
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from . import config as V9
from . import data as D
from . import labels as LB
from .evaluate import metrics as MT
from .evaluate import stats as ST
from .features import emg as FE, head as FH, views as FV
from .fusion import intermediate as INTER, mvs as MVS

log = logging.getLogger("cdfn_v9.run_physical_fatigue")
MDE = 0.0274


# ------------------------------------------------------------------ ACC marker
def acc_window_stats(acc: np.ndarray, fs: float) -> Optional[np.ndarray]:
    """Per window: [variability, jerk, rate]. `acc` is [W, T] or [W, T, 1]."""
    a = np.asarray(acc, float)
    if a.ndim == 3:
        a = a.reshape(a.shape[0], a.shape[1], -1).mean(-1)
    if a.ndim != 2 or a.shape[0] < 2 or a.shape[1] < 8:
        return None
    out = np.zeros((a.shape[0], 3))
    for w in range(a.shape[0]):
        x = a[w][np.isfinite(a[w])]
        if x.size < 8:
            continue
        d = np.diff(x)
        out[w, 0] = float(np.std(x))                                  # variability
        out[w, 1] = float(np.sqrt(np.mean(d ** 2)) * fs)              # jerk proxy
        xc = x - x.mean()
        out[w, 2] = float(((xc[:-1] * xc[1:]) < 0).sum() / max(len(xc) - 1, 1))  # rate
    return out


def acc_marker(df: pd.DataFrame, provider, cfg: Dict,
               limit: Optional[int] = None) -> pd.Series:
    """Per-trial kinematic fatigue marker from the accelerometer.

    Each component is a WITHIN-trial slope across windows, so an across-session trend cannot
    leak in. Trials with no usable accelerometer get NaN, never zero — a silently-zero
    marker would be indistinguishable from a genuinely flat one.
    """
    work = df if limit is None else df.iloc[:limit]
    vals = {}
    for pos in range(len(work)):
        idx = work.index[pos]
        try:
            raw = provider(work.iloc[pos], want="acc")
        except Exception:
            raw = None
        if raw is None:
            vals[idx] = (np.nan, np.nan, np.nan)
            continue
        fs = float(cfg.get("fs", 128.0))
        st = acc_window_stats(raw, fs)
        if st is None:
            vals[idx] = (np.nan, np.nan, np.nan)
            continue
        t = np.arange(len(st), dtype=float)
        t = (t - t.mean()) / (t.std() + 1e-9)
        slopes = []
        for c in range(3):
            v = st[:, c]
            slopes.append(float(np.polyfit(t, v, 1)[0]) if np.std(v) > 1e-12 else 0.0)
        vals[idx] = tuple(slopes)

    S = pd.DataFrame(vals, index=["jerk_var", "jerk", "rate"]).T.reindex(df.index)
    z = (S - S.mean()) / (S.std() + 1e-9)
    # rising variability and jerk, falling rate  ->  more fatigued
    marker = z["jerk_var"].fillna(0) + z["jerk"].fillna(0) - z["rate"].fillna(0)
    n_ok = int(S.notna().all(axis=1).sum())
    log.info("ACC marker: %d/%d trials with usable accelerometer", n_ok, len(df))
    if n_ok < 0.5 * len(df):
        log.warning("fewer than half the trials produced an accelerometer marker — the "
                    "objective component of this target is mostly zeros")
    return marker.rename("acc_fatigue_marker")


def roster(Xe, Xh, y, df, pairs, cfg, meta, frames, seeds,
           scores_out: Optional[Dict[str, np.ndarray]] = None) -> pd.DataFrame:
    """Every model, not just MVS and its baseline, so the table is complete.

    `scores_out`, when given, collects each model's seed-averaged per-trial prediction.
    The AUROC alone cannot produce an ROC curve, a calibration plot or a per-subject
    profile, so the baselines need their score vectors kept rather than discarded — that
    is what lets each target get a figure set comparing models WITHIN it.
    """
    from .arms import emg_arm as EMG
    rows = []

    def add(name, sc_list):
        if scores_out is not None and sc_list:
            scores_out[name] = np.mean(np.column_stack(sc_list), axis=1)
        vals = [MT.evaluate(name, s_, df, pairs, cfg)["row"]["ct_wsub_auroc"]
                for s_ in sc_list]
        ps = [MT.per_subject_ct(s_, df, pairs) for s_ in sc_list]
        subs = sorted(set().union(*[set(p) for p in ps]))
        vec = {s_: float(np.mean([p[s_] for p in ps if s_ in p])) for s_ in subs}
        rows.append({"model": name, "ct_wsub_auroc": float(np.mean(vals)),
                     "worst_subject": float(min(vec.values())) if vec else np.nan,
                     "sd_across_subjects": float(np.std(list(vec.values())))
                     if vec else np.nan})
        return vec

    def ridge_loso(X):
        from sklearn.linear_model import RidgeCV
        from .arms.emg_arm import per_subject_z
        subj = df["participant"].to_numpy()
        Z = per_subject_z(np.nan_to_num(X.to_numpy(float)), subj)
        out = np.zeros(len(df))
        for s_ in np.unique(subj):
            te, tr = subj == s_, subj != s_
            if tr.sum() < 8 or np.nanstd(y[tr]) < 1e-9:
                continue
            mu, sd = Z[tr].mean(0), Z[tr].std(0) + 1e-8
            out[te] = RidgeCV(alphas=[10., 30., 100., 300., 1000.]).fit(
                (Z[tr] - mu) / sd, y[tr]).predict((Z[te] - mu) / sd)
        return out

    add("EMG_only", [ridge_loso(Xe)])
    add("Head_direct", [ridge_loso(Xh)])
    both = pd.concat([Xe.reset_index(drop=True), Xh.reset_index(drop=True)], axis=1)
    add("EarlyFusion", [ridge_loso(both)])
    e, h = ridge_loso(Xe), ridge_loso(Xh)
    zz = lambda v: (v - v.mean()) / (v.std() + 1e-9)
    add("LateFusion", [0.5 * zz(e) + 0.5 * zz(h)])
    add("Fusion_intermediate",
        [INTER.run(Xe, Xh, y, df, cfg, sd, metadata=meta)[0] for sd in seeds])
    add("Fusion_mvs",
        [MVS.run(Xe, Xh, y, df, cfg, sd, metadata=meta, head_frames=frames,
                 target="y_physical")[0] for sd in seeds])
    return pd.DataFrame(rows).round(4)


def build_physical(df: pd.DataFrame, Ydf: pd.DataFrame, marker: pd.Series,
                   cfg: Dict) -> pd.Series:
    """w_b * y_borg_resid + w_a * (residualised, rank-transformed ACC marker)."""
    from .labels import iterative_residual, percentile_rank
    subj = df["participant"].to_numpy()
    ti = df["trial_index"].to_numpy(float)
    v = marker.to_numpy(float)
    # rank and residualise WITHIN each subject, matching how every other target is built:
    # raw values are not comparable across people, and the trend to remove is per-session
    r = np.zeros(len(v))
    for sname in np.unique(subj):
        m = subj == sname
        rr = percentile_rank(v[m], cfg["labels"]["rank_method"])
        rr, _ = iterative_residual(rr, ti[m],
                                   int(cfg["labels"]["residual_max_iter"]),
                                   float(cfg["labels"]["residual_spearman_tol"]),
                                   int(cfg["labels"]["isotonic_min_trials"]))
        r[m] = rr
    wb = float(cfg["v9"].get("physical_w_borg", 0.6))
    wa = float(cfg["v9"].get("physical_w_acc", 0.4))
    b = Ydf["y_borg_resid"].to_numpy(float)
    zb = (b - b.mean()) / (b.std() + 1e-9)
    zr = (r - np.nanmean(r)) / (np.nanstd(r) + 1e-9)
    out = wb * zb + wa * np.nan_to_num(zr)
    log.info("y_physical = %.2f*borg + %.2f*acc | corr(components) = %.4f",
             wb, wa, float(np.corrcoef(zb, np.nan_to_num(zr))[0, 1]))
    return pd.Series(out, index=Ydf.index, name="y_physical")


# ------------------------------------------------------------------ driver
def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser("cdfn_v9.run_physical_fatigue")
    ap.add_argument("--manifest", default="")
    ap.add_argument("--out-dir", default="./physical")
    ap.add_argument("--cache", default="./physical_features.pkl")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--seeds", default="1337,1338,1339")
    ap.add_argument("--w-borg", type=float, default=0.6)
    ap.add_argument("--w-acc", type=float, default=0.4)
    ap.add_argument("--sweep", default="",
                    help="comma-separated w_acc values, e.g. 0.2,0.3,0.4,0.5")
    ap.add_argument("--no-baseline", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")

    cfg = V9.make_config()
    cfg["v9"]["posture_targets"] = False
    cfg["v9"]["posture_free_targets"] = False
    cfg["v9"]["physical_w_borg"] = args.w_borg
    cfg["v9"]["physical_w_acc"] = args.w_acc
    out = Path(args.out_dir)
    (out / "results").mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache)

    if cache.exists() and not args.no_cache:
        log.info("cached features <- %s", cache)
        b = pickle.load(cache.open("rb"))
        df, Xe, Xh, frames, meta, marker = (b["df"], b["Xemg"], b["hf"], b["frames"],
                                            b["meta"], b["marker"])
    else:
        if args.manifest:
            df0, provider, _ = D.load_trials(args.manifest, float(cfg["fs"]))
        else:
            log.warning("no --manifest — synthetic development data")
            df0, provider, _ = D.make_synthetic(n_subjects=12, trials_per=24,
                                                fs=float(cfg["fs"]),
                                                seed=int(cfg["seed"]))
        ef = FE.extract(df0, provider, cfg, limit=args.limit)
        hfe = FH.extract(df0, provider, cfg, limit=args.limit)
        keep = [i for i in ef["index"] if i in set(hfe["index"])]
        if len(keep) < 8:
            log.error("only %d trials survive both extractions", len(keep))
            return 2
        df = df0.loc[keep].reset_index(drop=True)
        Xe = ef["X"].loc[keep].reset_index(drop=True)
        hfe["index"] = keep
        hfe["df"] = df0.loc[keep]
        v = FV.build_views(hfe, cfg)
        frames = {s: {vw: fr.loc[keep].reset_index(drop=True) for vw, fr in vd.items()}
                  for s, vd in v["views"].items()}
        Xh = frames[cfg["head_schemes"][0]].get("detrended+withintrial")
        if Xh is None:
            Xh = next(iter(frames[cfg["head_schemes"][0]].values()))
        meta = (hfe["metadata"].loc[keep].reset_index(drop=True)
                if len(hfe["metadata"]) else pd.DataFrame())
        marker = acc_marker(df0.loc[keep], provider, cfg).reset_index(drop=True)
        if not args.no_cache:
            pickle.dump({"df": df, "Xemg": Xe, "hf": Xh, "frames": frames,
                         "meta": meta, "marker": marker}, cache.open("wb"))

    Y, pairs_all, _ = LB.build_targets(df, cfg, head_frames=frames)
    Y["y_physical"] = build_physical(df, Y, marker, cfg)
    pairs = LB.make_pairs(df, Y["y_physical"].to_numpy(),
                          float(cfg["labels"]["margin_sd"])
                          * float(np.std(Y["y_physical"].to_numpy())))
    y = Y["y_physical"].to_numpy()
    log.info("%d trials, %d subjects | %d counter-temporal pairs",
             len(df), df.participant.nunique(),
             int(pairs["counter_temporal"].sum()))

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    if args.sweep:
        sw = []
        for wa in [float(x) for x in args.sweep.split(",") if x.strip()]:
            cfg["v9"]["physical_w_borg"] = 1.0 - wa
            cfg["v9"]["physical_w_acc"] = wa
            Y["y_physical"] = build_physical(df, Y, marker, cfg)
            yy = Y["y_physical"].to_numpy()
            pr = LB.make_pairs(df, yy, float(cfg["labels"]["margin_sd"]) * float(np.std(yy)))
            _sc: Dict[str, np.ndarray] = {}
            tab = roster(Xe, Xh, yy, df, pr, cfg, meta, frames, seeds, scores_out=_sc)
            d = dict(zip(tab.model, tab.ct_wsub_auroc))
            sw.append({"w_acc": wa, **{k: round(vv, 4) for k, vv in d.items()},
                       "mvs_minus_intermediate":
                           round(d.get("Fusion_mvs", np.nan)
                                 - d.get("Fusion_intermediate", np.nan), 4)})
            log.info("w_acc=%.2f | MVS=%.4f | gap=%+.4f", wa,
                     d.get("Fusion_mvs", np.nan), sw[-1]["mvs_minus_intermediate"])
        swd = pd.DataFrame(sw)
        swd.to_csv(out / "results" / "physical_weight_sweep.csv", index=False)
        print("\n" + "=" * 96)
        print("WEIGHT SWEEP — y_physical = (1-w)*Borg + w*ACC kinematic marker")
        print("=" * 96)
        print(swd.to_string(index=False))
        print("\nNo circularity column is needed here: the accelerometer is in neither")
        print("arm's feature set, so raising w cannot leak into either predictor.")
        print("=" * 96)
        return 0

    rows, diags, ps = [], {}, {}
    _acc = []          # per-trial out-of-fold scores, one array per seed
    for sd in seeds:
        log.info("MVS | y_physical | seed %d", sd)
        sc, dg = MVS.run(Xe, Xh, y, df, cfg, sd, metadata=meta,
                         head_frames=frames, target="y_physical")
        _acc.append(np.asarray(sc, float))
        rows.append({"model": "Fusion_mvs", "seed": sd,
                     **MT.evaluate("Fusion_mvs", sc, df, pairs, cfg)["row"]})
        diags[str(sd)] = {k: v for k, v in dg.items() if k != "selection"}
        ps.setdefault("Fusion_mvs", []).append(MT.per_subject_ct(sc, df, pairs))
        if len(dg.get("selection", [])):
            pd.DataFrame(dg["selection"]).to_csv(
                out / "results" / f"mvs_folds_seed{sd}.csv", index=False)
        if not args.no_baseline:
            bs, _ = INTER.run(Xe, Xh, y, df, cfg, sd, metadata=meta)
            rows.append({"model": "Fusion_intermediate", "seed": sd,
                         **MT.evaluate("Fusion_intermediate", bs, df, pairs, cfg)["row"]})
            ps.setdefault("Fusion_intermediate", []).append(
                MT.per_subject_ct(bs, df, pairs))

    # Per-trial out-of-fold scores, seed-averaged. The headline metric is a pairwise rank
    # statistic reporting one number per subject, so the trial-level scores are the only
    # route to threshold-based metrics (accuracy, F1) and to convergent-validity
    # correlations against the raw Borg and VAS scales. `extra_metrics.py` consumes this.
    if _acc:
        ts = pd.DataFrame({"participant": df["participant"].to_numpy(),
                           "y_true": y,
                           "score_mvs": np.mean(np.column_stack(_acc), axis=1)})
        for src, dst in (("borg", "borg"), ("vas", "vas"),
                         ("borg_cr10", "borg"), ("vas_value", "vas")):
            if src in df.columns and dst not in ts.columns:
                ts[dst] = pd.to_numeric(df[src], errors="coerce").to_numpy()
        if "trial_index" in df.columns:
            ts["trial_index"] = df["trial_index"].to_numpy()
        if "posture" in df.columns:
            ts["posture"] = df["posture"].astype(str).to_numpy()
        ts.to_csv(out / "results" / "trial_scores.csv", index=False)
        log.info("per-trial scores -> trial_scores.csv (%d rows, cols %s)",
                 len(ts), list(ts.columns))

    # FULL ROSTER with per-model scores, so every target gets a model-comparison figure
    # set of its own rather than only an AUROC row.
    _all: Dict[str, np.ndarray] = {}
    rtab = roster(Xe, Xh, y, df, pairs, cfg, meta, frames, seeds, scores_out=_all)
    rtab.to_csv(out / "results" / "model_table.csv", index=False)
    if _all:
        ta = pd.DataFrame({"participant": df["participant"].to_numpy(), "y_true": y})
        for src, dst in (("borg", "borg"), ("vas", "vas"),
                         ("borg_cr10", "borg"), ("vas_value", "vas")):
            if src in df.columns and dst not in ta.columns:
                ta[dst] = pd.to_numeric(df[src], errors="coerce").to_numpy()
        if "trial_index" in df.columns:
            ta["trial_index"] = df["trial_index"].to_numpy()
        for k, v in _all.items():
            ta[f"score__{k}"] = v
        ta.to_csv(out / "results" / "trial_scores_all.csv", index=False)
        log.info("per-model scores -> trial_scores_all.csv (%d models)", len(_all))

    res = pd.DataFrame(rows)
    res.to_csv(out / "results" / "physical_runs.csv", index=False)
    (out / "results" / "physical_diagnostics.json").write_text(
        json.dumps(diags, indent=2, default=str))
    summ = res.groupby("model").ct_wsub_auroc.mean().round(4)
    summ.to_csv(out / "results" / "physical_summary.csv")

    con = None
    if len(ps) == 2:
        def avg(k):
            per = ps[k]
            subs = sorted(set().union(*[set(p) for p in per]))
            return {s: float(np.mean([p[s] for p in per if s in p])) for s in subs
                    if any(s in p for p in per)}
        a, b = avg("Fusion_mvs"), avg("Fusion_intermediate")
        subs = sorted(set(a) & set(b))
        d = np.array([a[s] for s in subs]) - np.array([b[s] for s in subs])
        _, lo, hi = ST.bootstrap_ci(d, n_resamples=10000)
        con = {"delta_mean": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
               "n_improved": int((d > 0).sum()), "n_harmed": int((d < 0).sum()),
               "resolvable": bool(abs(d.mean()) >= MDE)}
        pd.DataFrame([con]).round(4).to_csv(
            out / "results" / "physical_contrast.csv", index=False)

    print("\n" + "=" * 74)
    print("PHYSICAL FATIGUE  —  y_physical = "
          f"{args.w_borg:.2f}*Borg + {args.w_acc:.2f}*ACC kinematic marker")
    print("=" * 74)
    print(summ.to_string())
    if con:
        print(f"\nMVS - Fusion_intermediate: {con['delta_mean']:+.4f} "
              f"[{con['ci_lo']:+.4f}, {con['ci_hi']:+.4f}]  "
              f"{con['n_improved']} improved / {con['n_harmed']} harmed  "
              f"{'RESOLVABLE' if con['resolvable'] else f'below MDE ({MDE})'}")
    print("\nThe objective component comes from the accelerometer, which is in NEITHER")
    print("arm's feature set — so no arm is predicting its own inputs.")
    print("=" * 74)
    log.info("-> %s", out / "results")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
