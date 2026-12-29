"""Earlier channel-fusion model, version 2 (not a pipeline stage).

run_pipeline_v7 and run_fusion_v4-v6 import BASE and load (trial table and task context) from it.
"""
from __future__ import annotations

import argparse
import logging
import os
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import ablate_span as AB
from . import run_channel_fusion as RCF
from . import run_span_vas as RV
from . import cfn2

log = logging.getLogger("run_channel_fusion_v2")
OUT = ["VAS", "Borg"]
MUSCLES = RCF.MUSCLES
VARIANTS = {
    "v2": dict(task=True, balanced=True, ema=0.9),
    "v2_no_task": dict(task=False, balanced=True, ema=0.9),
    "v2_no_bal": dict(task=True, balanced=False, ema=0.9),
    "v2_no_ema": dict(task=True, balanced=True, ema=0.0),
    "v2_eeg": dict(task=True, balanced=True, ema=0.9, sensors=["EEG"]),
    "v2_emg": dict(task=True, balanced=True, ema=0.9, sensors=["EMG"]),
    "v1": dict(task=False, balanced=False, ema=0.0),          # current model, same code: control + ensemble-size check
}
LABEL = {"v2": "Proposed v2: task-conditioned channel fusion + fatigue memory",
         "v2_no_task": "v2 without task conditioning", "v2_no_bal": "v2 without balanced loss",
         "v2_no_ema": "v2 without weight averaging", "v2_eeg": "v2, EEG only", "v2_emg": "v2, EMG only",
         "v1": "v1 rerun in this script (same seeds as v2)",
         "fusion": "Proposed v1 (current)", "eeg": "EEG only (v1)", "emg": "EMG only (v1)", "early": "Early fusion",
         "late": "Late fusion", "xgb_ctx": "XGBoost (signals + context)", "prev_fusion": "SPAN (with context and memory)",
         "tryon_cnn": "Tryon and Trejos 2021", "frfnet": "Cao et al. 2026", "mehmood_dt": "Mehmood et al. 2023",
         "ctx_logged": "Task context (no signals)"}
COMPARATORS = ["fusion", "late", "early", "eeg", "emg", "xgb_ctx", "prev_fusion", "tryon_cnn", "frfnet", "mehmood_dt",
               "ctx_logged"]
BASE = dict(embed_dim=16, hidden=32, dropout=0.3, weight_decay=1e-3, lr=3e-3, adv_weight=0.3, inner_val_subjects=5,
            epochs_accum=500, patience_accum=12)


def load(channel_dir: Path):
    z = np.load(channel_dir / "channel_features.npz", allow_pickle=True)
    d = pd.read_csv(channel_dir / "scores_channel.csv")
    if not (d["trial_key"].astype(str).to_numpy() == z["keys"].astype(str)).all():
        raise SystemExit("channel_features.npz and scores_channel.csv list the trials in different orders")
    s = d["participant"].astype(str).to_numpy()
    acts = sorted(d["activity"].astype(str).unique())
    act = np.array([acts.index(a) for a in d["activity"].astype(str)])
    exo01 = (d["exo"].astype(str) == "with").astype(float).to_numpy()
    tmin = d["start_min"].to_numpy(float)
    order = [np.where(s == p)[0][np.argsort(tmin[s == p], kind="stable")] for p in np.unique(s)]
    rep = np.zeros(len(s))
    for idx in order:
        rep[idx] = RCF.run_position(idx, act, exo01)
    C = RCF.context_matrix(np.eye(len(acts))[act], exo01, rep, tmin, order)
    EMG, EEG = RCF.z_tokens(z["emg"], s), RCF.z_tokens(z["eeg"], s)
    D = dict(X=np.c_[EMG.reshape(len(s), -1), EEG.reshape(len(s), -1)], EMG=EMG, EEG=EEG,
             Y=[d["y_VAS"].to_numpy(float), d["y_Borg"].to_numpy(float)], s=s, act=act, exo01=exo01, tmin=tmin,
             order=order)
    electrodes = [str(e) for e in z["electrodes"]] if "electrodes" in z.files else [f"EEG{i + 1}" for i in range(EEG.shape[1])]
    return d, D, C, acts, electrodes


_G = {}


def _init(D, C):
    AB._torch().set_num_threads(1)
    _G.update(D=D, C=C)


def _task(v, p, seed):
    D, C = dict(_G["D"]), _G["C"]
    D["tr"] = np.where(D["s"] != p)[0]
    te = np.where(D["s"] == p)[0]
    t0 = time.time()
    net = cfn2.train(D, C, D["Y"], dict(BASE, seed=int(seed)), VARIANTS[v])
    sc, att = cfn2.predict(net, D, C, te)
    return v, p, seed, te, sc, att, bool(net.kept_training), time.time() - t0


def report(out: Path, d, D, acts, electrodes, published: Path):
    s, Y = D["s"], D["Y"]
    S = {}
    f = out / "scores_v2.csv"
    if f.exists():
        q = pd.read_csv(f)
        for v in VARIANTS:
            if f"score__{v}__VAS" in q:
                S[v] = np.c_[q[f"score__{v}__VAS"], q[f"score__{v}__Borg"]]
    for m in ("fusion", "early", "eeg", "emg", "xgb_ctx", "prev_fusion", "ctx_logged"):
        if f"score__{m}__VAS" in d:
            S[m] = np.c_[d[f"score__{m}__VAS"], d[f"score__{m}__Borg"]]
    if "eeg" in S and "emg" in S:
        S["late"] = np.c_[[(RV.z_within(S["eeg"][:, j], s) + RV.z_within(S["emg"][:, j], s)) / 2 for j in range(2)]].T
    if published.exists():
        pub = pd.read_csv(published)
        if (pub["trial_key"].astype(str).to_numpy() == d["trial_key"].astype(str).to_numpy()).all():
            for m in ("tryon_cnn", "frfnet", "mehmood_dt"):
                if f"score__{m}__VAS" in pub:
                    S[m] = np.c_[pub[f"score__{m}__VAS"], pub[f"score__{m}__Borg"]]
    S = {k: v for k, v in S.items() if np.isfinite(v).all()}
    md = ["# Proposed model v2: task-conditioned channel fusion + fatigue memory", "",
          "AUROC = Eq. (10) (pairs >= 0.6 SD, participants with >= 3 pairs), participant-bootstrap 95% CI; gap = pairs "
          ">= 1.5 SD. Comparison models are the saved scores of the earlier runs (not retrained).", ""]
    for j, r in enumerate(OUT):
        y = Y[j]
        per = {m: RV.per_subject(v[:, j], y, s)[0] for m, v in S.items()}
        md += [f"## {r}", "", "| Model | AUROC [95% CI] | Gap >= 1.5 SD |", "|---|---|---|"]
        for m in sorted(per, key=lambda k: -per[k].mean()):
            lo, hi = RV.boot_ci(per[m].values)
            md.append(f"| {'**' + LABEL.get(m, m) + '**' if m == 'v2' else LABEL.get(m, m)} | {per[m].mean():.3f} "
                      f"[{lo:.3f}, {hi:.3f}] | {RV.per_subject(S[m][:, j], y, s, gap=1.5)[0].mean():.3f} |")
        if "v2" in per:
            for title, group in (("v2 minus the comparison models (Holm across these)", [m for m in COMPARATORS if m in per]),
                                 ("v2 minus its own variants (Holm across these)", [m for m in VARIANTS if m in per and m != "v2"])):
                rows, ps = [], []
                for o in group:
                    dm, lo, hi, nb, nn, p = RV.compare(per["v2"], per[o])
                    rows.append((LABEL.get(o, o), dm, lo, hi, f"{nb}/{nn}", p))
                    ps.append(p)
                if not rows:
                    continue
                md += ["", f"**{title} ({r})**", "", "| Model | Difference [95% CI] | v2 better | p (raw) | p (Holm) |",
                       "|---|---|---|---|---|"]
                md += [f"| {a} | {b:+.3f} [{c:+.3f}, {e:+.3f}] | {g} | {RV.fp(p)} | {RV.fp(q)} |"
                       for (a, b, c, e, g, p), q in zip(rows, RV.holm(ps))]
        thr = 0.6 * np.std(y)
        kinds = ["same activity + EXO", "same activity, other EXO", "other activity"]
        res = {m: {k: [] for k in kinds} for m in S}
        for p in np.unique(s):
            i = np.where(s == p)[0]
            a, b = np.nonzero(y[i][:, None] - y[i][None, :] >= thr)
            ia, ib = i[a], i[b]
            typ = np.where((D["act"][ia] == D["act"][ib]) & (D["exo01"][ia] == D["exo01"][ib]), kinds[0],
                           np.where(D["act"][ia] == D["act"][ib], kinds[1], kinds[2]))
            for k in kinds:
                mm = typ == k
                if mm.sum():
                    for name, v in S.items():
                        res[name][k].append(np.mean((v[ia[mm], j] > v[ib[mm], j]) + 0.5 * (v[ia[mm], j] == v[ib[mm], j])))
        md += ["", f"Pair types ({r}):", "", "| Model | " + " | ".join(kinds) + " |", "|---|---|---|---|"]
        md += [f"| {LABEL.get(m, m)} | " + " | ".join(f"{np.mean(res[m][k]):.3f}" for k in kinds) + " |" for m in S]
        md.append("")
    ef = out / "ensemble_size.csv"
    if ef.exists():
        E = pd.read_csv(ef)
        md += ["", "## AUROC against the number of averaged networks (first k seeds)", "",
               "| Variant | k | VAS | Borg |", "|---|---|---|---|"]
        md += [f"| {LABEL.get(r.variant, r.variant)} | {int(r.k)} | {r.VAS:.3f} | {r.Borg:.3f} |" for r in E.itertuples()]
        md.append("")
    kf = out / "kept_v2.csv"
    if kf.exists():
        k = pd.read_csv(kf).groupby("variant").kept.mean()
        md.append("Share of trainings where the signals improved inner-validation workers beyond the context start: "
                  + ", ".join(f"{LABEL.get(a, a)} {b:.0%}" for a, b in k.items()))
    mf = out / "task_channel_map.csv"
    if mf.exists():
        M = pd.read_csv(mf, index_col=0)
        md += ["", "## Task x channel attention of v2 (mean over held-out trials; uniform = "
                   f"{1 / len(MUSCLES):.2f} per muscle, {1 / len(electrodes):.2f} per electrode)", "",
               "Top 3 muscles and electrodes per activity:", ""]
        for a in M.index:
            row = M.loc[a]
            mu = row[[c for c in M.columns if c.startswith("EMG:")]].sort_values(ascending=False)[:3]
            el = row[[c for c in M.columns if c.startswith("EEG:")]].sort_values(ascending=False)[:3]
            md.append(f"- {a}: " + ", ".join(f"{c[4:]} {x:.2f}" for c, x in mu.items()) + " | "
                      + ", ".join(f"{c[4:]} {x:.2f}" for c, x in el.items()))
    text = "\n".join(md)
    (out / "results_v2.md").write_text(text, encoding="utf-8")
    print("\n" + text + f"\n\n-> {out / 'results_v2.md'}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser("run_channel_fusion_v2")
    ap.add_argument("--channel-dir", default="./channel_fusion")
    ap.add_argument("--published", default="./paper_table/scores_published.csv")
    ap.add_argument("--out-dir", default="./channel_fusion_v2")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--seeds", default=",".join(str(1337 + i) for i in range(10)))
    ap.add_argument("--jobs", type=int, default=0)
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, datefmt="%H:%M:%S", format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    out = Path(args.out_dir)
    (out / "folds").mkdir(parents=True, exist_ok=True)
    d, D, C, acts, electrodes = load(Path(args.channel_dir))
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    bad = [v for v in variants if v not in VARIANTS]
    if bad:
        raise SystemExit(f"unknown variant(s) {bad}; choose from {list(VARIANTS)}")
    seeds = [int(x) for x in args.seeds.split(",")]
    if not args.report_only:
        todo = [(v, p, sd) for v in variants for p in np.unique(D["s"]) for sd in seeds
                if not (out / "folds" / f"{v}__{p}__{sd}.pkl").exists()]
        jobs = args.jobs if args.jobs > 0 else max((os.cpu_count() or 2) - 1, 1)
        log.info("%d trials, %d workers; variants %s; %d seeds; %d trainings on %d processes", len(D["s"]),
                 len(np.unique(D["s"])), variants, len(seeds), len(todo), jobs)
        t0, k = time.time(), 0
        if todo:
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor, as_completed
            with ProcessPoolExecutor(max_workers=jobs, mp_context=mp.get_context("spawn"), initializer=_init,
                                     initargs=(D, C)) as ex:
                for fu in as_completed([ex.submit(_task, *t) for t in todo]):
                    v, p, sd, te, sc, att, kept, sec = fu.result()
                    pickle.dump({"te": te, "sc": sc, "att": att, "kept": kept},
                                open(out / "folds" / f"{v}__{p}__{sd}.pkl", "wb"))
                    k += 1
                    el = (time.time() - t0) / 60
                    log.info("%s %s seed %s (%.0f s) | %d/%d, %.0f min, ~%.0f min left", v, p, sd, sec, k, len(todo),
                             el, el / k * (len(todo) - k))
    # assemble
    n = len(D["s"])
    sdf = pd.DataFrame({"participant": D["s"], "trial_key": d["trial_key"], "activity": d["activity"], "exo": d["exo"],
                        "y_VAS": D["Y"][0], "y_Borg": D["Y"][1]})
    kept, att_rows, ens = [], [], []
    for v in VARIANTS:
        acc, cnt = np.zeros((n, 2)), np.zeros(n)
        per_seed = {}
        for f in (out / "folds").glob(f"{v}__*.pkl"):
            r = pickle.load(open(f, "rb"))
            acc[r["te"]] += r["sc"]
            cnt[r["te"]] += 1
            sd = int(f.stem.split("__")[-1])
            per_seed.setdefault(sd, np.full((n, 2), np.nan))[r["te"]] = r["sc"]
            kept.append({"variant": v, "kept": r["kept"]})
            if v == "v2":
                for i, t in enumerate(r["te"]):
                    row = {"activity": d["activity"].iloc[t]}
                    if "EMG" in r["att"]:
                        row.update({f"EMG:{m}": a for m, a in zip(MUSCLES, r["att"]["EMG"][i])})
                    if "EEG" in r["att"]:
                        row.update({f"EEG:{e}": a for e, a in zip(electrodes, r["att"]["EEG"][i])})
                    att_rows.append(row)
        complete = sorted(k for k, a in per_seed.items() if np.isfinite(a).all())
        for k in [x for x in (1, 2, 5, 10, 20, 30, 50) if x <= len(complete)]:
            sc = np.mean([per_seed[x] for x in complete[:k]], 0)
            ens.append({"variant": v, "k": k, **{r: RV.per_subject(sc[:, j], D["Y"][j], D["s"])[0].mean()
                                                  for j, r in enumerate(OUT)}})
        if (cnt > 0).all():
            sdf[f"score__{v}__VAS"], sdf[f"score__{v}__Borg"] = acc[:, 0] / cnt, acc[:, 1] / cnt
        elif cnt.any():
            log.info("%s: %d of %d trials scored so far (not reported yet)", v, int((cnt > 0).sum()), n)
    sdf.to_csv(out / "scores_v2.csv", index=False)
    pd.DataFrame(kept).to_csv(out / "kept_v2.csv", index=False)
    if ens:
        pd.DataFrame(ens).to_csv(out / "ensemble_size.csv", index=False)
    if att_rows:
        pd.DataFrame(att_rows).groupby("activity").mean().to_csv(out / "task_channel_map.csv")
    report(out, d, D, acts, electrodes, Path(args.published))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
