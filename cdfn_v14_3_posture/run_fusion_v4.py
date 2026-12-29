"""Earlier fusion model v4 and its comparison table (not a pipeline stage).

run_pipeline_v7 imports build_table and ensemble from it.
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
from . import run_channel_fusion_v2 as V2
from . import run_span_vas as RV
from . import cfn4

log = logging.getLogger("run_fusion_v4")
OUT = ["VAS", "Borg"]
VARIANTS = {
    "v4": dict(temporal=True, residual=True),
    "v4_no_residual": dict(temporal=True, residual=False),
    "v4_no_temporal": dict(temporal=False, residual=True),
    "v4_eeg": dict(temporal=True, residual=True, sensors=["EEG"]),
    "v4_emg": dict(temporal=True, residual=True, sensors=["EMG"]),
}
ROWS = [  # key, label, inputs, fusion level, block
    ("mlp_eeg", "EEG only", "Signals", "—", "Basic models"),
    ("mlp_emg", "EMG only", "Signals", "—", None),
    ("mlp_early", "Early fusion", "Signals", "Feature", None),
    ("mlp_late", "Late fusion", "Signals", "Decision", None),
    ("tryon_cnn", "(Tryon and Trejos 2021)", "Signals", "Input", "Published EEG–EMG fusion models"),
    ("frfnet", "(Cao et al. 2026)", "Signals", "Intermediate", None),
    ("mehmood_dt", "(Mehmood et al. 2023)", "Signals", "Feature", None),
    ("ctx_logged", "Task context (no signals)", "Context", "—", "Reference without physiological signals"),
    ("v3", "Previous version (v3)", "Signals + context", "Intermediate", "Proposed model and ablations"),
    ("v4_eeg", "Proposed, EEG only", "Signals + context", "—", None),
    ("v4_emg", "Proposed, EMG only", "Signals + context", "—", None),
    ("v4_no_residual", "Proposed without context-residual coding", "Signals + context", "Intermediate", None),
    ("v4_no_temporal", "Proposed without temporal encoder", "Signals + context", "Intermediate", None),
    ("v4", "Proposed: context-residual temporal EEG–EMG fusion", "Signals + context", "Intermediate", None),
]
BASELINES = ["mlp_eeg", "mlp_emg", "mlp_early", "mlp_late", "tryon_cnn", "frfnet", "mehmood_dt"]
ABLATIONS = ["v3", "v4_eeg", "v4_emg", "v4_no_residual", "v4_no_temporal"]
EEG_BASE = 14   # per-window EEG features (no slopes)
EMG_BASE = 5    # per-window EMG features (no slopes)


# ================================================================== per-window features
def _per_window(path):
    from scipy import signal
    z = np.load(path, allow_pickle=True)
    fe, fm = float(np.asarray(z["fs_eeg"]).ravel()[0]), float(np.asarray(z["fs_emg"]).ravel()[0])
    eps = 1e-20
    # EEG [W, S, C]
    x = np.asarray(z["eeg"], float)
    x = signal.detrend(x - x.mean(axis=2, keepdims=True), axis=1, type="linear")
    f, P = signal.welch(x, fs=fe, nperseg=int(min(x.shape[1], 2 * fe)), axis=1)
    top = min(45.0, fe / 2 - 1)
    bands = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}
    bp = {b: P[:, (f >= lo) & (f < min(hi, top)), :].sum(1) for b, (lo, hi) in bands.items()}
    tm = (f >= 1) & (f < top)
    tot = P[:, tm, :].sum(1)
    pn = P[:, tm, :] / (tot[:, None, :] + eps)
    E = [np.log10(bp[b] + eps) for b in bands] + [bp[b] / (tot + eps) for b in bands] + [
        np.log10((bp["theta"] + eps) / (bp["alpha"] + eps)),
        np.log10((bp["theta"] + bp["alpha"] + eps) / (bp["beta"] + eps)),
        np.log10((bp["alpha"] + eps) / (bp["beta"] + eps)),
        -(pn * np.log(pn + eps)).sum(1) / np.log(max(tm.sum(), 2))]
    E = np.stack(E, -1)                                                    # [W, C, 14]
    # EMG [W, S, M]
    y = np.asarray(z["emg"], float)
    y = y - y.mean(axis=1, keepdims=True)
    lo, hi = 20.0, min(450.0, 0.45 * fm)
    if hi > lo + 10:
        y = signal.sosfiltfilt(signal.butter(4, [lo, hi], btype="band", fs=fm, output="sos"), y, axis=1)
    f2, P2 = signal.welch(y, fs=fm, nperseg=int(min(y.shape[1], max(256, fm // 2))), axis=1)
    m = (f2 >= lo) & (f2 <= hi)
    f2, P2 = f2[m], P2[:, m, :]
    t2 = P2.sum(1) + eps
    M = np.stack([np.log10(np.sqrt((y ** 2).mean(1)) + eps), np.log10(np.abs(np.diff(y, axis=1)).mean(1) + eps),
                  (f2[None, :, None] * P2).sum(1) / t2, f2[(np.cumsum(P2, 1) >= t2[:, None, :] / 2).argmax(1)],
                  np.log10(((P2 / f2[None, :, None]).sum(1) + eps) / ((P2 * f2[None, :, None] ** 5).sum(1) + eps))], -1)
    return E.astype(np.float32), M.astype(np.float32)                     # [W, C, 14], [W, M, 5]


def window_features(keys, root: Path, cache: Path, jobs: int):
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if list(z["keys"]) == [str(k) for k in keys]:
            log.info("window features loaded from %s", cache)
            return z["eeg"], z["emg"], z["wmask"]
    index = {}
    for q in root.rglob("*.npz"):
        index.setdefault(q.name, q)
    names = [Path(str(k).replace("\\", "/")).name for k in keys]
    files = [index.get(n if n.endswith(".npz") else n + ".npz") for n in names]
    miss = [n for n, f in zip(names, files) if f is None]
    if miss:
        raise SystemExit(f"{len(miss)} window files not found under {root} (e.g. {miss[:3]}); use --windows-root")
    log.info("computing per-window features for %d trials", len(files))
    if jobs > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            R = list(ex.map(_per_window, files, chunksize=8))
    else:
        R = [_per_window(f) for f in files]
    W = max(r[0].shape[0] for r in R)
    n = len(R)
    eeg = np.zeros((n, W) + R[0][0].shape[1:], np.float32)
    emg = np.zeros((n, W) + R[0][1].shape[1:], np.float32)
    wmask = np.zeros((n, W), bool)
    for i, (e, m) in enumerate(R):
        eeg[i, :len(e)], emg[i, :len(m)], wmask[i, :len(e)] = e, m, True
    np.savez(cache, keys=np.array([str(k) for k in keys]), eeg=eeg, emg=emg, wmask=wmask)
    return eeg, emg, wmask


def z_within_windows(X, wmask, s):
    """z-score each channel x feature within participant over all valid windows of that participant."""
    X = X.copy()
    for p in np.unique(s):
        i = s == p
        v = X[i][wmask[i]]                                                 # [n_windows, C, F]
        mu, sd = v.mean(0), v.std(0) + 1e-6
        X[i] = (X[i] - mu) / sd
    X[~wmask] = 0.0
    return np.nan_to_num(X).astype(np.float32)


# ================================================================== training
_G = {}


def _init(D, C):
    AB._torch().set_num_threads(1)
    _G.update(D=D, C=C)


def _task(v, p, seed):
    D, C = dict(_G["D"]), _G["C"]
    D["tr"] = np.where(D["s"] != p)[0]
    te = np.where(D["s"] == p)[0]
    t0 = time.time()
    net = cfn4.train(D, C, D["Y"], dict(V2.BASE, seed=int(seed)), dict(VARIANTS[v], ema=0.9))
    return v, p, seed, te, cfn4.predict(net, D, C, te), time.time() - t0


def ensemble(out, v, n, s):
    per_seed = {}
    for f in (out / "folds").glob(f"{v}__*.pkl"):
        r = pickle.load(open(f, "rb"))
        per_seed.setdefault(int(f.stem.split("__")[-1]), np.full((n, 2), np.nan))[r["te"]] = r["sc"]
    done = sorted(k for k, a in per_seed.items() if np.isfinite(a).all())
    if not done:
        return None, 0
    Z = [np.c_[RV.z_within(per_seed[k][:, 0], s), RV.z_within(per_seed[k][:, 1], s)] for k in done]
    return np.mean(Z, 0), len(done)


def build_table(out, D, S, members, primary="v4", rows_def=None, baselines=None, ablations=None, name="v4"):
    rows_def, baselines, ablations = rows_def or ROWS, baselines or BASELINES, ablations or ABLATIONS
    s, Y = D["s"], D["Y"]
    recs = []
    for j, r in enumerate(OUT):
        y = Y[j]
        per = {k: RV.per_subject(v[:, j], y, s)[0] for k, v in S.items()}
        rows, fam = [], {"baseline": [], "ablation": []}
        for key, label, inputs, level, block in rows_def:
            rec = {"rating": r, "key": key, "model": label, "inputs": inputs, "level": level, "block": block or ""}
            if key in per:
                lo, hi = RV.boot_ci(per[key].values)
                rec.update(auroc=per[key].mean(), lo=lo, hi=hi, gap15=RV.per_subject(S[key][:, j], y, s, gap=1.5)[0].mean())
                if key != primary and primary in per:
                    dm, dlo, dhi, nb, nn, p = RV.compare(per[primary], per[key])
                    rec.update(diff=dm, diff_lo=dlo, diff_hi=dhi, better=f"{nb}/{nn}", p_raw=p)
                    if key in baselines:
                        fam["baseline"].append(len(rows))
                    elif key in ablations:
                        fam["ablation"].append(len(rows))
                    else:
                        rec["p"] = p
            rows.append(rec)
        for ix in fam.values():
            if ix:
                for i, a in zip(ix, RV.holm([rows[i]["p_raw"] for i in ix])):
                    rows[i]["p"] = a
        recs += rows
    T = pd.DataFrame(recs)
    T.to_csv(out / f"table2_{name}.csv", index=False)
    f3 = lambda x: "—" if x is None or not np.isfinite(x) else f"{x:.3f}"
    md = [f"# Table 2 ({name}). Fatigue ranking in unseen workers", "",
          "| Model | Inputs | Fusion level | VAS AUROC [95% CI] | VAS gap ≥ 1.5 SD | VAS proposed − model | VAS p | "
          "Borg AUROC [95% CI] | Borg gap ≥ 1.5 SD | Borg proposed − model | Borg p |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, label, inputs, level, block in rows_def:
        if block:
            md.append(f"| *{block}* | | | | | | | | | | |")
        cells = []
        for r in OUT:
            x = T[(T.rating == r) & (T.key == key)].iloc[0]
            if not np.isfinite(x.get("auroc", np.nan)):
                cells += ["not run", "", "", ""]
                continue
            prim = key == primary
            cells += [f"{x.auroc:.3f} [{x.lo:.3f}, {x.hi:.3f}]", f3(x.gap15),
                      "—" if prim else f"{x['diff']:+.3f} ({x.better})", "—" if prim else RV.fp(x.get("p", np.nan))]
        md.append(f"| {'**' + label + '**' if key == primary else label} | {inputs} | {level} | " + " | ".join(cells) + " |")
    md += ["", f"Proposed models: ensembles of {members} networks. p = Wilcoxon signed-rank on per-worker AUROC; Holm across "
               "the 7 baselines and, separately, across the ablations and earlier versions; task context unadjusted."]
    text = "\n".join(md)
    (out / f"table2_{name}.md").write_text(text, encoding="utf-8")
    print("\n" + text + f"\n\n-> {out / f'table2_{name}.md'}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser("run_fusion_v4")
    ap.add_argument("--channel-dir", default="./channel_fusion")
    ap.add_argument("--windows-root", default="cdfn_v9_data")
    ap.add_argument("--plain", default="./baselines_plain/scores_plain.csv")
    ap.add_argument("--v3", default="./fusion_v3/scores_v3.csv")
    ap.add_argument("--out-dir", default="./fusion_v4")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--seeds", default=",".join(str(1337 + i) for i in range(30)))
    ap.add_argument("--jobs", type=int, default=0)
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, datefmt="%H:%M:%S", format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    out = Path(args.out_dir)
    (out / "folds").mkdir(parents=True, exist_ok=True)
    jobs = args.jobs if args.jobs > 0 else max((os.cpu_count() or 2) - 1, 1)
    d, D, C, acts, electrodes = V2.load(Path(args.channel_dir))
    keys = d["trial_key"].astype(str).to_numpy()
    eeg, emg, wmask = window_features(keys, Path(args.windows_root), out / "window_features.npz", jobs)
    D["EEGw"], D["EMGw"], D["wmask"] = z_within_windows(eeg, wmask, D["s"]), z_within_windows(emg, wmask, D["s"]), wmask
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    seeds = [int(x) for x in args.seeds.split(",")]
    if not args.report_only:
        todo = [(v, p, sd) for v in variants for sd in seeds for p in np.unique(D["s"])
                if not (out / "folds" / f"{v}__{p}__{sd}.pkl").exists()]
        log.info("variants %s, %d seeds: %d trainings on %d processes", variants, len(seeds), len(todo), jobs)
        if todo:
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor, as_completed
            t0 = time.time()
            with ProcessPoolExecutor(max_workers=jobs, mp_context=mp.get_context("spawn"), initializer=_init,
                                     initargs=(D, C)) as ex:
                for k, fu in enumerate(as_completed([ex.submit(_task, *t) for t in todo]), 1):
                    v, p, sd, te, sc, sec = fu.result()
                    pickle.dump({"te": te, "sc": sc}, open(out / "folds" / f"{v}__{p}__{sd}.pkl", "wb"))
                    el = (time.time() - t0) / 60
                    if k % 20 == 0 or k == len(todo):
                        log.info("%d/%d trainings, %.0f min, ~%.0f min left", k, len(todo), el, el / k * (len(todo) - k))
    n, s = len(D["s"]), D["s"]
    S, members = {}, {}
    sdf = pd.DataFrame({"participant": s, "trial_key": keys, "y_VAS": D["Y"][0], "y_Borg": D["Y"][1]})
    for v in VARIANTS:
        sc, k = ensemble(out, v, n, s)
        if sc is not None:
            S[v], members[v] = sc, k
            sdf[f"score__{v}__VAS"], sdf[f"score__{v}__Borg"] = sc[:, 0], sc[:, 1]
    sdf.to_csv(out / "scores_v4.csv", index=False)
    S["ctx_logged"] = np.c_[d["score__ctx_logged__VAS"], d["score__ctx_logged__Borg"]]
    for f, cols in ((Path(args.plain), BASELINES), (Path(args.v3), ["v3"])):
        if f.exists():
            q = pd.read_csv(f)
            if (q["trial_key"].astype(str).to_numpy() == keys).all():
                for m in cols:
                    if f"score__{m}__VAS" in q:
                        S[m] = np.c_[q[f"score__{m}__VAS"], q[f"score__{m}__Borg"]]
    log.info("ensemble members: %s", members)
    build_table(out, D, S, members.get("v4", 0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
