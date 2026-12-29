"""Preprocessing steps 1-3 of stage 4 (raw trials, MVIC references, EEG cleaning, whole-trial features).

Called by run_preprocessing with --data-only; see that module for the method. The training part of this module
(the cfn4 network of an earlier model version) is not used by TEEM.
Outputs (--out-dir, default ./pipeline_v7): trial_features_v7.npz, emg_channel_order.csv, mvic_report.md,
mvic_references.csv, data_report.md.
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

from . import cfn4
from . import raw_trials as RT
from . import run_channel_fusion_v2 as V2
from . import run_fusion_v4 as R4
from . import run_fusion_v5 as R5
from . import run_fusion_v6 as R6

log = logging.getLogger("run_pipeline_v7")
N_SEG = 5
EEG_CH = ["AF3", "F7", "F3", "FC5", "T7", "P7", "O1", "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"]
NEIGH = {"AF3": ["F3", "F7", "AF4"], "F7": ["AF3", "F3", "FC5"], "F3": ["AF3", "F7", "FC5", "F4"],
         "FC5": ["F7", "F3", "T7"], "T7": ["FC5", "P7"], "P7": ["T7", "O1"], "O1": ["P7", "O2"], "O2": ["O1", "P8"],
         "P8": ["O2", "T8"], "T8": ["P8", "FC6"], "FC6": ["T8", "F4", "F8"], "F4": ["F3", "F8", "FC6", "AF4"],
         "F8": ["F4", "FC6", "AF4"], "AF4": ["AF3", "F4", "F8"]}
VARIANTS = {
    "v7": dict(temporal=True, residual=True),
    "v7_emg": dict(temporal=True, residual=True, sensors=["EMG"]),
    "v7_eeg": dict(temporal=True, residual=True, sensors=["EEG"]),
}
ROWS = [
    ("mlp_eeg", "EEG only", "Signals", "—", "Basic models"),
    ("mlp_emg", "EMG only", "Signals", "—", None),
    ("mlp_early", "Early fusion", "Signals", "Feature", None),
    ("mlp_late", "Late fusion", "Signals", "Decision", None),
    ("tryon_cnn", "(Tryon and Trejos 2021)", "Signals", "Input", "Published EEG–EMG fusion models"),
    ("frfnet", "(Cao et al. 2026)", "Signals", "Intermediate", None),
    ("mehmood_dt", "(Mehmood et al. 2023)", "Signals", "Feature", None),
    ("ctx_logged", "Task context (no signals)", "Context", "—", "Reference without physiological signals"),
    ("v5", "Previous version (v5)", "Signals + context", "Intermediate", "Proposed model"),
    ("v7_eeg", "Proposed, EEG only", "Signals + context", "—", None),
    ("v7_emg", "Proposed, EMG only", "Signals + context", "—", None),
    ("v7", "Proposed: cleaned %MVIC EMG + cleaned EEG fusion", "Signals + context", "Intermediate", None),
]
BASELINES = R5.BASELINES
ABLATIONS = ["v5", "v7_eeg", "v7_emg"]


# ================================================================== EEG reading and cleaning
def load_eeg_cq(path):
    df = pd.read_csv(path, low_memory=False)
    cols = {c.lower(): c for c in df.columns}
    cmap = RT.find_eeg_columns(df.columns, EEG_CH)
    missing = [c for c in EEG_CH if c not in cmap]
    if missing:
        raise ValueError(f"EEG channels not found: {missing}")
    X = np.column_stack([pd.to_numeric(df[cmap[c]], errors="coerce") for c in EEG_CH]).astype(float)
    cq = np.column_stack([pd.to_numeric(df[cols[f"cq.{c.lower()}"]], errors="coerce") if f"cq.{c.lower()}" in cols
                          else np.full(len(df), np.nan) for c in EEG_CH]).astype(float)
    t = pd.to_numeric(df[cols["latency__desc"]], errors="coerce").to_numpy(float) if "latency__desc" in cols else None
    fs = RT.infer_fs(t, 128.0) if t is not None else 128.0
    return X, cq, fs


def clean_eeg(X, cq, fs):
    """-> cleaned EEG [T, 14] (NaN for channels that could not be repaired), info."""
    from scipy import signal
    X = pd.DataFrame(X).interpolate(limit_direction="both").to_numpy(float)
    X = signal.sosfiltfilt(signal.butter(4, [1.0, min(45.0, 0.45 * fs)], btype="band", fs=fs, output="sos"), X, axis=0)
    cqm = np.nanmean(cq, 0) if np.isfinite(cq).any() else np.full(X.shape[1], 4.0)
    lv = np.log(X.var(0) + 1e-12)
    med = np.median(lv)
    mad = np.median(np.abs(lv - med)) * 1.4826 + 1e-6
    bad = (np.nan_to_num(cqm, nan=4.0) < 2.0) | (np.abs(lv - med) / mad > 3.0)
    good = ~bad
    Y = X.copy()
    for j, c in enumerate(EEG_CH):
        if bad[j]:
            nb = [EEG_CH.index(n) for n in NEIGH[c] if good[EEG_CH.index(n)]]
            Y[:, j] = X[:, nb].mean(1) if nb else np.nan
    if good.sum() > 0:
        Y = Y - Y[:, good].mean(1, keepdims=True)                                   # CAR over good channels
    return Y, {"bad": bad, "contact": cqm, "usable": good.sum() >= len(EEG_CH) / 2}


def eeg_part_features(Y, fs):
    """Features [14, 14] of one progress part from clean 2-s frames (artifact frames excluded)."""
    from scipy import signal
    eps = 1e-20
    n = int(2 * fs)
    frames = [Y[i:i + n] for i in range(0, max(len(Y) - n, 0) + 1, n)] or [Y]
    ok = np.isfinite(Y).all(0)
    ptp = np.array([np.ptp(fr[:, ok], 0) if ok.any() else np.zeros(1) for fr in frames])
    medp = np.median(ptp, 0) if len(ptp) else np.ones(1)
    keep = [(p <= np.maximum(250.0, 0)) .all() and (p <= 5 * medp).all() for p in ptp] if ok.any() else [True] * len(frames)
    if sum(keep) < max(1, len(frames) // 3):                                       # too few clean frames: keep all
        keep = [True] * len(frames)
    top = min(45.0, fs / 2 - 1)
    logs, specs = [], []
    for fr, k in zip(frames, keep):
        if not k:
            continue
        f, P = signal.welch(signal.detrend(np.nan_to_num(fr), axis=0), fs=fs, nperseg=int(min(len(fr), n)), axis=0)
        specs.append(P)
        logs.append([np.log10(P[(f >= a) & (f < min(b, top))].sum(0) + eps) for a, b in R5.BANDS.values()])
    lp = np.median(np.array(logs), 0)
    bp = 10 ** lp
    tm = (f >= 1) & (f < top)
    Pm = np.median(np.array(specs), 0)[tm]
    tot = bp.sum(0)
    pn = Pm / (Pm.sum(0) + eps)
    th, al, be = bp[1], bp[2], bp[3]
    F = np.vstack([lp, bp / (tot + eps), np.log10((th + eps) / (al + eps)), np.log10((th + al + eps) / (be + eps)),
                   np.log10((al + eps) / (be + eps)), -(pn * np.log(pn + eps)).sum(0) / np.log(max(tm.sum(), 2))]).T
    F[~ok] = np.nan
    return F.astype(np.float32), float(np.mean(keep))


def trial_features_v7(eeg_path, emg_path):
    from scipy import signal
    try:
        Xe, cq, fe = load_eeg_cq(Path(eeg_path))
        m = RT.load_emg(Path(emg_path))
        if m is None:
            return {"error": "EMG unreadable"}
        Xm, _, fm = m
        Xm = np.nan_to_num(np.asarray(Xm, float))
        de, dm = len(Xe) / fe, len(Xm) / fm
        dur = min(de, dm)
        if dur < 2.0:
            return {"error": "shorter than 2 s"}
        Xe, cq, Xm = Xe[:int(dur * fe)], cq[:int(dur * fe)], Xm[:int(dur * fm)]
        Ye, info = clean_eeg(Xe, cq, fe)
        Xm = Xm - Xm.mean(0, keepdims=True)
        Xm = signal.sosfiltfilt(signal.butter(4, [20.0, min(450.0, 0.45 * fm)], btype="band", fs=fm, output="sos"), Xm, axis=0)
        if fm > 130:
            b, a = signal.iirnotch(60.0, 30.0, fs=fm)
            Xm = signal.filtfilt(b, a, Xm, axis=0)
        E, M, envs, kept = [], [], [], []
        for k in range(N_SEG):
            a0, a1 = int(k * len(Ye) / N_SEG), int((k + 1) * len(Ye) / N_SEG)
            b0, b1 = int(k * len(Xm) / N_SEG), int((k + 1) * len(Xm) / N_SEG)
            fe_, kk = eeg_part_features(Ye[a0:a1], fe)
            E.append(fe_)
            kept.append(kk)
            f_, env = R5._emg_part(Xm[b0:b1], fm)
            M.append(f_)
            envs.append(env)
        return {"eeg": np.stack(E), "emg": np.stack(M), "env": envs, "dur": dur, "dur_eeg": de, "dur_emg": dm,
                "bad": info["bad"], "contact": info["contact"], "eeg_usable": info["usable"], "kept": float(np.mean(kept)),
                "n_muscles": Xm.shape[1], "emg_labels": RT.emg_sensor_labels(Path(emg_path))}
    except Exception as ex:
        return {"error": f"{type(ex).__name__}: {ex}"}


def extract_v7(keys, s, acts, args, out: Path, jobs):
    cache = out / "trial_features_v7.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if list(z["keys"]) == [str(k) for k in keys]:
            log.info("features loaded from %s", cache)
            return z["eeg"], z["emg"], z["ok"], z["eeg_ok"]
    paths, miss = R5.locate(keys, s, Path(args.manifest), Path(args.raw_root))
    todo = [(i, p) for i, p in enumerate(paths) if p[0] is not None and p[1] is not None]
    R = [None] * len(keys)
    t0 = time.time()
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        for n, (i, r) in enumerate(zip([i for i, _ in todo], ex.map(_tf, [p for _, p in todo], chunksize=4)), 1):
            R[i] = r
            if n % 100 == 0 or n == len(todo):
                log.info("read %d/%d trials (%.0f min)", n, len(todo), (time.time() - t0) / 60)
    good = [r for r in R if r is not None and "error" not in r]
    eeg = np.full((len(keys), N_SEG, len(EEG_CH), len(R5.EEG_FEATS)), np.nan, np.float32)
    emg = np.zeros((len(keys), N_SEG, 10, len(R5.EMG_FEATS)), np.float32)
    ok = np.zeros(len(keys), bool)
    eeg_ok = np.zeros(len(keys), bool)
    floor = {}
    for p in np.unique(s):
        rows = [i for i in np.where(s == p)[0] if R[i] is not None and "error" not in R[i]]
        if rows:
            floor[p] = 2.0 * np.percentile(np.vstack([np.vstack(R[i]["env"]) for i in rows]), 5, 0)
    for i, r in enumerate(R):
        if r is None or "error" in r or r["n_muscles"] != 10:
            continue
        eeg[i], emg[i], ok[i], eeg_ok[i] = r["eeg"], r["emg"], True, r["eeg_usable"]
        for k in range(N_SEG):
            emg[i, k, :, 4] = (r["env"][k] < floor[s[i]][None, :]).mean(0)
    # report
    bad = np.array([r["bad"] for r in good])
    contact = np.array([r["contact"] for r in good])
    kept = np.array([r["kept"] for r in good])
    acts_good = np.array([acts[i] for i, r in enumerate(R) if r is not None and "error" not in r])
    md = ["# Data report (pipeline v7)", "",
          f"- trials: {len(keys)}; raw files found: {len(todo)}; read: {int(ok.sum())}; EEG usable (at least half of "
          f"the channels good): {int(eeg_ok.sum())}",
          f"- task duration (s): median {np.median([r['dur'] for r in good]):.1f}; EEG minus EMG duration: median "
          f"{np.median([r['dur_eeg'] - r['dur_emg'] for r in good]):+.1f} s", "",
          "## EEG channel quality (share of trials in which the channel was bad and repaired or left out)", "",
          "| " + " | ".join(EEG_CH) + " |", "|" + "---|" * len(EEG_CH),
          "| " + " | ".join(f"{x:.0%}" for x in bad.mean(0)) + " |", "",
          "Mean Emotiv contact quality (0-4): " + ", ".join(f"{c} {x:.1f}" for c, x in zip(EEG_CH, np.nanmean(contact, 0))), "",
          "## Share of 2-s EEG frames kept after artifact removal, by activity", ""]
    md += [f"- {a}: {kept[acts_good == a].mean():.0%}" for a in sorted(set(acts_good))]
    errs = [(keys[i], r["error"]) for i, r in enumerate(R) if r is not None and "error" in r]
    if errs:
        md += ["", f"Unreadable trials ({len(errs)}): " + "; ".join(f"{k} ({e})" for k, e in errs[:10])]
    (out / "data_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    np.savez(cache, keys=np.array([str(k) for k in keys]), eeg=eeg, emg=emg, ok=ok, eeg_ok=eeg_ok,
             emg_labels=np.array([("|".join(R[i]["emg_labels"]) if R[i] is not None and "error" not in R[i] else "")
                                  for i in range(len(keys))]))
    return eeg, emg, ok, eeg_ok


def _tf(p):
    return trial_features_v7(*p)


def standardise_eeg(eeg, s):
    """z-score within participant over all parts; missing channels (NaN) -> 0 after scaling."""
    X = eeg.copy()
    for p in np.unique(s):
        i = s == p
        v = X[i]
        mu = np.nanmean(v, (0, 1))
        sd = np.nanstd(v, (0, 1)) + 1e-6
        X[i] = (v - mu) / sd
    return np.nan_to_num(X).astype(np.float32)


# ================================================================== training
_G = {}


def _init(D, C):
    from . import ablate_span as AB
    AB._torch().set_num_threads(1)
    _G.update(D=D, C=C)


def _task(v, p, seed):
    D, C = dict(_G["D"]), _G["C"]
    D["tr"] = np.where(D["s"] != p)[0]
    te = np.where(D["s"] == p)[0]
    t0 = time.time()
    net = cfn4.train(D, C, D["Y"], dict(V2.BASE, seed=int(seed)), dict(VARIANTS[v], ema=0.9))
    return v, p, seed, te, cfn4.predict(net, D, C, te), time.time() - t0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser("run_pipeline_v7")
    ap.add_argument("--channel-dir", default="./channel_fusion")
    ap.add_argument("--manifest", default="cdfn_v9_data/v9_manifest.csv")
    ap.add_argument("--raw-root", default="Raw Dataset")
    ap.add_argument("--mvic-folder", default="MVIC")
    ap.add_argument("--v5-dir", default="./fusion_v5")
    ap.add_argument("--plain", default="./baselines_plain/scores_plain.csv")
    ap.add_argument("--out-dir", default="./pipeline_v7")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--seeds", default=",".join(str(1337 + i) for i in range(30)))
    ap.add_argument("--jobs", type=int, default=0)
    ap.add_argument("--data-only", action="store_true", help="stop after the data report")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, datefmt="%H:%M:%S", format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    out = Path(args.out_dir)
    (out / "folds").mkdir(parents=True, exist_ok=True)
    jobs = args.jobs if args.jobs > 0 else max((os.cpu_count() or 2) - 1, 1)
    d, D, C, acts, electrodes = V2.load(Path(args.channel_dir))           # labels, context, folds (unchanged)
    keys, s = d["trial_key"].astype(str).to_numpy(), D["s"]
    # stage 1-2: MVIC references and channel order
    log_ref, workers, perm = R6.mvic_references(d, s, keys, args, out, jobs)
    # stage 3-4: features from raw
    eeg, emg, ok, eeg_ok = extract_v7(keys, s, d["activity"].astype(str).to_numpy(), args, out, jobs)
    emg, imputed = R6.apply_mvic(emg, s, log_ref, workers, perm, out)
    with open(out / "data_report.md", "a", encoding="utf-8") as fh:
        fh.write("\n" + (out / "mvic_report.md").read_text(encoding="utf-8"))
    if args.data_only:
        return 0
    _, D["EMGw"] = R6.standardise(np.nan_to_num(eeg), emg, s, ok)
    D["EEGw"] = standardise_eeg(np.where(eeg_ok[:, None, None, None], eeg, np.nan), s)
    D["wmask"] = np.ones((len(keys), N_SEG), bool)
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    seeds = [int(x) for x in args.seeds.split(",")]
    todo = [(v, p, sd) for v in variants for sd in seeds for p in np.unique(s)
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
    n = len(keys)
    S, members = {}, {}
    sdf = pd.DataFrame({"participant": s, "trial_key": keys, "y_VAS": D["Y"][0], "y_Borg": D["Y"][1]})
    for v in VARIANTS:
        sc, k = R4.ensemble(out, v, n, s)
        if sc is not None:
            S[v], members[v] = sc, k
            sdf[f"score__{v}__VAS"], sdf[f"score__{v}__Borg"] = sc[:, 0], sc[:, 1]
    sdf.to_csv(out / "scores_v7.csv", index=False)
    S["ctx_logged"] = np.c_[d["score__ctx_logged__VAS"], d["score__ctx_logged__Borg"]]
    for f, cols in ((Path(args.plain), BASELINES), (Path(args.v5_dir) / "scores_v5.csv", ["v5"])):
        if f.exists():
            q = pd.read_csv(f)
            if (q["trial_key"].astype(str).to_numpy() == keys).all():
                for m in cols:
                    if f"score__{m}__VAS" in q:
                        S[m] = np.c_[q[f"score__{m}__VAS"], q[f"score__{m}__Borg"]]
    R4.build_table(out, D, S, members.get("v7", 0), primary="v7", rows_def=ROWS, baselines=BASELINES,
                   ablations=ABLATIONS, name="v7")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
