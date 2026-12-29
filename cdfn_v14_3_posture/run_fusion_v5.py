"""Earlier whole-trial feature pipeline, v5 (not a pipeline stage).

Stages 4 and 5 use locate (finds each trial's raw files, searching under --raw-root when they have moved) and
_emg_part (EMG features per part of task progress), and the feature definitions (BANDS, EEG_FEATS, EMG_FEATS).
"""
from __future__ import annotations

import argparse
import logging
import os
import pickle
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import ablate_span as AB
from . import cfn4
from . import raw_trials as RT
from . import run_channel_fusion_v2 as V2
from . import run_fusion_v4 as R4
from . import run_span_vas as RV

log = logging.getLogger("run_fusion_v5")
OUT = ["VAS", "Borg"]
N_SEG = 5
EMG_FEATS = ["log_mean", "log_p10_static", "log_p50_median", "log_p90_peak", "rest_share", "mnf", "mdf", "log_fi_nsm5"]
EEG_FEATS = ["log_delta", "log_theta", "log_alpha", "log_beta", "log_gamma", "rel_delta", "rel_theta", "rel_alpha",
             "rel_beta", "rel_gamma", "theta_alpha", "theta+alpha_beta", "alpha_beta", "spectral_entropy"]
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}
VARIANTS = {
    "v5": dict(temporal=True, residual=True),
    "v5_eeg": dict(temporal=True, residual=True, sensors=["EEG"]),
    "v5_emg": dict(temporal=True, residual=True, sensors=["EMG"]),
    "v5_no_residual": dict(temporal=True, residual=False),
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
    ("v4", "v4 (8-s window features)", "Signals + context", "Intermediate", "Proposed model"),
    ("v5_eeg", "Proposed, EEG only", "Signals + context", "—", None),
    ("v5_emg", "Proposed, EMG only", "Signals + context", "—", None),
    ("v5_no_residual", "Proposed without context-residual coding", "Signals + context", "Intermediate", None),
    ("v5", "Proposed: whole-trial context-residual EEG–EMG fusion", "Signals + context", "Intermediate", None),
]
BASELINES = ["mlp_eeg", "mlp_emg", "mlp_early", "mlp_late", "tryon_cnn", "frfnet", "mehmood_dt"]
ABLATIONS = ["v4", "v5_eeg", "v5_emg", "v5_no_residual"]


# ================================================================== features of one trial
def _emg_part(x, fs):
    """x [T, M] conditioned EMG of one progress part -> features [M, 8] (rest share filled later), envelope."""
    from scipy import signal
    eps = 1e-20
    n_win, n_hop = max(int(0.25 * fs), 8), max(int(0.05 * fs), 1)
    sq = x ** 2
    cs = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(sq, 0)])
    starts = np.arange(0, max(len(x) - n_win, 0) + 1, n_hop)
    env = np.sqrt((cs[starts + n_win] - cs[starts]) / n_win) if len(x) >= n_win else np.sqrt(sq.mean(0, keepdims=True))
    f, P = signal.welch(x, fs=fs, nperseg=int(min(len(x), fs)), axis=0)
    lo, hi = 20.0, min(450.0, 0.45 * fs)
    m = (f >= lo) & (f <= hi)
    f2, P2 = f[m], P[m]
    tot = P2.sum(0) + eps
    F = np.stack([np.log10(env.mean(0) + eps), np.log10(np.percentile(env, 10, 0) + eps),
                  np.log10(np.percentile(env, 50, 0) + eps), np.log10(np.percentile(env, 90, 0) + eps),
                  np.zeros(x.shape[1]), (f2[:, None] * P2).sum(0) / tot,
                  f2[(np.cumsum(P2, 0) >= tot / 2).argmax(0)],
                  np.log10(((P2 / f2[:, None]).sum(0) + eps) / ((P2 * f2[:, None] ** 5).sum(0) + eps))], 1)
    return F.astype(np.float32), env.astype(np.float32)


def _eeg_part(x, fs):
    """x [T, C] EEG (CAR) of one progress part -> features [C, 14]; band powers are medians over 2-s frames."""
    from scipy import signal
    eps = 1e-20
    n = int(2 * fs)
    frames = [x[i:i + n] for i in range(0, max(len(x) - n, 0) + 1, n)] or [x]
    top = min(45.0, fs / 2 - 1)
    logs, specs = [], []
    for fr in frames:
        fr = signal.detrend(fr, axis=0, type="linear")
        f, P = signal.welch(fr, fs=fs, nperseg=int(min(len(fr), n)), axis=0)
        specs.append(P)
        logs.append([np.log10(P[(f >= a) & (f < min(b, top))].sum(0) + eps) for a, b in BANDS.values()])
    lp = np.median(np.array(logs), 0)                          # [5, C]
    bp = 10 ** lp
    tm = (f >= 1) & (f < top)
    Pm = np.median(np.array(specs), 0)[tm]
    tot = bp.sum(0)
    pn = Pm / (Pm.sum(0) + eps)
    th, al, be = bp[1], bp[2], bp[3]
    F = np.vstack([lp, bp / (tot + eps), np.log10((th + eps) / (al + eps)), np.log10((th + al + eps) / (be + eps)),
                   np.log10((al + eps) / (be + eps)), -(pn * np.log(pn + eps)).sum(0) / np.log(max(tm.sum(), 2))]).T
    return F.astype(np.float32)


def trial_features(eeg_path, emg_path):
    from scipy import signal
    e = RT.load_eeg(Path(eeg_path), RT.CFG)
    m = RT.load_emg(Path(emg_path), RT.CFG)
    if e is None or m is None:
        return None
    Xe, names, fe = e
    Xm, _, fm = m
    Xe = np.nan_to_num(np.asarray(Xe, float))
    Xm = np.nan_to_num(np.asarray(Xm, float))
    de, dm = len(Xe) / fe, len(Xm) / fm
    dur = min(de, dm)
    if dur < 2.0:
        return None
    Xe, Xm = Xe[:int(dur * fe)], Xm[:int(dur * fm)]
    Xe = Xe - Xe.mean(1, keepdims=True)                        # common average reference
    Xm = Xm - Xm.mean(0, keepdims=True)
    hi = min(450.0, 0.45 * fm)
    Xm = signal.sosfiltfilt(signal.butter(4, [20.0, hi], btype="band", fs=fm, output="sos"), Xm, axis=0)
    if fm > 130:
        b, a = signal.iirnotch(60.0, 30.0, fs=fm)
        Xm = signal.filtfilt(b, a, Xm, axis=0)
    E, M, envs = [], [], []
    for k in range(N_SEG):
        a0, a1 = int(k * len(Xe) / N_SEG), int((k + 1) * len(Xe) / N_SEG)
        b0, b1 = int(k * len(Xm) / N_SEG), int((k + 1) * len(Xm) / N_SEG)
        E.append(_eeg_part(Xe[a0:a1], fe))
        f_, env = _emg_part(Xm[b0:b1], fm)
        M.append(f_)
        envs.append(env)
    return {"eeg": np.stack(E), "emg": np.stack(M), "env": envs, "dur_eeg": de, "dur_emg": dm,
            "electrodes": list(names), "n_muscles": Xm.shape[1]}


def _safe(args):
    try:
        return trial_features(*args)
    except Exception as ex:                                     # a bad file must not stop the run
        return {"error": f"{type(ex).__name__}: {ex}"}


# ================================================================== locate raw files
def locate(keys, s, manifest: Path, raw_root: Path):
    if not manifest.exists():
        raise SystemExit(f"manifest {manifest} not found (use --manifest)")
    man = pd.read_csv(manifest)
    kcol = next((c for c in man.columns if man[c].astype(str).str.endswith(".npz").mean() > 0.5), None)
    if kcol is None or "eeg_source" not in man or "emg_source" not in man:
        raise SystemExit(f"{manifest} needs a trial-file column and eeg_source / emg_source columns")
    pos = {Path(str(v).replace("\\", "/")).name: i for i, v in enumerate(man[kcol])}
    index = None

    def resolve(path, participant):
        nonlocal index
        p = Path(str(path).replace("\\", "/")) if isinstance(path, str) else None
        if p is not None and p.exists():
            return p
        if p is None:
            return None
        if index is None:
            index = {}
            if raw_root.exists():
                for q in raw_root.rglob("*.csv"):
                    index.setdefault(q.name, []).append(q)
        cands = index.get(p.name, [])
        pid = re.sub(r"\D", "", participant)
        hit = [q for q in cands if re.search(rf"(?i)p0*{pid}\b", str(q.parent).replace("\\", "/") + "/")]
        return (hit or cands or [None])[0]
    out, miss = [], 0
    for k, p in zip(keys, s):
        i = pos.get(Path(str(k).replace("\\", "/")).name)
        if i is None:
            out.append((None, None))
            miss += 1
            continue
        e, m = resolve(str(man["eeg_source"].iloc[i]), p), resolve(str(man["emg_source"].iloc[i]), p)
        out.append((e, m))
        miss += int(e is None or m is None)
    return out, miss


# ================================================================== extraction
def extract(d, keys, s, args, out: Path, jobs):
    cache = out / "trial_features.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if list(z["keys"]) == [str(k) for k in keys]:
            log.info("trial features loaded from %s", cache)
            return z["eeg"], z["emg"], z["ok"]
    paths, miss = locate(keys, s, Path(args.manifest), Path(args.raw_root))
    log.info("raw files located for %d of %d trials", len(keys) - miss, len(keys))
    todo = [(i, p) for i, p in enumerate(paths) if p[0] is not None and p[1] is not None]
    R = [None] * len(keys)
    t0 = time.time()
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        for n, (i, r) in enumerate(zip([i for i, _ in todo], ex.map(_safe, [p for _, p in todo], chunksize=4)), 1):
            R[i] = r
            if n % 100 == 0 or n == len(todo):
                log.info("read %d/%d trials (%.0f min)", n, len(todo), (time.time() - t0) / 60)
    good = [r for r in R if r is not None and "error" not in r]
    if not good:
        raise SystemExit("no trial could be read; see extraction_report.md")
    C_e = max(r["eeg"].shape[1] for r in good)
    C_m = max(r["n_muscles"] for r in good)
    eeg = np.zeros((len(keys), N_SEG, C_e, len(EEG_FEATS)), np.float32)
    emg = np.zeros((len(keys), N_SEG, C_m, len(EMG_FEATS)), np.float32)
    ok = np.zeros(len(keys), bool)
    # muscle rest share: time below 2 x the participant's noise floor (5th percentile of all its envelope samples)
    floor = {}
    for p in np.unique(s):
        rows = [i for i in np.where(s == p)[0] if R[i] is not None and "error" not in R[i] and R[i]["n_muscles"] == C_m]
        if rows:
            allenv = np.vstack([np.vstack(R[i]["env"]) for i in rows])
            floor[p] = 2.0 * np.percentile(allenv, 5, 0)
    for i, r in enumerate(R):
        if r is None or "error" in r or r["eeg"].shape[1] != C_e or r["n_muscles"] != C_m:
            continue
        eeg[i], emg[i], ok[i] = r["eeg"], r["emg"], True
        for k in range(N_SEG):
            emg[i, k, :, 4] = (r["env"][k] < floor[s[i]][None, :]).mean(0)
    rep = ["# Extraction report (whole-trial features from raw recordings)", "",
           f"- trials in the analysis: {len(keys)}; raw files located: {len(todo)}; read successfully: {int(ok.sum())}",
           f"- EEG electrodes: {C_e}; EMG muscles: {C_m}; progress parts per trial: {N_SEG}"]
    de = np.array([r["dur_eeg"] for r in good])
    dm = np.array([r["dur_emg"] for r in good])
    rep += [f"- task duration (s), EMG: median {np.median(dm):.1f}, range {dm.min():.1f}-{dm.max():.1f}",
            f"- EEG minus EMG duration (s): median {np.median(de - dm):+.1f}, 5th-95th percentile "
            f"{np.percentile(de - dm, 5):+.1f} to {np.percentile(de - dm, 95):+.1f} (large values = check alignment)"]
    errs = [(keys[i], r["error"]) for i, r in enumerate(R) if r is not None and "error" in r]
    nf = [keys[i] for i, r in enumerate(R) if r is None]
    if errs:
        rep += ["", f"Unreadable trials ({len(errs)}): " + "; ".join(f"{k} ({e})" for k, e in errs[:10])]
    if nf:
        rep += ["", f"Trials without raw files ({len(nf)}), e.g. {nf[:5]}"]
    (out / "extraction_report.md").write_text("\n".join(rep), encoding="utf-8")
    np.savez(cache, keys=np.array([str(k) for k in keys]), eeg=eeg, emg=emg, ok=ok)
    print("\n".join(rep))
    return eeg, emg, ok


# ================================================================== training (as v4)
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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser("run_fusion_v5")
    ap.add_argument("--channel-dir", default="./channel_fusion")
    ap.add_argument("--manifest", default="cdfn_v9_data/v9_manifest.csv")
    ap.add_argument("--raw-root", default="Raw Dataset")
    ap.add_argument("--plain", default="./baselines_plain/scores_plain.csv")
    ap.add_argument("--v4", default="./fusion_v4/scores_v4.csv")
    ap.add_argument("--out-dir", default="./fusion_v5")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--seeds", default=",".join(str(1337 + i) for i in range(30)))
    ap.add_argument("--jobs", type=int, default=0)
    ap.add_argument("--features-only", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, datefmt="%H:%M:%S", format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    out = Path(args.out_dir)
    (out / "folds").mkdir(parents=True, exist_ok=True)
    jobs = args.jobs if args.jobs > 0 else max((os.cpu_count() or 2) - 1, 1)
    d, D, C, acts, electrodes = V2.load(Path(args.channel_dir))
    keys = d["trial_key"].astype(str).to_numpy()
    eeg, emg, ok = extract(d, keys, D["s"], args, out, jobs)
    if args.features_only:
        return 0
    if not ok.all():
        log.warning("%d trials without raw-signal features: kept with neutral (zero) signal features; see "
                    "extraction_report.md", int((~ok).sum()))
    mask = np.repeat(ok[:, None], N_SEG, 1)
    D["EEGw"], D["EMGw"] = R4.z_within_windows(eeg, mask, D["s"]), R4.z_within_windows(emg, mask, D["s"])
    D["wmask"] = np.ones((len(keys), N_SEG), bool)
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
    n, s = len(keys), D["s"]
    S, members = {}, {}
    sdf = pd.DataFrame({"participant": s, "trial_key": keys, "y_VAS": D["Y"][0], "y_Borg": D["Y"][1]})
    for v in VARIANTS:
        sc, k = R4.ensemble(out, v, n, s)
        if sc is not None:
            S[v], members[v] = sc, k
            sdf[f"score__{v}__VAS"], sdf[f"score__{v}__Borg"] = sc[:, 0], sc[:, 1]
    sdf.to_csv(out / "scores_v5.csv", index=False)
    S["ctx_logged"] = np.c_[d["score__ctx_logged__VAS"], d["score__ctx_logged__Borg"]]
    for f, cols in ((Path(args.plain), BASELINES), (Path(args.v4), ["v4"])):
        if f.exists():
            q = pd.read_csv(f)
            if (q["trial_key"].astype(str).to_numpy() == keys).all():
                for m in cols:
                    if f"score__{m}__VAS" in q:
                        S[m] = np.c_[q[f"score__{m}__VAS"], q[f"score__{m}__Borg"]]
    R4.build_table(out, D, S, members.get("v5", 0), primary="v5", rows_def=ROWS, baselines=BASELINES,
                   ablations=ABLATIONS, name="v5")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
