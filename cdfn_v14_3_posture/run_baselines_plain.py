"""Stage 3: baselines as their authors designed them (physiological signals only, no task context),
retrained on the same targets, folds and pairs as TEEM.

Basic (one-hidden-layer perceptron with the pairwise ranking loss; per-channel features of stage 2)
    mlp_eeg, mlp_emg      single modality
    mlp_early             early fusion: EEG and EMG features concatenated
    mlp_late              late fusion: mean of the within-participant z-scored mlp_eeg and mlp_emg scores
Published (implementations in run_baselines_lit, fixed settings)
    mehmood_dt            Mehmood et al. (2023): feature-level fusion, decision tree
    tryon_cnn             Tryon & Trejos (2021): input-level fusion, CNN on stacked EEG/EMG spectrograms (raw signals)
    frfnet                Cao et al. (2026), FRFNet: co-attention and adaptive gating on raw EEG and EMG

The raw-signal models read the conditioned raw-signal cache in ./fusion_x, which is built from --manifest on the
first run.
Output (--out-dir, default ./baselines_plain): scores_plain.csv (read by stage 5).
Run:  python -m cdfn_v14_3_posture.run_baselines_plain --manifest cdfn_v9_data/v9_manifest.csv   (resumable)
      Options: --models, --seeds (feature models, default 10), --raw-seeds (default 3), --raw-jobs, --device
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

from . import run_fusion_x as FX
from . import run_paper_table as PT
from . import run_span_vas as RV

log = logging.getLogger("run_baselines_plain")
OUT = ["VAS", "Borg"]
FEAT = ["mlp_eeg", "mlp_emg", "mlp_early", "mehmood_dt"]
RAW = ["tryon_cnn", "frfnet"]


def _bl():
    from . import run_baselines_lit as BL
    return BL


def feature_task(model, X_e, X_m, y, s, p, seed):
    BL = _bl()
    tr, te = np.where(s != p)[0], np.where(s == p)[0]
    if model == "mehmood_dt":
        sc, _ = BL.fit_tree("mehmood_dt", np.c_[X_e, X_m], y, s, tr, te, seed)
    else:
        X = {"mlp_eeg": X_e, "mlp_emg": X_m, "mlp_early": np.c_[X_e, X_m]}[model]
        sc, _ = BL.fit_mlp(X, y, s, tr, te, seed)
    return te, sc


_RW = {}


def _rinit(raw_file, spec_file, keys, Y, subj, threads):
    import torch
    torch.set_num_threads(max(int(threads), 1))
    blob = pickle.load(open(raw_file, "rb"))
    _RW.update(D=FX.RawData(blob, keys), Y=Y, subj=subj, S=None)
    if spec_file:
        sc = pickle.load(open(spec_file, "rb"))
        _RW["S"] = [sc["data"][k].astype(np.float32) for k in keys]
    del blob


def _rtask(m, r, seed, p, device):
    BL = _bl()
    subj, y = _RW["subj"], _RW["Y"][r]
    te, tr = np.where(subj == p)[0], np.where(subj != p)[0]
    t1 = time.time()
    sc, _ = BL.train_raw_model(m, _RW["D"], _RW["S"], tr, te, y, subj, int(seed), device)
    return m, r, seed, p, te, sc, time.time() - t1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser("run_baselines_plain")
    ap.add_argument("--order-csv", default="trial_times/trial_order.csv")
    ap.add_argument("--channel-dir", default="./channel_fusion")
    ap.add_argument("--windows-root", default="cdfn_v9_data")
    ap.add_argument("--out-dir", default="./baselines_plain")
    ap.add_argument("--models", default=",".join(FEAT + RAW))
    ap.add_argument("--seeds", default=",".join(str(1337 + i) for i in range(10)))
    ap.add_argument("--raw-seeds", default="1337,1338,1339")
    ap.add_argument("--raw-dir", default="./fusion_x")
    ap.add_argument("--spec-dir", default="./baselines_lit")
    ap.add_argument("--manifest", default="")
    ap.add_argument("--emg-decim", type=int, default=3)
    ap.add_argument("--raw-jobs", type=int, default=1)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--ratings", default=None)
    ap.add_argument("--mental-run", default="./span_mental")
    ap.add_argument("--mental-cache", default="./mental_features.pkl")
    ap.add_argument("--physical-run", default="./span_physical")
    ap.add_argument("--physical-cache", default="./physical_features.pkl")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, datefmt="%H:%M:%S", format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    out = Path(args.out_dir)
    (out / "folds").mkdir(parents=True, exist_ok=True)
    jobs = args.jobs if args.jobs > 0 else max((os.cpu_count() or 2) - 1, 1)
    P = PT.prepare(args, jobs)
    s, keys = P["s"], P["keys"]
    n_emg = 10 * 8                                       # first columns of X = EMG tokens (10 muscles x 8 features)
    z = np.load(Path(args.channel_dir) / "channel_features.npz", allow_pickle=True)
    n_emg = int(np.prod(z["emg"].shape[1:]))
    X_m, X_e = P["X"][:, :n_emg], P["X"][:, n_emg:]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    seeds = [int(x) for x in args.seeds.split(",")]
    # feature models
    todo = [(m, r, sd, p) for m in models if m in FEAT for r in OUT for sd in seeds for p in np.unique(s)
            if not (out / "folds" / f"{m}__{r}__{sd}__{p}.pkl").exists()]
    log.info("feature models: %d trainings on %d processes", len(todo), jobs)
    if todo:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        import multiprocessing as mp
        with ProcessPoolExecutor(max_workers=jobs, mp_context=mp.get_context("spawn")) as ex:
            futs = {ex.submit(feature_task, m, X_e, X_m, P["Y"][r], s, p, sd): (m, r, sd, p) for m, r, sd, p in todo}
            for k, fu in enumerate(as_completed(futs), 1):
                m, r, sd, p = futs[fu]
                te, sc = fu.result()
                pickle.dump({"te": te, "sc": sc}, open(out / "folds" / f"{m}__{r}__{sd}__{p}.pkl", "wb"))
                if k % 50 == 0 or k == len(todo):
                    log.info("feature models %d/%d", k, len(todo))
    # raw-signal published models
    rm = [m for m in models if m in RAW]
    if rm:
        import torch
        BL = _bl()
        device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
        raw_dir = Path(args.raw_dir)
        blob = FX.build_raw(list(keys), argparse.Namespace(manifest=args.manifest, emg_decim=args.emg_decim,
                                                           no_cache=False), P["cfg9"], raw_dir)
        raw_file = raw_dir / f"raw_signals_emgdec{blob['emg_decim']}.pkl"
        have = np.array([k in blob["data"] for k in keys])
        idx = np.where(have)[0]
        spec_file = ""
        if "tryon_cnn" in rm:
            sdir = Path(args.spec_dir)
            sdir.mkdir(parents=True, exist_ok=True)
            BL.spectrogram_cache(blob, list(keys[have]), sdir, BL.RAW_CFG["tryon"]["size"], dict(zip(keys[have], s[have])))
            spec_file = str(sdir / f"spectrograms_{BL.RAW_CFG['tryon']['size']}_dec{blob['emg_decim']}.pkl")
        del blob
        rseeds = [int(x) for x in args.raw_seeds.split(",")]
        sh = s[have]
        todo = [(m, r, sd, str(p)) for m in rm for r in OUT for sd in rseeds for p in np.unique(sh)
                if not (out / "folds" / f"{m}__{r}__{sd}__{p}.pkl").exists()]
        log.info("raw-signal models %s on %s: %d trainings", rm, device, len(todo))
        Yh = {r: P["Y"][r][have] for r in OUT}
        t0 = time.time()

        def keep(res, k):
            m, r, sd, p, te, sc, sec = res
            pickle.dump({"te": idx[te], "sc": sc}, open(out / "folds" / f"{m}__{r}__{sd}__{p}.pkl", "wb"))
            el = (time.time() - t0) / 60
            log.info("%s %s seed %s %s (%.0f s) | %d/%d, ~%.0f min left", m, r, sd, p, sec, k, len(todo), el / k * (len(todo) - k))
        if args.raw_jobs <= 1:
            _rinit(raw_file, spec_file, keys[have], Yh, sh, args.threads or (os.cpu_count() or 1))
            for k, t in enumerate(todo, 1):
                keep(_rtask(*t, device), k)
        else:
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor, as_completed
            thr = args.threads or max((os.cpu_count() or 2) // args.raw_jobs, 1)
            with ProcessPoolExecutor(max_workers=args.raw_jobs, mp_context=mp.get_context("spawn"), initializer=_rinit,
                                     initargs=(raw_file, spec_file, keys[have], Yh, sh, thr)) as ex:
                for k, fu in enumerate(as_completed([ex.submit(_rtask, *t, device) for t in todo]), 1):
                    keep(fu.result(), k)
    # assemble (seed average; trials without raw signal get the participant-neutral score 0)
    sdf = pd.DataFrame({"participant": s, "trial_key": keys})
    for m in FEAT + RAW:
        for r in OUT:
            fs = list((out / "folds").glob(f"{m}__{r}__*.pkl"))
            if not fs:
                continue
            acc, cnt = np.zeros(len(s)), np.zeros(len(s))
            for f in fs:
                q = pickle.load(open(f, "rb"))
                acc[q["te"]] += q["sc"]
                cnt[q["te"]] += 1
            sdf[f"score__{m}__{r}"] = np.where(cnt > 0, acc / np.maximum(cnt, 1), 0.0)
    for r in OUT:
        if f"score__mlp_eeg__{r}" in sdf and f"score__mlp_emg__{r}" in sdf:
            sdf[f"score__mlp_late__{r}"] = (RV.z_within(sdf[f"score__mlp_eeg__{r}"].to_numpy(), s)
                                            + RV.z_within(sdf[f"score__mlp_emg__{r}"].to_numpy(), s)) / 2
    sdf.to_csv(out / "scores_plain.csv", index=False)
    log.info("-> %s", out / "scores_plain.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
