"""%MVIC normalisation of EMG amplitude, v6 (not a pipeline stage).

Stage 4 uses mvic_references (MVIC reference per muscle: band-pass 20-450 Hz, 60 Hz notch, 500-ms moving-RMS
envelope, highest value in the muscle's own MVIC test), apply_mvic and standardise.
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

from . import cfn4
from . import raw_trials as RT
from . import run_channel_fusion_v2 as V2
from . import run_fusion_v4 as R4
from . import run_fusion_v5 as R5

log = logging.getLogger("run_fusion_v6")
MUSCLES = ["Left ES L", "Right ES L", "Left ES T", "Right ES T", "Left Ant D", "Left Post D", "Right Ant D",
           "Right Post D", "Left Biceps", "Right Biceps"]
AMP = [0, 1, 2, 3]            # EMG amplitude features in the v5 feature order (log mean, p10, p50, p90)
VARIANTS = {
    "v6": dict(temporal=True, residual=True),
    "v6_emg": dict(temporal=True, residual=True, sensors=["EMG"]),
    "v6_eeg": dict(temporal=True, residual=True, sensors=["EEG"]),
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
    ("v5", "v5 (no %MVIC)", "Signals + context", "Intermediate", "Proposed model"),
    ("v6_eeg", "Proposed, EEG only", "Signals + context", "—", None),
    ("v6_emg", "Proposed, EMG only (%MVIC)", "Signals + context", "—", None),
    ("v6", "Proposed: %MVIC-normalised EEG–EMG fusion", "Signals + context", "Intermediate", None),
]
BASELINES = R5.BASELINES
ABLATIONS = ["v5", "v6_eeg", "v6_emg"]


# ================================================================== MVIC
def emg_labels(path: Path):
    """Sensor label of every EMG column read by raw_trials.load_emg (same order)."""
    return RT.emg_sensor_labels(Path(path))


def _emg_labels_v9(path: Path):
    R = RT.V9.RAW
    head = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for _ in range(R["emg_data_start_line"]):
            line = f.readline()
            if not line:
                break
            head.append([c.strip() for c in line.rstrip("\n").split(",")])
    if len(head) <= R["emg_signal_line"]:
        return []
    sensors, sigs = head[R["emg_sensor_line"]], head[R["emg_signal_line"]]
    n = max(len(sensors), len(sigs))
    sensors = RT._forward_fill(sensors + [""] * (n - len(sensors)))
    sigs = sigs + [""] * (n - len(sigs))
    return [str(se or "").strip() for se, sg in zip(sensors, sigs) if RT._classify(sg)[0] == "emg_value"]


def _envelope(X, fs, win=0.5):
    from scipy import signal
    X = np.nan_to_num(np.asarray(X, float))
    X = X - X.mean(0, keepdims=True)
    X = signal.sosfiltfilt(signal.butter(4, [20.0, min(450.0, 0.45 * fs)], btype="band", fs=fs, output="sos"), X, axis=0)
    if fs > 130:
        b, a = signal.iirnotch(60.0, 30.0, fs=fs)
        X = signal.filtfilt(b, a, X, axis=0)
    n = max(int(win * fs), 8)
    cs = np.vstack([np.zeros((1, X.shape[1])), np.cumsum(X ** 2, 0)])
    if len(X) < n:
        return np.sqrt((X ** 2).mean(0, keepdims=True))
    return np.sqrt((cs[n:] - cs[:-n]) / n)


def _mvic_file(path):
    """Peak of the 500-ms RMS envelope per EMG column, ignoring the first and last second (start/stop transients)."""
    try:
        m = RT.load_emg(Path(path), RT.CFG)
        if m is None:
            return {"file": str(path), "error": "unreadable"}
        E, _, fs = m
        env = _envelope(E, fs)
        k = int(fs)
        core = env[k:-k] if len(env) > 3 * k else env
        return {"file": str(path), "labels": emg_labels(Path(path)), "peak": core.max(0), "fs": fs,
                "dur": len(E) / fs, "t_peak": core.argmax(0) / fs}
    except Exception as ex:
        return {"file": str(path), "error": f"{type(ex).__name__}: {ex}"}


# sensor number -> muscle (the experiment's sensor placement); MVIC test -> sensor numbers it is designed for
SENSOR_MUSCLE = {i + 1: m for i, m in enumerate(MUSCLES)}
TEST_SENSORS = {"ES": [1, 2, 3, 4], "Left_Ant_D": [5], "Left_Post_D": [6], "Right_Ant_D": [7], "Right_Post_D": [8],
                "Left_Biceps": [9], "Right_Biceps": [10]}


def _serial(label):
    m = re.search(r"\((\d+)\)", label)
    return m.group(1) if m else None


def _number(label):
    m = re.search(r"sensor\s*(\d+)", label, flags=re.IGNORECASE)
    return int(m.group(1)) if m else None


def sensor_numbers(labels, serial_map):
    """Sensor number of each label: 'Avanti Sensor 7 (86081)' -> 7; a renamed sensor such as 'TA (86162)' -> the
    number that serial 86162 carries elsewhere."""
    out = []
    for lab in labels:
        n = _number(lab)
        if n is None:
            n = serial_map.get(_serial(lab))
        out.append(n)
    return out


def mvic_references(d, s, keys, args, out: Path, jobs):
    """Returns log10 references [participants, 10] in MUSCLE order (NaN if missing), the per-participant column order of the
    task recordings (perm[w][k] = task column holding sensor k+1), and the participant list."""
    raw_root, folder = Path(args.raw_root), args.mvic_folder
    paths, _ = R5.locate(keys, s, Path(args.manifest), raw_root)
    workers = list(np.unique(s))
    task_labels = {}
    for p in workers:
        idx = [i for i in np.where(s == p)[0] if paths[i][1] is not None]
        labs = [tuple(emg_labels(Path(paths[i][1]))) for i in (idx[:1] + idx[-1:])]
        task_labels[p] = (list(labs[0]) if labs else [], len(set(labs)) > 1)
    files = {}
    for p in workers:
        pid = re.sub(r"\D", "", p)
        fs_ = []
        for q in [q for q in raw_root.glob("*") if q.is_dir() and re.sub(r"\D", "", q.name).lstrip("0") == pid.lstrip("0")]:
            for sub in [q / folder] + [x for x in q.glob("*") if x.is_dir() and x.name.lower() == folder.lower()]:
                fs_ += sorted(sub.glob("*.csv"))
        files[p] = sorted(set(fs_))
    todo = [(p, f) for p in workers for f in files[p]]
    log.info("MVIC files found for %d of %d workers (%d files)", sum(bool(v) for v in files.values()), len(workers), len(todo))
    res = {}
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        for (p, f), r in zip(todo, ex.map(_mvic_file, [f for _, f in todo], chunksize=2)):
            res.setdefault(p, []).append(r)
    # serial -> sensor number, learned from every label that carries both
    serial_map = {}
    for labs in [v[0] for v in task_labels.values()] + [r.get("labels", []) for v in res.values() for r in v]:
        for lab in labs:
            if _number(lab) is not None and _serial(lab):
                serial_map.setdefault(_serial(lab), _number(lab))
    C = 10
    perm, order_rows = {}, []
    for p in workers:
        labs, varies = task_labels[p]
        nums = sensor_numbers(labs, serial_map)
        if sorted(n for n in nums if n) == list(range(1, C + 1)):
            perm[p] = [nums.index(k) for k in range(1, C + 1)]
        else:
            perm[p] = list(range(C))
        order_rows.append({"worker": p, "task column order (sensor numbers)": " ".join(str(n) for n in nums),
                           "labels change between trials": varies,
                           "mapped by": "sensor number" if perm[p] != list(range(C)) or nums == list(range(1, C + 1)) else "column order (CHECK)"})
    ref = np.full((len(workers), C), np.nan)
    ref_any = np.full((len(workers), C), np.nan)
    best_test = [[None] * C for _ in workers]                      # test giving each sensor's highest value
    best_limb = [[(None, -np.inf)] * C for _ in workers]           # same, excluding the ES test
    common = {}                                                    # test -> list of 'all sensors peak together'
    conflicts = []
    rows = []
    for wi, p in enumerate(workers):
        for r in res.get(p, []):
            name = Path(r["file"]).stem
            if "error" in r:
                rows.append({"worker": p, "file": name, "status": r["error"]})
                continue
            nums = sensor_numbers(r["labels"], serial_map)
            test = re.sub(r"^MVIC_|_Trial\d+$", "", name)
            combined = test.upper() == "MVIC" or name.upper() == "MVIC"
            targets = list(range(1, C + 1)) if combined else TEST_SENSORS.get(test, [])
            for lab in r["labels"]:
                n0, sr = _number(lab), _serial(lab)
                if n0 is not None and sr in serial_map and serial_map[sr] != n0:
                    conflicts.append(f"{p} {name}: label '{lab}' says Sensor {n0}, serial {sr} is Sensor {serial_map[sr]} elsewhere")
            tp = np.asarray(r.get("t_peak", []))
            if len(tp) >= C:
                common.setdefault(test, []).append(float(np.mean(np.abs(tp - np.median(tp)) < 0.5)))
            for col, n in enumerate(nums):
                if n is not None and 1 <= n <= C and col < len(r["peak"]) and test != "ES" and np.isfinite(r["peak"][col]):
                    if r["peak"][col] > best_limb[wi][n - 1][1]:
                        best_limb[wi][n - 1] = (test, r["peak"][col])
                if n is None or not (1 <= n <= C) or col >= len(r["peak"]):
                    continue
                v = r["peak"][col]
                if np.isfinite(v):
                    if not np.isfinite(ref_any[wi, n - 1]) or v > ref_any[wi, n - 1]:
                        best_test[wi][n - 1] = "all tests (one file)" if combined else test
                    ref_any[wi, n - 1] = np.nanmax([ref_any[wi, n - 1], v])
                    if n in targets:
                        ref[wi, n - 1] = np.nanmax([ref[wi, n - 1], v])
            unknown = [lab for lab, n in zip(r["labels"], nums) if n is None or not (1 <= n <= C)]
            rows.append({"worker": p, "file": name, "status": "ok" if (test in TEST_SENSORS or combined) else f"unknown test '{test}'",
                         "unmapped sensors": ", ".join(unknown)})
    log_ref = np.log10(ref)
    pd.DataFrame(log_ref, index=workers, columns=MUSCLES).to_csv(out / "mvic_references.csv")
    pd.DataFrame(rows).to_csv(out / "mvic_files.csv", index=False)
    pd.DataFrame(order_rows).to_csv(out / "emg_channel_order.csv", index=False)
    miss_w = [p for p in workers if not files[p]]
    part = {p: [MUSCLES[c] for c in range(C) if not np.isfinite(log_ref[wi, c])] for wi, p in enumerate(workers)}
    part = {k: v for k, v in part.items() if v}
    orders = pd.Series([r["task column order (sensor numbers)"] for r in order_rows])
    md = ["# MVIC report", "",
          f"- workers: {len(workers)}; with MVIC files: {len(workers) - len(miss_w)}; without: {miss_w or 'none'}",
          f"- MVIC files: {len(rows)}; not used: {sum(r['status'] != 'ok' for r in rows)}",
          f"- workers or muscles without a reference from their own MVIC test: {part or 'none'}",
          f"- sensor serial numbers learned: {len(serial_map)} (renamed sensors such as 'TA (86162)' are identified "
          f"by serial: {', '.join(f'{k}->Sensor {v}' for k, v in sorted(serial_map.items(), key=lambda x: x[1]))})", "",
          "## Channel order of the task recordings", "",
          "Muscles are assigned by Avanti sensor number (Sensor 1 = Left ES L ... Sensor 10 = Right Biceps), not by "
          "column position. Column orders found (sensor numbers left to right) and number of workers:", ""]
    for o, c in orders.value_counts().items():
        who = [r["worker"] for r in order_rows if r["task column order (sensor numbers)"] == o]
        md.append(f"- {o}: {c} workers" + (f" ({', '.join(who)})" if c <= 3 else ""))
    if conflicts:
        md += ["", "Labels whose sensor number disagrees with the serial number (muscles assigned by the NUMBER on the "
                   "label; check which is right for this worker):", ""] + [f"- {x}" for x in sorted(set(conflicts))[:12]]
    if orders.nunique() > 1:
        md += ["", "**The column order differs between workers.** Earlier versions read channels by column position, "
                   "so for some workers a channel token held a different muscle. v6 reorders every worker to sensor "
                   "order."]
    md += ["", "## References (designated test only; ES test for the four erector spinae sensors)", "",
           "Ratio = highest value in ANY test / value in the designated test (1.0 = the designated test produced the "
           "maximum; much larger values point to an artifact or a poor MVIC):", "",
           "| Muscle | median ratio | workers with ratio > 2 |", "|---|---|---|"]
    ratio = 10 ** (np.log10(ref_any) - log_ref)
    for c in range(C):
        md.append(f"| {MUSCLES[c]} | {np.nanmedian(ratio[:, c]):.2f} | {int(np.nansum(ratio[:, c] > 2))} |")
    md += ["", "## Which MVIC test produced each sensor's highest value (share of workers)", "",
           "Expected: ES test for Sensors 1-4, and each deltoid / biceps sensor in its own test. If, for example, "
           "Sensor 7 peaks mostly in the Right_Post_D test and Sensor 8 in Right_Ant_D, the two are swapped in the "
           "muscle list.", ""]
    for c in range(C):
        v = pd.Series([best_test[w][c] for w in range(len(workers)) if best_test[w][c]]).value_counts(normalize=True)
        md.append(f"- Sensor {c + 1} ({MUSCLES[c]}): " + ", ".join(f"{k} {x:.0%}" for k, x in v.head(3).items()))
    md += ["", "## Same question, ignoring the ES test", "",
           "The ES test can produce large values on every sensor at once (see the next table). Among the six arm "
           "tests, each deltoid / biceps sensor should peak in its own test:", ""]
    for c in range(4, C):
        v = pd.Series([best_limb[w][c][0] for w in range(len(workers)) if best_limb[w][c][0]]).value_counts(normalize=True)
        md.append(f"- Sensor {c + 1} ({MUSCLES[c]}): " + ", ".join(f"{k} {x:.0%}" for k, x in v.head(3).items()))
    md += ["", "## Do all sensors peak at the same moment? (share of sensors peaking within 0.5 s of the others, "
               "mean over files; values near 1 = a common spike or whole-body movement, not a muscle-specific "
               "contraction)", ""]
    md += [f"- {k}: {np.mean(v):.2f}" for k, v in sorted(common.items())]
    bad = [r for r in rows if r["status"] != "ok" or r.get("unmapped sensors")]
    if bad:
        md += ["", "Files with problems or unmapped sensors:", ""] + \
              [f"- {r['worker']} {r['file']}: {r['status']} {r.get('unmapped sensors', '')}" for r in bad[:40]]
    (out / "mvic_report.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    return log_ref, workers, perm


def apply_mvic(emg, s, log_ref, workers, perm, out: Path):
    """Reorder each participant's EMG channels to sensor order, then log10 %MVIC for the amplitude features; missing
    references estimated from task peaks."""
    emg = emg.copy()
    for p in workers:
        emg[s == p] = emg[s == p][:, :, perm[p], :]
    widx = {p: i for i, p in enumerate(workers)}
    # participant task peak level per muscle: mean over trials and parts of log 90th percentile
    peak = np.array([emg[s == p][:, :, :, 3].mean((0, 1)) for p in workers])          # [W, 10]
    have = np.isfinite(log_ref)
    ratio = np.nanmedian(np.where(have, log_ref - peak, np.nan), 0)                    # per muscle
    est = np.where(have, log_ref, peak + ratio[None, :])
    imputed = [(workers[w], MUSCLES[c]) for w, c in zip(*np.where(~have))]
    lr = est[[widx[p] for p in s]]                                                     # [n, 10]
    for f in AMP:
        emg[:, :, :, f] = emg[:, :, :, f] - lr[:, None, :] + 2.0                       # log10(%MVIC) = log10(x/ref*100)
    with open(out / "mvic_report.md", "a", encoding="utf-8") as fh:
        pm = pd.DataFrame(10 ** emg[:, :, :, 0].mean(1), columns=MUSCLES)
        fh.write("\n\n## Task amplitude in %MVIC (median over trials of the mean envelope)\n\n")
        fh.write(f"References estimated from task peaks for {len(imputed)} worker x muscle combinations: "
                 f"{imputed[:20]}{' ...' if len(imputed) > 20 else ''}\n\n")
        med = pm.median()
        fh.write("| " + " | ".join(MUSCLES) + " |\n|" + "---|" * len(MUSCLES) + "\n| "
                 + " | ".join(f"{x:.1f}" for x in med) + " |\n")
        by_act = pd.DataFrame(10 ** emg[:, :, :, 0].mean(1), columns=MUSCLES).groupby(_ACT["a"]).median() if _ACT else None
        if by_act is not None:
            fh.write("\nBy activity (median %MVIC):\n\n| Activity | " + " | ".join(MUSCLES) + " |\n|---|"
                     + "---|" * len(MUSCLES) + "\n")
            for a, row in by_act.iterrows():
                fh.write(f"| {a} | " + " | ".join(f"{x:.1f}" for x in row) + " |\n")
    return emg, imputed


def standardise(eeg, emg, s, ok):
    """Amplitude (%MVIC) features: z-scored across ALL participants (keeps effort level); others within participant."""
    mask = np.repeat(ok[:, None], R5.N_SEG, 1)
    EMGz = R4.z_within_windows(emg, mask, s)
    v = emg[ok][:, :, :, AMP]
    mu, sd = v.mean((0, 1)), v.std((0, 1)) + 1e-6                                       # [10, 4]
    for j, f in enumerate(AMP):
        EMGz[:, :, :, f] = np.where(ok[:, None, None], (emg[:, :, :, f] - mu[:, j]) / sd[:, j], 0.0)
    return R4.z_within_windows(eeg, mask, s), np.nan_to_num(EMGz).astype(np.float32)


def qc_reader(emg, ok, s, v5: Path, keys, out: Path):
    """Is the EMG read correctly? (i) channels must differ from each other; (ii) agreement with the features of the
    earlier reader (fusion_v5), per participant. Low agreement = the earlier EMG features of that participant were wrong."""
    rms = emg[:, :, :, 0].mean(1)                                                   # [n, 10] log RMS
    md = ["", "## EMG reader check (task recordings)", ""]
    same = [float(np.mean(np.abs(np.corrcoef(rms[s == p].T)[np.triu_indices(rms.shape[1], 1)]) > 0.99))
            for p in np.unique(s)]
    md.append(f"- share of channel pairs that are identical (should be 0): median {np.median(same):.2f}, max {max(same):.2f}")
    f = v5 / "trial_features.npz"
    if f.exists():
        z = np.load(f, allow_pickle=True)
        if list(z["keys"]) == [str(k) for k in keys]:
            old = z["emg"][:, :, :, 0].mean(1)
            rows = []
            for p in np.unique(s):
                i = (s == p) & ok
                r = [np.corrcoef(old[i, c], rms[i, c])[0, 1] for c in range(rms.shape[1]) if np.std(old[i, c]) > 0]
                rows.append((p, float(np.nanmedian(r)) if r else np.nan))
            bad = [f"{p} ({r:.2f})" for p, r in rows if not (r > 0.9)]
            md.append(f"- agreement with the earlier reader (median channel correlation of log RMS over trials): "
                      f"median {np.nanmedian([r for _, r in rows]):.2f}; workers below 0.9: {bad or 'none'}")
            md.append("  (same column order is compared, so a worker whose columns differ only in order still agrees)")
    with open(out / "mvic_report.md", "a", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")
    print("\n".join(md))


# ================================================================== training
_G = {}
_ACT = {}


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
    ap = argparse.ArgumentParser("run_fusion_v6")
    ap.add_argument("--channel-dir", default="./channel_fusion")
    ap.add_argument("--manifest", default="cdfn_v9_data/v9_manifest.csv")
    ap.add_argument("--raw-root", default="Raw Dataset")
    ap.add_argument("--mvic-folder", default="MVIC")
    ap.add_argument("--v5-dir", default="./fusion_v5")
    ap.add_argument("--plain", default="./baselines_plain/scores_plain.csv")
    ap.add_argument("--out-dir", default="./fusion_v6")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--seeds", default=",".join(str(1337 + i) for i in range(30)))
    ap.add_argument("--jobs", type=int, default=0)
    ap.add_argument("--mvic-only", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, datefmt="%H:%M:%S", format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    out = Path(args.out_dir)
    (out / "folds").mkdir(parents=True, exist_ok=True)
    jobs = args.jobs if args.jobs > 0 else max((os.cpu_count() or 2) - 1, 1)
    d, D, C, acts, electrodes = V2.load(Path(args.channel_dir))
    keys, s = d["trial_key"].astype(str).to_numpy(), D["s"]
    log_ref, workers, perm = mvic_references(d, s, keys, args, out, jobs)
    if args.mvic_only:
        return 0
    v5 = Path(args.v5_dir)
    # task features re-extracted with the column-exact EMG reader (raw_trials.load_emg)
    eeg, emg, ok = R5.extract(d, keys, s, argparse.Namespace(manifest=args.manifest, raw_root=args.raw_root), out, jobs)
    qc_reader(emg, ok, s, v5, keys, out)
    _ACT["a"] = d["activity"].astype(str).to_numpy()
    emg, imputed = apply_mvic(emg, s, log_ref, workers, perm, out)
    D["EEGw"], D["EMGw"] = standardise(eeg, emg, s, ok)
    D["wmask"] = np.ones((len(keys), R5.N_SEG), bool)
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    seeds = [int(x) for x in args.seeds.split(",")]
    if not args.report_only:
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
    sdf.to_csv(out / "scores_v6.csv", index=False)
    S["ctx_logged"] = np.c_[d["score__ctx_logged__VAS"], d["score__ctx_logged__Borg"]]
    for f, cols in ((Path(args.plain), BASELINES), (v5 / "scores_v5.csv", ["v5"])):
        if f.exists():
            q = pd.read_csv(f)
            if (q["trial_key"].astype(str).to_numpy() == keys).all():
                for m in cols:
                    if f"score__{m}__VAS" in q:
                        S[m] = np.c_[q[f"score__{m}__VAS"], q[f"score__{m}__Borg"]]
    R4.build_table(out, D, S, members.get("v6", 0), primary="v6", rows_def=ROWS, baselines=BASELINES,
                   ablations=ABLATIONS, name="v6")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
