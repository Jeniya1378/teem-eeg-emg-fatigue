"""Stage 4: preprocessing of the raw recordings for TEEM, in one command.

Runs the preprocessing steps in order with their --data-only switches, so the processed data can be built and
checked before any model is trained; stage 5 then reuses the cached results.

Step 1  Raw trials (raw_trials.py; native sampling rates, no filtering)
        EEG  Emotiv CSV: 14 channels (AF3 ... AF4) and per-channel contact quality (0-4), 128 Hz.
        EMG  Delsys Trigno CSV: 10 sensors, ~1259 Hz; muscles assigned by Avanti sensor serial number, because the
             column order differs between recordings.
Step 2  MVIC references and EMG channel order (run_fusion_v6.mvic_references)
        Each MVIC file: band-pass 20-450 Hz, 60 Hz notch, 500-ms moving-RMS envelope, first and last second ignored;
        reference of a muscle = its highest envelope in its own MVIC test (the ES test for the four erector spinae
        sensors).
Step 3  Conditioning, EEG cleaning and whole-trial features (run_pipeline_v7, run_fusion_v5)
        EMG  mean removed, band-pass 20-450 Hz (4th order, zero phase), 60 Hz notch.
        EEG  band-pass 1-45 Hz; bad channels (mean contact quality < 2 of 4, or robust z of log variance > 3) replaced
             by the mean of their good neighbours; trials with more than half of the channels bad have no usable
             EEG; common average reference over good channels; 2-s frames whose peak-to-peak amplitude exceeds the
             larger of 250 uV and 5 x the channel's median are left out of the spectral estimates.
        Features in 5 equal parts of task progress: EMG 8 per muscle (log mean, 10th/50th/90th percentile envelope,
        rest share, mean and median frequency, log Dimitrov index); EEG 14 per electrode (log and relative
        delta/theta/alpha/beta/gamma power, theta/alpha, (theta+alpha)/beta, alpha/beta, spectral entropy).
Step 4  Sensor 8 repair and multi-window features (run_final stages 0 and 1)
        Sensor 8 (right posterior deltoid) was recorded at 2148 Hz while the others used 1259 Hz, and the task files
        were cut by row, so its segment came from another time span. Its samples are pooled over the task files of
        the same recording, cut by timestamp to each trial and resampled; windows it cannot cover are masked.
        Window features for windows of 1, 2, ..., 10 s (mean and SD of the window features in each progress part).
Features are z-scored within participant (without ratings) when the models load them.

Needs:   channel_fusion/scores_channel.csv (stage 2), cdfn_v9_data/v9_manifest.csv (stage 0a), the raw data folder.
Outputs: pipeline_v7/ (trial_features_v7.npz, mvic_report.md, mvic_references.csv, emg_channel_order.csv,
         data_report.md), final_v2/ (window_features.npz, data_report_final.md), preprocessing_report.md.
Run:     python -m cdfn_v14_3_posture.run_preprocessing --raw-root "Raw Dataset"      (cached; reruns continue)
         Options: --manifest, --jobs N, --skip-windows (steps 1-3 only)
"""
from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

from . import run_final as RF
from . import run_pipeline_v7 as R7

log = logging.getLogger("run_preprocessing")


def _read(f: Path) -> str:
    return f.read_text(encoding="utf-8").strip() if f.exists() else f"({f} not written)"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser("run_preprocessing")
    ap.add_argument("--channel-dir", default="./channel_fusion")
    ap.add_argument("--manifest", default="cdfn_v9_data/v9_manifest.csv")
    ap.add_argument("--raw-root", default="Raw Dataset")
    ap.add_argument("--mvic-folder", default="MVIC")
    ap.add_argument("--v7-dir", default="./pipeline_v7")
    ap.add_argument("--final-dir", default="./final_v2", help="where run_final keeps its window features")
    ap.add_argument("--reuse-trials", default="./final/trials",
                    help="per-trial window features of an earlier run, copied for trials without Sensor 8 at 2148 Hz")
    ap.add_argument("--jobs", type=int, default=0)
    ap.add_argument("--skip-windows", action="store_true", help="steps 1-3 only (no multi-window features)")
    ap.add_argument("--report", default="preprocessing_report.md")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, datefmt="%H:%M:%S", format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for need in (Path(args.channel_dir) / "scores_channel.csv", Path(args.manifest), Path(args.raw_root)):
        if not need.exists():
            raise SystemExit(f"missing {need} (see the NEEDS list at the top of this file)")
    common = ["--channel-dir", args.channel_dir, "--manifest", args.manifest, "--raw-root", args.raw_root,
              "--jobs", str(args.jobs)]
    t0 = time.time()

    log.info("steps 1-3: raw trials, MVIC references, conditioning, EEG cleaning, whole-trial features -> %s",
             args.v7_dir)
    R7.main(common + ["--mvic-folder", args.mvic_folder, "--out-dir", args.v7_dir, "--data-only"])
    for f in ("trial_features_v7.npz", "emg_channel_order.csv"):
        if not (Path(args.v7_dir) / f).exists():
            raise SystemExit(f"step 3 did not write {Path(args.v7_dir) / f}; see the log above")

    if not args.skip_windows:
        log.info("step 4: Sensor 8 repair and window features for 1-10 s windows -> %s", args.final_dir)
        RF.main(common + ["--v7-dir", args.v7_dir, "--out-dir", args.final_dir, "--reuse-trials", args.reuse_trials,
                          "--data-only"])

    parts = ["# Preprocessing report (TEEM)", "",
             f"Raw data: `{args.raw_root}`; manifest: `{args.manifest}`; finished in {(time.time() - t0) / 60:.1f} min.",
             "", "## Steps 1-3: raw trials, MVIC references, EEG cleaning, whole-trial features", "",
             _read(Path(args.v7_dir) / "data_report.md")]
    if not args.skip_windows:
        parts += ["", "## Step 4: Sensor 8 repair and window features (1-10 s)", "",
                  _read(Path(args.final_dir) / "data_report_final.md")]
    Path(args.report).write_text("\n".join(parts) + "\n", encoding="utf-8")
    log.info("wrote %s; the processed data are in %s and %s", args.report, args.v7_dir, args.final_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
