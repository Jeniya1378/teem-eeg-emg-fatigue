"""Trial manifest reader and signal provider.

load_trials() reads v9_manifest.csv (one row per trial with ratings, condition and window files) and returns the
trial table and a provider of the windowed signals; unreadable trials are counted and reported. make_synthetic()
creates synthetic development data, used only when a script is run without --manifest.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

log = logging.getLogger("cdfn_v9.data")

EEG_KEYS = ("eeg", "EEG", "eeg_windows", "X_eeg", "eeg_data")
EMG_KEYS = ("emg", "EMG", "emg_windows", "X_emg", "emg_data")
NAME_KEYS = ("ch_names", "channel_names", "names", "eeg_channels")

REQUIRED = ("participant", "trial")
RATING_COLS = {"borg": ("borg_cr10", "borg", "borg_rating"),
               "vas": ("vas_value", "vas", "vas_rating")}


def _num(s) -> float:
    m = re.findall(r"\d+", str(s))
    return float(m[0]) if m else np.nan


def _pick(man: pd.DataFrame, names: Tuple[str, ...]) -> Optional[pd.Series]:
    for n in names:
        if n in man.columns:
            return man[n]
    return None


def load_trials(manifest: str, fs: float = 128.0
                ) -> Tuple[pd.DataFrame, Callable, Dict]:
    """Read the manifest into a trial frame and build the signal provider.

    Returns (df, provider, report). The report lists the column mapping and how many trials
    could not be read, and why.
    """
    man = pd.read_csv(manifest)
    missing = [c for c in REQUIRED if c not in man.columns]
    if missing:
        raise ValueError(f"manifest is missing required column(s) {missing}; "
                         f"found {list(man.columns)}")

    borg, vas = _pick(man, RATING_COLS["borg"]), _pick(man, RATING_COLS["vas"])
    if borg is None or vas is None:
        raise ValueError("manifest needs a Borg column (one of "
                         f"{RATING_COLS['borg']}) and a VAS column (one of "
                         f"{RATING_COLS['vas']}); found {list(man.columns)}")

    df = pd.DataFrame({
        "participant": man["participant"].astype(str),
        "trial": man["trial"].astype(str),
        "posture": (man["posture"] if "posture" in man else "na").astype(str),
        "borg": pd.to_numeric(borg, errors="coerce"),
        "vas": pd.to_numeric(vas, errors="coerce"),
        "npz_file": man["npz_file"] if "npz_file" in man else None,
    })
    cond = (man["condition"] if "condition" in man
            else pd.Series(["na"] * len(man))).astype(str).str.lower()
    # The previous pattern was "with|exo", which matches BOTH condition labels: "no_exo"
    # also contains "exo", so every trial was marked with-exoskeleton and the column was a
    # constant 1. A constant is inert rather than wrong — it silently contributes nothing
    # wherever it is used (PC-VCF's `context_scalars`, its exo fallback conditioning, and
    # one dimension of the MVS attention context), which is why the effect showed up as an
    # exact 0.0000 with zero subjects improved or harmed rather than as an error.
    # Match the with-condition explicitly; anything else is no-exo.
    df["exo"] = cond.str.contains(r"with[_ ]?exo", case=False, regex=True).astype(int)
    if "condition" in man and df["exo"].nunique() < 2:
        log.warning("exo is single-class after parsing (%s). Check the `condition` labels "
                    "in the manifest — every downstream use of `exo` will be inert.",
                    df["exo"].value_counts().to_dict())
    df["trial_index"] = df["trial"].map(_num)

    n_raw = len(df)
    df = df.dropna(subset=["borg", "vas", "trial_index"]).reset_index(drop=True)

    # How many npz files actually exist, checked once and up front rather than discovered
    # as a mysteriously small trial count at the end of a two-hour run.
    n_present = 0
    if df["npz_file"] is not None and df["npz_file"].notna().any():
        n_present = int(sum(bool(f) and Path(str(f)).exists()
                            for f in df["npz_file"].fillna("")))

    report = {
        "manifest": str(manifest), "n_rows_in_manifest": n_raw,
        "n_rows_with_labels": int(len(df)),
        "dropped_missing_labels": int(n_raw - len(df)),
        "n_npz_present": n_present,
        "n_npz_missing": int(len(df) - n_present),
        "n_subjects": int(df["participant"].nunique()),
        "columns_used": {"borg": borg.name, "vas": vas.name},
    }
    if report["n_npz_missing"]:
        log.warning("%d of %d trials have no readable npz file on disk — those trials "
                    "will be dropped during extraction, NOT imputed",
                    report["n_npz_missing"], len(df))
    log.info("manifest: %d trials, %d subjects (%d rows dropped for missing labels)",
             len(df), report["n_subjects"], report["dropped_missing_labels"])

    def provider(row) -> Optional[Tuple]:
        """-> (eeg [W,Te,Ch], emg [W,Tm,C], channel names, fs_eeg, fs_emg) or None.

        The two rates are returned SEPARATELY and are not reconciled. EEG arrives near
        128 Hz and EMG near 1259 Hz; resampling EMG down to the EEG rate — which the old
        pipeline did — caps its Nyquist at 64 Hz and destroys the median-frequency fatigue
        marker. Each feature extractor is handed the rate that belongs to its modality.
        """
        f = row.get("npz_file")
        if not f or not Path(str(f)).exists():
            return None
        try:
            d = np.load(str(f), allow_pickle=True)
        except Exception as e:
            log.debug("unreadable npz %s: %s", f, type(e).__name__)
            return None
        eeg = next((d[k] for k in EEG_KEYS if k in d), None)
        emg = next((d[k] for k in EMG_KEYS if k in d), None)
        if eeg is None or emg is None:
            return None
        nm = next((d[k] for k in NAME_KEYS if k in d), None)
        from .config import EMOTIV_14
        names = [str(x) for x in nm] if nm is not None else list(EMOTIV_14)
        fs_e = float(d["fs_eeg"]) if "fs_eeg" in d else float(fs)
        fs_m = float(d["fs_emg"]) if "fs_emg" in d else float(fs)
        return (np.asarray(eeg, float), np.asarray(emg, float), names, fs_e, fs_m)

    return df, provider, report


# --------------------------------------------------------------------- synthetic
def make_synthetic(n_subjects: int = 12, trials_per: int = 24, fs: float = 128.0,
                   seed: int = 0, n_windows: Tuple[int, int] = (3, 12), T: int = 1024,
                   n_emg_ch: int = 4, unique_head_frac: float = 0.35,
                   fs_emg: float = 1259.259258457829
                   ) -> Tuple[pd.DataFrame, Callable, Dict]:
    """Development data with the real geometry AND a planted complementarity structure.

    A per-subject `emg_quality` is drawn; for low-quality subjects the latent fatigue signal
    is routed into the EEG channels instead of the EMG channels, so the fusion code paths can
    be tested against a known answer. Used only when a script runs without --manifest.
    """
    from .config import EMOTIV_14
    rng = np.random.default_rng(seed)
    rows: List[Dict] = []
    store: Dict[int, Tuple] = {}
    names = list(EMOTIV_14)
    n_eeg = len(names)

    for si in range(n_subjects):
        pid = f"P{si + 1:02d}"
        # a third of subjects are "EMG-hard": their fatigue signal lives in the head sensor
        emg_quality = float(rng.uniform(0.15, 1.0))
        head_carries = 1.0 - emg_quality if rng.random() < unique_head_frac else 0.15
        off_b, off_v = rng.uniform(0, 3), rng.uniform(0, 20)
        for t in range(trials_per):
            fatigue = t / max(trials_per - 1, 1)              # latent, monotone in session
            noise_b, noise_v = rng.normal(0, 0.6), rng.normal(0, 4.0)
            borg = np.clip(off_b + 7.0 * fatigue + noise_b, 0, 10)
            vas = np.clip(off_v + 70.0 * fatigue + noise_v, 0, 100)
            W = int(rng.integers(n_windows[0], n_windows[1] + 1))

            # EMG: amplitude rises and median frequency falls with fatigue, scaled by
            # this subject's EMG quality
            Tm = int(round(T / fs * fs_emg))
            emg = rng.normal(0, 1.0, (W, Tm, n_emg_ch))
            amp = 1.0 + 1.2 * fatigue * emg_quality
            emg *= amp
            tm = np.arange(Tm) / fs_emg
            # median frequency falls with fatigue — the classical marker, now generated in
            # a band the native EMG rate can actually represent
            mdf_shift = 120.0 - 45.0 * fatigue * emg_quality
            for c in range(n_emg_ch):
                emg[:, :, c] += 0.8 * emg_quality * np.sin(2 * np.pi * mdf_shift * tm)
            tt = np.arange(T) / fs

            # EEG: pink-ish background, plus the routed fatigue signal.
            # A shared common-mode component is added first because it is physically
            # real — every electrode is measured against the same reference, which is why
            # channels on an actual recording are strongly inter-correlated. Without it the
            # synthetic montage looks like 14 independent noise sources and any
            # channel-integrity detector correctly flags all of them.
            common = rng.normal(0, 6.0, (W, T, 1))
            eeg = rng.normal(0, 3.0, (W, T, n_eeg)) + common
            # alpha attenuation with fatigue at posterior sites
            alpha_amp = 6.0 * (1.0 - 0.6 * fatigue * head_carries)
            for ch in (5, 6, 7, 8):
                eeg[:, :, ch] += alpha_amp * np.sin(2 * np.pi * 10.0 * tt + rng.uniform(0, 6))
            # frontal theta rise
            theta_amp = 2.0 + 4.0 * fatigue * head_carries
            for ch in (0, 2, 11, 13):
                eeg[:, :, ch] += theta_amp * np.sin(2 * np.pi * 6.0 * tt + rng.uniform(0, 6))
            # blinks: rate rises with fatigue
            n_blink = int(rng.poisson(1.0 + 4.0 * fatigue * head_carries))
            for _ in range(n_blink):
                w = int(rng.integers(0, W)); p = int(rng.integers(50, T - 50))
                shape = np.exp(-0.5 * ((np.arange(T) - p) / 12.0) ** 2)
                for ch in (0, 1, 12, 13):
                    eeg[:, :, ch][w] += 90.0 * shape
            # cranial EMG bracing at temporal sites
            brace = 1.0 + 2.0 * fatigue * head_carries
            for ch in (4, 9):
                eeg[:, :, ch] += brace * rng.normal(0, 3.0, (W, T)) \
                    * np.sin(2 * np.pi * 35.0 * tt)
            # motion band
            for ch in range(n_eeg):
                eeg[:, :, ch] += (1.5 + 2.0 * fatigue * head_carries) \
                    * np.sin(2 * np.pi * 1.6 * tt + rng.uniform(0, 6))

            ix = len(rows)
            store[ix] = (eeg, emg, names, fs, fs_emg)
            rows.append({"participant": pid, "trial": f"T{t + 1:03d}", "posture": "na",
                         "borg": borg, "vas": vas, "npz_file": None, "exo": 0,
                         "trial_index": float(t + 1),
                         "_emg_quality": emg_quality, "_head_carries": head_carries})

    df = pd.DataFrame(rows)
    truth = df[["participant", "_emg_quality", "_head_carries"]].drop_duplicates(
        "participant").reset_index(drop=True)
    df = df.drop(columns=["_emg_quality", "_head_carries"])

    def provider(row):
        # positional lookup: the synthetic frame is built in index order and never resorted
        name = row.name
        return store.get(int(name)) if name is not None else None

    report = {"manifest": "SYNTHETIC", "n_rows_in_manifest": len(df),
              "n_rows_with_labels": len(df), "dropped_missing_labels": 0,
              "n_npz_present": len(df), "n_npz_missing": 0,
              "n_subjects": int(df["participant"].nunique()),
              "synthetic_ground_truth": truth.to_dict("records")}
    log.info("synthetic: %d trials, %d subjects, planted head-complementarity on the "
             "low-EMG-quality subjects", len(df), df["participant"].nunique())
    return df, provider, report
