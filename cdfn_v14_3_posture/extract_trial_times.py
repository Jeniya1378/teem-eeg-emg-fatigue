"""Stage 1: start time of every trial, for the session order and the time between trials.

Each trial's time is taken from the best available source, checked against the known order of the repetitions
(repetitions 1, 2, 3 of one activity and exoskeleton condition were done in that order). Sources tried: the
manifest's trial number; the raw EEG/EMG files (EDF/BDF header, date-time in CSV header lines or the first
timestamp, time fields in MAT/NPZ files, file times as a fallback); the feature caches of stages 0b-0c.

Outputs (--out-dir, default ./trial_times):
    trial_order.csv        trial_key and start time from the best source (read by stages 2 and 3)
    trial_times_all.csv    every candidate time per trial
    trial_times_report.md  which source was used and how it passed the order check
Run:  python -m cdfn_v14_3_posture.extract_trial_times --manifest cdfn_v9_data/v9_manifest.csv --raw-root "Raw Dataset"
      (--raw-root: folder searched by file name when the stored raw paths no longer exist)
"""
from __future__ import annotations

import argparse
import datetime as dt
import logging
import os
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger("extract_trial_times")
DT_PATTERNS = [
    (re.compile(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})[ T_]+(\d{1,2})[:.](\d{2})[:.](\d{2})(?:[.,](\d+))?"), "ymd"),
    (re.compile(r"(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})[ T_,]+(\d{1,2})[:.](\d{2})[:.](\d{2})(?:[.,](\d+))?"), "mdy"),
]


def parse_dt_text(text):
    for rx, kind in DT_PATTERNS:
        m = rx.search(text)
        if m:
            g = [int(x) if x else 0 for x in m.groups()[:6]]
            frac = float("0." + m.group(7)) if m.group(7) else 0.0
            try:
                if kind == "ymd":
                    t = dt.datetime(g[0], g[1], g[2], g[3], g[4], g[5])
                else:
                    a, b = g[0], g[1]
                    mo, da = (a, b) if a <= 12 else (b, a)
                    t = dt.datetime(g[2], mo, da, g[3], g[4], g[5])
                return t.timestamp() + frac
            except ValueError:
                continue
    m = re.search(r"\b(1[5-9]\d{8}(?:\.\d+)?)\b", text)        # Unix seconds (2017-2033)
    return float(m.group(1)) if m else None


def edf_start(path):
    with open(path, "rb") as f:
        h = f.read(256)
    try:
        d, t = h[168:176].decode().strip(), h[176:184].decode().strip()
        dd, mm, yy = (int(x) for x in d.split("."))
        hh, mi, ss = (int(x) for x in t.split("."))
        yy += 2000 if yy < 85 else 1900
        return dt.datetime(yy, mm, dd, hh, mi, ss).timestamp()
    except Exception:
        return None


def text_start(path):
    """Header date-time, else first value of a timestamp column."""
    try:
        with open(path, "r", errors="ignore") as f:
            head = [line for _, line in zip(range(30), f)]
    except Exception:
        return None, None
    hdr = None
    for line in head[:10]:
        if re.search(r"(record|start|date|time|created|acquisition)", line, re.I):
            hdr = parse_dt_text(line)
            if hdr:
                break
    first = None
    for i, line in enumerate(head):
        cells = [c.strip().strip('"') for c in re.split(r"[,\t;]", line)]
        tcol = [k for k, c in enumerate(cells) if re.fullmatch(r"(original)?\s*time\s*stamp|timestamp|time_stamp", c, re.I)]
        if tcol and i + 1 < len(head):
            nxt = [c.strip().strip('"') for c in re.split(r"[,\t;]", head[i + 1])]
            try:
                v = float(nxt[tcol[0]])
                first = v if v > 1e9 else None
            except (ValueError, IndexError):
                pass
            break
    return hdr, first


def mat_or_npz_time(path):
    try:
        if str(path).lower().endswith(".npz"):
            z = np.load(path, allow_pickle=True)
            items = {k: z[k] for k in z.files}
        else:
            from scipy.io import loadmat
            items = {k: v for k, v in loadmat(path).items() if not k.startswith("__")}
        for k, v in items.items():
            if re.search(r"(time|stamp|start|date)", k, re.I):
                a = np.asarray(v).ravel()
                if a.size and a.dtype.kind in "fiu" and np.isfinite(a[0]) and a[0] > 1e9:
                    return float(a[0])
                if a.size and a.dtype.kind in "US":
                    t = parse_dt_text(str(a[0]))
                    if t:
                        return t
    except Exception:
        return None
    return None


class Resolver:
    """Find a file by its stored path, or by name under the search roots. When several files share the
    name (e.g. two participants recorded on the same date), keep the one whose folder names the participant."""
    def __init__(self, roots):
        self.roots = [Path(r) for r in roots if r]
        self.index = None
        self.ambiguous = 0

    def _build(self):
        self.index = {}
        for r in self.roots:
            if r.exists() and r != Path("."):
                for f in r.rglob("*"):
                    if f.is_file():
                        self.index.setdefault(f.name.lower(), []).append(f)

    def __call__(self, p, participant=None):
        if p is None or (isinstance(p, float) and np.isnan(p)) or str(p).strip() in ("", "nan", "None"):
            return None
        p = str(p).strip()
        for cand in (Path(p), Path(p.replace("\\", "/"))):
            if cand.exists():
                return cand
            for r in self.roots:
                if (r / cand).exists():
                    return r / cand
        if self.index is None:
            self._build()
        hits = list(dict.fromkeys(self.index.get(Path(p.replace("\\", "/")).name.lower(), [])))
        if len(hits) <= 1:
            return hits[0] if hits else None
        if participant is not None:
            num = re.sub(r"\D", "", str(participant)).lstrip("0") or "0"
            rx = re.compile(rf"(?i)(?:^|[^a-z0-9])(?:p|s|sub|subject|participant)[ _-]*0*{num}(?!\d)")
            mine = [h for h in hits if rx.search(str(h.parent))]
            if len(mine) == 1:
                return mine[0]
        self.ambiguous += 1
        return None


def file_times(path):
    out = {"header": None, "first_ts": None, "mtime": None, "ctime": None}
    if path is None:
        return out
    st = os.stat(path)
    out["mtime"], out["ctime"] = st.st_mtime, st.st_ctime
    ext = path.suffix.lower()
    if ext in (".edf", ".bdf"):
        out["header"] = edf_start(path)
    elif ext in (".csv", ".txt", ".tsv"):
        out["header"], out["first_ts"] = text_start(path)
    elif ext in (".mat", ".npz"):
        out["header"] = mat_or_npz_time(path)
    return out


def check(times, s, cell, rep):
    """Coverage, share of cells whose repetitions are in time order, ties, span per participant."""
    d = pd.DataFrame({"s": s, "cell": cell, "rep": rep, "t": times})
    cov = d.t.notna().mean()
    g = d.dropna().groupby(["s", "cell"])
    orders = [bool(np.all(np.diff(x.sort_values("rep").t.to_numpy()) > 0)) for _, x in g if len(x) > 1]
    ties = d.dropna().duplicated(["s", "t"]).mean() if cov else np.nan
    span = d.dropna().groupby("s").t.agg(lambda v: (v.max() - v.min()) / 3600).median() if cov else np.nan
    return {"coverage": cov, "repetitions_in_order": float(np.mean(orders)) if orders else np.nan,
            "same_time_share": ties, "median_session_span_h": span}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser("extract_trial_times")
    ap.add_argument("--manifest", default="cdfn_v9_data/v9_manifest.csv")
    ap.add_argument("--raw-root", action="append", default=[], help="folder(s) to search for raw files by name")
    ap.add_argument("--caches", nargs="*", default=["mental_features.pkl", "physical_features.pkl"])
    ap.add_argument("--out-dir", default="./trial_times")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, datefmt="%H:%M:%S", format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    man_path = Path(args.manifest)
    m = pd.read_csv(man_path)
    md = ["# Trial timing extraction", "", f"manifest: {man_path} ({len(m)} rows), columns {list(m.columns)}", ""]
    m["trial_key"] = m["npz_file"].astype(str).map(lambda p: Path(p.replace("\\", "/")).name)
    rep = m["trial_key"].str.extract(r"__t(\d+)", expand=False).astype(float)
    if rep.isna().any() and "trial" in m:
        rep = rep.fillna(pd.to_numeric(m["trial"], errors="coerce"))
    exo = np.where(m["trial_key"].str.contains("with_exo"), "with", "without")
    s = m["participant"].astype(str).to_numpy()
    cell = np.array([f"{a}|{e}" for a, e in zip(m["posture"].astype(str), exo)])
    # what does the manifest 'trial' column hold?
    if "trial" in m:
        tr = pd.to_numeric(m["trial"], errors="coerce")
        per = tr.groupby(s).agg(["min", "max", "nunique", "count"])
        md += ["## Manifest 'trial' column", "", f"values per participant: min {per['min'].min():g}-{per['min'].max():g}, "
               f"max {per['max'].min():g}-{per['max'].max():g}, distinct {per['nunique'].min()}-{per['nunique'].max()} "
               f"for {per['count'].min()}-{per['count'].max()} trials.", ""]
    roots = [man_path.parent, man_path.parent / "windows", Path(".")] + args.raw_root
    res = Resolver(roots)
    rows, examples = [], []
    for i, r in m.iterrows():
        row = {"trial_key": r.trial_key, "participant": s[i], "cell": cell[i], "rep": rep.iloc[i]}
        npz = res(r["npz_file"], s[i])
        srcs = {"eeg": r.get("eeg_source"), "emg": r.get("emg_source")}
        if npz is not None:
            try:
                z = np.load(npz, allow_pickle=True)
                for k in ("eeg", "emg"):
                    if f"{k}_file" in z.files and not srcs[k]:
                        srcs[k] = str(np.asarray(z[f"{k}_file"]).ravel()[0])
                    if f"{k}_file" in z.files:
                        row[f"{k}_file_in_npz"] = str(np.asarray(z[f"{k}_file"]).ravel()[0])
            except Exception as e:
                row["npz_error"] = str(e)[:80]
        for k, p in srcs.items():
            q = res(p, s[i])
            row[f"{k}_source"] = p
            row[f"{k}_found"] = q is not None
            for kk, v in file_times(q).items():
                row[f"{k}_{kk}"] = v
            if i < 3:
                examples.append(f"{r.trial_key}: {k} source {p!r} -> {'found ' + str(q) if q else 'NOT FOUND'}")
        if "trial" in m:
            row["manifest_trial"] = pd.to_numeric(r["trial"], errors="coerce")
        rows.append(row)
    T = pd.DataFrame(rows)
    T.to_csv(out / "trial_times_all.csv", index=False)
    md += ["## Raw files", "", "```", *examples, "```", "",
           f"EEG source found for {T.get('eeg_found', pd.Series([False])).mean():.0%} of trials, EMG for "
           f"{T.get('emg_found', pd.Series([False])).mean():.0%}. Distinct EEG source files: "
           f"{T['eeg_source'].nunique() if 'eeg_source' in T else 0} (if this is ~26, there is one file per "
           "session and trial onsets must come from event markers). File names shared by several participants and "
           f"not resolvable by folder name: {res.ambiguous}.", ""]
    # evaluate candidates
    cands = [c for c in T.columns if re.match(r"(eeg|emg)_(header|first_ts|mtime|ctime)$", c) or c == "manifest_trial"]
    md += ["## Candidate time sources", "", "| Source | Coverage | Repetitions in time order | Same time share | Median session span (h) |",
           "|---|---|---|---|---|"]
    scores = {}
    for c in cands:
        v = pd.to_numeric(T[c], errors="coerce").to_numpy(float)
        ck = check(v, s, cell, rep.to_numpy(float))
        scores[c] = ck
        md.append(f"| {c} | {ck['coverage']:.0%} | {ck['repetitions_in_order']:.0%} | {ck['same_time_share']:.0%} | "
                  f"{ck['median_session_span_h']:.2f} |")
    good = [c for c, k in scores.items() if k["coverage"] > 0.95 and k["repetitions_in_order"] > 0.95
            and k["same_time_share"] < 0.05 and 0.2 <= (k["median_session_span_h"] or 0) <= 12]   # a plausible session
    best = max(good, key=lambda c: (scores[c]["repetitions_in_order"], c.endswith(("header", "first_ts")))) if good else None
    if best:
        pd.DataFrame({"trial_key": T.trial_key, "start_time": pd.to_numeric(T[best], errors="coerce")}).to_csv(
            out / "trial_order.csv", index=False)
        md += ["", f"**Best source: {best}.** Written to trial_order.csv. Next: "
               "`python -m cdfn_v14_3_posture.run_channel_fusion`", ""]
    else:
        md += ["", "**No source passes** (needs > 95% coverage, repetitions in time order, distinct times, and a session span of 0.2-12 h). "
               "If the raw files were not found, rerun with --raw-root pointing to the raw-data folder. If there is one raw "
               "file per session, the onsets are in the event markers: check this report and the segmentation code.", ""]
    # feature caches: anything that looks like onsets?
    md += ["## Feature caches", ""]
    for cpath in args.caches:
        p = Path(cpath)
        if not p.exists():
            md.append(f"- {p}: not found")
            continue
        try:
            obj = pickle.loads(p.read_bytes())
            keys = list(obj.keys()) if isinstance(obj, dict) else [type(obj).__name__]
            md.append(f"- {p}: keys {keys}")
            if isinstance(obj, dict):
                if isinstance(obj.get("df"), pd.DataFrame):
                    md.append(f"  - df columns: {list(obj['df'].columns)}")
                mk = obj.get("marker")
                if mk is not None:
                    desc = (f"DataFrame {mk.shape}, columns {list(mk.columns)[:15]}" if isinstance(mk, pd.DataFrame)
                            else f"{type(mk).__name__} {np.shape(mk)}")
                    md.append(f"  - marker: {desc}")
        except Exception as e:
            md.append(f"- {p}: could not read ({str(e)[:80]})")
    text = "\n".join(md)
    (out / "trial_times_report.md").write_text(text, encoding="utf-8")
    print("\n" + text + f"\n\n-> {out / 'trial_times_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
