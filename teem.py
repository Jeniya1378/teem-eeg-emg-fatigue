"""Command-line runner for the TEEM pipeline.

    teem list                      stages, their commands and whether each has finished
    teem check                     Python packages and the layout of the raw data
    teem run all                   every stage in order (finished stages are skipped)
    teem run 2 5                   chosen stages (number or name)
    teem run --from 4              stage 4 to the end
    teem run 5 -- --only proposed  options after "--" go to the stage's script
    teem show 5                    print the command a stage runs

Common options: --raw-root (default "Raw Dataset"), --workdir (folder with the raw data and the outputs; default:
current folder), --jobs N, --force (rerun finished stages), --dry-run (print the commands only).
Without installation, use "python teem.py ..." from the project root.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parent
MANIFEST = "cdfn_v9_data/v9_manifest.csv"


@dataclass
class Stage:
    key: str
    name: str
    module: str
    args: List[str]
    done: List[str]                       # files that exist once the stage has finished
    title: str
    jobs: bool = False                    # the script takes --jobs
    raw: bool = False                     # the script takes --raw-root
    needs: List[str] = field(default_factory=list)    # outputs of earlier stages the script cannot run without


STAGES: List[Stage] = [
    Stage("0a", "ingest", "cdfn_v9.ingest", ["--out-dir", "cdfn_v9_data"], [MANIFEST],
          "Ingest: raw exports to 8-s windows, survey ratings, trial manifest", raw=True),
    Stage("0b", "labels-mental", "cdfn_v9.run_span_mental", ["--manifest", MANIFEST],
          ["span_mental/results/trial_scores_all.csv", "mental_features.pkl"],
          "Trial list and ratings (mental)", needs=[MANIFEST]),
    Stage("0c", "labels-physical", "cdfn_v9.run_span_physical", ["--manifest", MANIFEST],
          ["span_physical/results/trial_scores_all.csv", "physical_features.pkl"],
          "Trial list and ratings (physical)", needs=[MANIFEST]),
    Stage("1", "trial-times", "cdfn_v14_3_posture.extract_trial_times", ["--manifest", MANIFEST],
          ["trial_times/trial_order.csv"], "Trial start times and session order", raw=True, needs=[MANIFEST]),
    Stage("2", "channel", "cdfn_v14_3_posture.run_channel_fusion", [],
          ["channel_fusion/scores_channel.csv"],
          "Trial table, targets, task-context models, per-channel features", jobs=True,
          needs=["span_mental/results/trial_scores_all.csv", "span_physical/results/trial_scores_all.csv",
                 "mental_features.pkl", "physical_features.pkl", "trial_times/trial_order.csv"]),
    Stage("3", "baselines", "cdfn_v14_3_posture.run_baselines_plain", ["--manifest", MANIFEST],
          ["baselines_plain/scores_plain.csv"], "Published and basic baselines (signals only)", jobs=True,
          needs=[MANIFEST, "channel_fusion/scores_channel.csv"]),
    Stage("4", "preprocess", "cdfn_v14_3_posture.run_preprocessing", ["--manifest", MANIFEST],
          ["pipeline_v7/trial_features_v7.npz", "final_v2/window_features.npz"],
          "Preprocessing of the raw recordings", jobs=True, raw=True,
          needs=[MANIFEST, "channel_fusion/scores_channel.csv"]),
    Stage("5", "train", "cdfn_v14_3_posture.run_final", ["--manifest", MANIFEST],
          ["final_v2/scores_final.csv"], "TEEM, ablations and window lengths", jobs=True, raw=True,
          needs=["channel_fusion/scores_channel.csv", "pipeline_v7/trial_features_v7.npz"]),
    Stage("6", "paper", "cdfn_v14_3_posture.make_paper_results", [],
          ["paper_results/paper_results.md"], "Paper tables and figures",
          needs=["final_v2/scores_final.csv", "channel_fusion/scores_channel.csv"]),
    Stage("7", "context", "cdfn_v14_3_posture.context_value",
          ["--final-dir", "final_v2", "--channel-dir", "channel_fusion", "--out-dir", "context_value"],
          ["context_value/context_value.md"], "EEG and EMG beyond the task record (planned contrasts)",
          needs=["final_v2/scores_final.csv", "channel_fusion/scores_channel.csv"]),
    Stage("8", "fusion", "cdfn_v14_3_posture.fusion_value",
          ["--final-dir", "final_v2", "--channel-dir", "channel_fusion", "--out-dir", "fusion_value"],
          ["fusion_value/fusion_value.md"], "Signal contribution analyses",
          needs=["final_v2/scores_final.csv", "channel_fusion/scores_channel.csv"]),
    Stage("9", "revision", "cdfn_v14_3_posture.revision_outputs", [], ["revision/revision_tables.md"],
          "Tables 2-4 of the paper",
          needs=["paper_results/paper_results.md", "context_value/context_value.md"]),
]
BY_KEY = {s.key: s for s in STAGES} | {s.name: s for s in STAGES}
PACKAGES = {"numpy": "numpy", "pandas": "pandas", "scipy": "scipy", "sklearn": "scikit-learn", "torch": "torch",
            "matplotlib": "matplotlib", "PIL": "pillow", "pptx": "python-pptx", "joblib": "joblib", "xgboost": "xgboost"}


def finished(s: Stage, wd: Path) -> bool:
    return all((wd / f).exists() for f in s.done)


def command(s: Stage, a, passthrough: List[str]) -> List[str]:
    cmd = [sys.executable, "-m", s.module, *s.args]
    if s.raw:
        cmd += ["--raw-root", a.raw_root]
    if s.jobs and a.jobs:
        cmd += ["--jobs", str(a.jobs)]
    return cmd + passthrough


def pick(a) -> List[Stage]:
    if a.from_stage:
        if a.from_stage not in BY_KEY:
            sys.exit(f"unknown stage '{a.from_stage}' (see: teem list)")
        return STAGES[STAGES.index(BY_KEY[a.from_stage]):]
    if not a.stages or a.stages == ["all"]:
        return list(STAGES)
    bad = [k for k in a.stages if k not in BY_KEY]
    if bad:
        sys.exit(f"unknown stage(s) {', '.join(bad)} (see: teem list)")
    chosen = {BY_KEY[k].key for k in a.stages}
    return [s for s in STAGES if s.key in chosen]


def cmd_list(a) -> int:
    wd = Path(a.workdir).resolve()
    print(f"work folder: {wd}\n")
    print(f"  {'stage':6s}{'name':17s}{'status':10s}description")
    for s in STAGES:
        print(f"  {s.key:6s}{s.name:17s}{'done' if finished(s, wd) else '-':10s}{s.title}")
    print("\nRun all: teem run all   |   one stage: teem run <stage>   |   command of a stage: teem show <stage>")
    return 0


def cmd_show(a) -> int:
    for s in pick(a):
        print(f"[{s.key} {s.name}] " + " ".join(f'"{c}"' if " " in c else c for c in command(s, a, a.passthrough)))
    return 0


def cmd_check(a) -> int:
    ok = True
    print(f"Python {sys.version.split()[0]}", "ok" if sys.version_info >= (3, 10) else "-> needs 3.10 or newer")
    ok &= sys.version_info >= (3, 10)
    missing = [pip for mod, pip in PACKAGES.items() if importlib.util.find_spec(mod) is None]
    print("packages", "ok" if not missing else f"-> missing: {' '.join(missing)} (pip install -r requirements.txt)")
    ok &= not missing

    wd = Path(a.workdir).resolve()
    raw = Path(a.raw_root)
    raw = raw if raw.is_absolute() else wd / raw
    if not raw.is_dir():
        if (wd / MANIFEST).exists():
            print(f"raw data: {raw} not found; the manifest exists, so only stages that need the raw files "
                  f"(0a, 1, 4, 5) will fail")
        else:
            print(f"raw data -> {raw} not found (use --raw-root)")
            ok = False
        return 0 if ok else 1
    parts = sorted(d for d in raw.iterdir() if d.is_dir())
    print(f"raw data: {raw}  ({len(parts)} participant folders)")
    problems = 0
    for d in parts:
        issues = []
        for sub in ("EEG_dataset", "EMG_dataset"):
            if not any((d / sub).glob("*.csv")):
                issues.append(f"no {sub}/*.csv")
        if not (d / "merged_survey_responses.csv").exists():
            issues.append("no merged_survey_responses.csv")
        if not any((d / "MVIC").glob("*.csv")):
            issues.append("no MVIC/*.csv (MVIC reference will be estimated)")
        if issues:
            problems += 1
            print(f"  {d.name}: " + "; ".join(issues))
    print("  every participant folder complete" if not problems else f"  {problems} folder(s) with notes above")
    return 0 if ok else 1


def cmd_run(a) -> int:
    wd = Path(a.workdir).resolve()
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    stages = pick(a)
    for s in stages:
        if finished(s, wd) and not a.force:
            print(f"[{s.key} {s.name}] finished earlier, skipped (--force to rerun)")
            continue
        missing = [f for f in s.needs if not (wd / f).exists()]
        if missing and not a.dry_run:
            print(f"[{s.key} {s.name}] cannot start: missing {', '.join(missing)} (run the earlier stages first)",
                  file=sys.stderr)
            return 2
        cmd = command(s, a, a.passthrough)
        print(f"[{s.key} {s.name}] {s.title}\n  " + " ".join(cmd[1:]), flush=True)
        if a.dry_run:
            continue
        t0 = time.time()
        rc = subprocess.call(cmd, cwd=wd, env=env)
        if rc != 0:
            print(f"[{s.key} {s.name}] failed (exit code {rc}). Fix the problem and rerun; "
                  f"finished work is cached.", file=sys.stderr)
            return rc
        print(f"[{s.key} {s.name}] done in {(time.time() - t0) / 60:.1f} min", flush=True)
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    passthrough: List[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, passthrough = argv[:i], argv[i + 1:]

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--workdir", default=".", help="folder with the raw data and the outputs (default: .)")
    common.add_argument("--raw-root", default="Raw Dataset", help='raw data folder (default: "Raw Dataset")')

    ap = argparse.ArgumentParser(prog="teem", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("list", parents=[common], help="stages and their status").set_defaults(fn=cmd_list)
    sub.add_parser("check", parents=[common], help="packages and raw data layout").set_defaults(fn=cmd_check)
    for name, fn, hlp in (("run", cmd_run, "run stages"), ("show", cmd_show, "print stage commands")):
        p = sub.add_parser(name, parents=[common], help=hlp)
        p.add_argument("stages", nargs="*", help="stage numbers or names, or 'all' (default: all)")
        p.add_argument("--from", dest="from_stage", default="", help="run from this stage to the end")
        p.add_argument("--jobs", type=int, default=0, help="parallel processes for stages 2-5 (default: all cores but one)")
        p.add_argument("--force", action="store_true", help="rerun stages that have finished")
        p.add_argument("--dry-run", action="store_true", help="print the commands without running them")
        p.set_defaults(fn=fn)
    a = ap.parse_args(argv)
    a.passthrough = passthrough
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
