"""Stage 9: Tables 2-4 of the paper, from the outputs of stages 6-8 (no training).

Table 2   TEEM and the comparators (paper_results); p = Holm-adjusted Wilcoxon test against TEEM.
Table 3   Signal and task-context rows of the ablation (seed-matched, five networks each): EMG removed, EEG removed,
          both signals removed (task context only), task context removed (signals only), concatenation instead of
          cross-modal attention; Δ = variant − TEEM over the same seeds (context_value). The fusion-average and
          temporal rows of Table 3 come from the ablation table of make_paper_results (Table S5).
Table 4   Ranking within activities: by activity (paper_results) and by type of within-activity pair
          (context_value).
Figure    Concordance of TEEM and its signal ablations by type of trial pair (not in the paper; its values are in Table S4).
Fig. 5    (forest plot and pooled pairwise ROC curves) is drawn by make_paper_results (Figure5_baselines).

Inputs:  --paper-dir paper_results, --context-dir context_value
Outputs (--out-dir, default ./revision): Table2_main.csv, Table3_ablation_signals.csv, Table4_within_activity.csv,
         Figure_by_pair_type.png/.pdf, revision_tables.md
Run:  python -m cdfn_v14_3_posture.revision_outputs
"""
from __future__ import annotations

import argparse
import io
import re
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

BLUE, LIGHT, GREY, INK = "#2a78d6", "#8dbbee", "#5f6670", "#222222"
OUTCOMES = [("Mental fatigue", "VAS", "Mental fatigue (VAS)"), ("Physical fatigue", "Borg", "Physical fatigue (Borg CR10)")]
CONFIGS = [  # key in context_value, label, contrast with TEEM (same seeds), colour
    ("EEG + context (B)", "EMG removed (EEG + task context)", "E − B", "#E69F00"),
    ("EMG + context (C)", "EEG removed (EMG + task context)", "E − C", "#009E73"),
    ("Context-only network (A)", "EEG and EMG removed (task context only)", "E − A", "#9aa1aa"),
    ("Signals-only network (no task record)", "Task context removed (signals only)", "E − signals only", "#56B4E9"),
    ("Concatenation (D)", "Concatenation instead of cross-modal attention", "E − D", "#CC79A7"),
    ("TEEM, same 5 seeds (E)", "TEEM", None, BLUE),
]
PAIRS = [("Different activities", "Different\nactivities"),
         ("Same activity, different exoskeleton condition", "Same activity,\nother exoskeleton\ncondition"),
         ("same repetition number", "… same\nrepetition\nnumber"),
         ("Same activity, same exoskeleton condition (repetitions)", "Repetitions\nwithin a\nblock")]
SIGNALS = "Signals-only network (no task record)"
FULL = "TEEM, all seeds (Table 2)"
F1_NAMES = {"EEG only (MLP)": "EEG only", "EMG only (MLP)": "EMG only", "Early fusion (MLP)": "Early fusion",
            "Late fusion (MLP)": "Late fusion", "Tryon and Trejos 2021": "(Tryon and Trejos 2021)",
            "FRFNet (Cao et al. 2026)": "FRFNet (Cao et al. 2026)", "Mehmood et al. 2023": "(Mehmood et al. 2023)"}


def read(path, **kw):
    """CSV of stages 6-7; labels written by earlier versions of the code are mapped to the current ones."""
    text = Path(path).read_text(encoding="utf-8-sig")
    text = text.replace("CMFA-Net", "TEEM").replace("Physical exertion", "Physical fatigue")
    return pd.read_csv(io.StringIO(text), **kw)


def parse(cell):
    """'0.725 [0.678, 0.771]' -> (0.725, 0.678, 0.771)."""
    m = re.match(r"\s*([+\-−]?[\d.]+)\s*\[([+\-−]?[\d.]+),\s*([+\-−]?[\d.]+)\]", str(cell))
    if not m:
        return (np.nan, np.nan, np.nan)
    return tuple(float(x.replace("−", "-")) for x in m.groups())


def fmt(v, sign=False):
    return f"{v:+.3f}".replace("-", "−") if sign else f"{v:.3f}"


def ci(t, sign=False):
    return f"{fmt(t[0], sign)} [{fmt(t[1], sign)}, {fmt(t[2], sign)}]"


def pfmt(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def row(df, outcome, pairs):
    m = (df["Outcome"] == outcome) & (df["Pairs"].str.strip() == pairs)
    assert m.sum() == 1, (outcome, pairs)
    return df[m].iloc[0]


# ---------------------------------------------------------------------------- tables
def table2(paper):
    T = read(paper / "Table2_main.csv", dtype=str).fillna("")
    T.columns = [c.replace("AUROC", "concordance") for c in T.columns]
    return T


def table3(ctx):
    B = read(ctx / "context_value_by_pairs.csv", dtype=str)
    C = read(ctx / "context_value_contrasts.csv")
    rows = []
    for key, lab, con, _ in CONFIGS:
        r = {"Variant": lab}
        for out, tag, _ in OUTCOMES:
            r[f"{tag} all pairs"] = row(B, out, "All pairs")[key]
            if con:
                q = C[(C["Outcome"] == out) & (C["Pairs"].str.strip() == "All pairs") & C["Contrast"].str.startswith(con)]
                if len(q):          # Δ reported as variant − TEEM
                    q = q.iloc[0]
                    r[f"{tag} Δ vs E [95% CI]"] = ci((-q["Δ"], -q["CI high"], -q["CI low"]), sign=True)
                    ph = q.get("p (Holm, primary)")
                    r[f"{tag} p (Holm)"] = pfmt(ph) if pd.notna(ph) and str(ph) != "" else "not in family"
                else:
                    r[f"{tag} Δ vs E [95% CI]"], r[f"{tag} p (Holm)"] = "rerun context_value", ""
            else:
                r[f"{tag} Δ vs E [95% CI]"], r[f"{tag} p (Holm)"] = "—", "—"
            r[f"{tag} same activity, other exoskeleton condition"] = row(B, out, "Same activity, different exoskeleton condition")[key]
        rows.append(r)
    return pd.DataFrame(rows)


def table4(paper, ctx):
    A = read(paper / "TableS8_within_activity.csv", dtype=str)
    B = read(ctx / "context_value_by_pairs.csv", dtype=str)
    rows = [{"Group": "(a) By activity (all same-activity pairs)", "Rows": ""}]
    for _, r in A.iterrows():
        rows.append({"Group": r["Activity"], **{f"{t} concordance [95% CI]": r[f"{o} AUROC [95% CI]"] for o, t, _ in OUTCOMES},
                     **{f"{t} participants": r[f"{o} participants"] for o, t, _ in OUTCOMES}})
    rows.append({"Group": "(b) By type of within-activity pair", "Rows": ""})
    for pl, lab in [("without exoskeleton", "Repetitions within a block, without exoskeleton"),
                    ("with exoskeleton", "Repetitions within a block, with exoskeleton"),
                    ("Same activity, different exoskeleton condition", "Same activity, other exoskeleton condition"),
                    ("same repetition number", "… same repetition number")]:
        r = {"Group": lab}
        for o, t, _ in OUTCOMES:
            x = row(B, o, pl)
            r[f"{t} concordance [95% CI]"], r[f"{t} participants"] = x[FULL], x["Participants"]
            r[f"{t} session order alone"] = f"{parse(x['Order rule (later trial higher)'])[0]:.3f}"
        rows.append(r)
    return pd.DataFrame(rows).drop(columns=["Rows"]).fillna("")


# ---------------------------------------------------------------------------- figures
def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.edgecolor": "#9a9a9a",
                         "axes.linewidth": 0.6, "xtick.color": "#444", "ytick.color": "#222"})


def figure_pairs(ctx, out):
    style()
    B = read(ctx / "context_value_by_pairs.csv", dtype=str)
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.2), sharey=True, gridspec_kw={"wspace": 0.08})
    fig.subplots_adjust(left=0.08, right=0.995, top=0.79, bottom=0.22)
    off = np.linspace(-0.28, 0.28, len(CONFIGS))
    for c, (ax, (o, t, name)) in enumerate(zip(axes, OUTCOMES)):
        ax.axhline(0.5, color="#bbbbbb", lw=0.6, zorder=0)
        for i, (pl, plab) in enumerate(PAIRS):
            x = row(B, o, pl)
            if i:
                ax.axvline(i - 0.5, color="#eeeeee", lw=0.6, zorder=0)
            for j, (key, lab, _, col) in enumerate(CONFIGS):
                if key not in x.index:
                    continue
                m, lo, hi = parse(x[key])
                full = lab == "TEEM"
                ax.plot([i + off[j]] * 2, [lo, hi], color=col, lw=1.8 if full else 1.3, zorder=2)
                ax.plot(i + off[j], m, "o", ms=5.0 if full else 4.0, mfc=col, mec="white", mew=0.8, zorder=3)
        ax.set_xticks(range(len(PAIRS)))
        ax.set_xticklabels([p[1] for p in PAIRS], fontsize=6.4)
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(-0.5, len(PAIRS) - 0.5)
        ax.set_ylim(0.30, 1.0)
        if c == 0:
            ax.set_ylabel("Pairwise concordance (95% CI)")
        ax.grid(axis="y", color="#f0f0f0", lw=0.5)
        ax.set_axisbelow(True)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
        ax.set_title(f"({'ab'[c]}) {name}", loc="left", fontsize=7.8, color=INK, pad=4)
    h = [Line2D([0], [0], color=col, marker="o", lw=1.3, ms=4, mec="white", label=lab) for _, lab, _, col in CONFIGS]
    fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, fontsize=6.2, bbox_to_anchor=(0.54, 0.995),
               handlelength=1.6, columnspacing=1.2)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"Figure_by_pair_type.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paper-dir", default="paper_results")
    ap.add_argument("--context-dir", default="context_value")
    ap.add_argument("--out-dir", default="revision")
    a = ap.parse_args(argv)
    paper, ctx, out = Path(a.paper_dir), Path(a.context_dir), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    T2, T3, T4 = table2(paper), table3(ctx), table4(paper, ctx)
    T2.to_csv(out / "Table2_main.csv", index=False)
    T3.to_csv(out / "Table3_ablation_signals.csv", index=False)
    T4.to_csv(out / "Table4_within_activity.csv", index=False)
    figure_pairs(ctx, out)
    md = ["# Revised Tables 2-4", ""]
    for name, T in (("Table 2", T2), ("Table 3", T3), ("Table 4", T4)):
        md += [f"## {name}", "", T.to_markdown(index=False, disable_numparse=True), ""]
    (out / "revision_tables.md").write_text("\n".join(md), encoding="utf-8")
    print(f"written to {out}")


if __name__ == "__main__":
    main()
