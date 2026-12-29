"""Stage 7: how much do EEG and EMG add beyond the task record? (no training)

Compares, for each outcome and type of trial pair, the saved held-out scores of:
  the order rule (the later trial has the higher rating; trial start time only), the linear task-context model,
  the context-only network (A), EEG + context (B), EMG + context (C), concatenation (D), TEEM on the same five
  seeds (E), the average of the EEG and EMG arms, and z(linear context) + z(signals-only network).

Analysis plan fixed before running (Dec 15, 2026; docs/analysis_plan_2026-12-15.md):
  outcomes   within-participant z-scored VAS and Borg CR10
  pairs      two trials of one participant whose ratings differ by >= 0.6 SD, oriented per outcome; rating ties
             excluded; score ties count 1/2
  metric     per-participant share of correctly ordered pairs (pairwise concordance), averaged over participants
             with >= 3 pairs; participant bootstrap of paired differences; two-sided Wilcoxon signed-rank
  primary    E - A, E - linear context, A - linear context, E - B, E - C, E - D, Holm-adjusted within each outcome
             on all pairs; everything else, including all pair-type splits, is descriptive
  pair types all pairs | different activities | repetitions of one block (without / with exoskeleton) | same activity
             across exoskeleton conditions (all, and matched repetition number)
Added on Dec 17 (exploratory): section 4 (EEG-EMG disagreement pairs) and the contrasts of D and of the arm average.

Outputs (--out-dir): context_value.md, context_value_by_pairs.csv, context_value_contrasts.csv, rating_patterns.csv,
fusion_complementarity_by_pairs.csv, FigureX_context_value.png
Run:  python -m cdfn_v14_3_posture.context_value --final-dir final_v2 --channel-dir channel_fusion --out-dir context_value
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .make_paper_results import (GAP, MIN_PAIRS, RATINGS, boot, ensemble, fp, holm, md_table, seeds_of, wil, zw)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAIR_TYPES = [("all", "All pairs"),
              ("diff_act", "Different activities"),
              ("same_block", "Same activity, same exoskeleton condition (repetitions)"),
              ("same_block_off", "  without exoskeleton"),
              ("same_block_on", "  with exoskeleton"),
              ("cross_exo", "Same activity, different exoskeleton condition"),
              ("cross_exo_rep", "  same repetition number")]


def pair_scores(y, sc, s, keep_fn, sd, gap=GAP, min_pairs=MIN_PAIRS):
    """Per-participant concordance and pair count on pairs (a above b) selected by keep_fn(a_idx, b_idx)."""
    thr = gap * sd
    val, cnt = {}, {}
    for p in np.unique(s):
        i = np.where(s == p)[0]
        a, b = np.nonzero(y[i][:, None] - y[i][None, :] >= thr)
        a, b = i[a], i[b]
        k = keep_fn(a, b)
        a, b = a[k], b[k]
        if len(a) >= min_pairs:
            val[p] = float(np.mean((sc[a] > sc[b]) + 0.5 * (sc[a] == sc[b])))
            cnt[p] = len(a)
    return pd.Series(val, dtype=float), pd.Series(cnt, dtype=float)


def disagreement_by_pairs(y, f, e, m, s, keep_fn, sd, gap=GAP, min_pairs=MIN_PAIRS):
    """Per-participant accuracy of fused score f on pairs (selected by keep_fn) where EEG arm e and EMG arm m disagree."""
    thr = gap * sd
    val, cnt = {}, {}
    for p in np.unique(s):
        i = np.where(s == p)[0]
        a, b = np.nonzero(y[i][:, None] - y[i][None, :] >= thr)
        a, b = i[a], i[b]
        k = keep_fn(a, b)
        a, b = a[k], b[k]
        dis = np.sign(e[a] - e[b]) != np.sign(m[a] - m[b])
        if dis.sum() >= min_pairs:
            val[p] = float(np.mean((f[a][dis] > f[b][dis]) + 0.5 * (f[a][dis] == f[b][dis])))
            cnt[p] = int(dis.sum())
    return pd.Series(val, dtype=float), pd.Series(cnt, dtype=float)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser("context_value")
    ap.add_argument("--final-dir", default="./final_v2")
    ap.add_argument("--channel-dir", default="./channel_fusion")
    ap.add_argument("--out-dir", default="./context_value")
    args = ap.parse_args(argv)
    fin, out = Path(args.final_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    folds = fin / "folds"
    F = pd.read_csv(fin / "scores_final.csv")
    d = pd.read_csv(Path(args.channel_dir) / "scores_channel.csv")
    if not (d["trial_key"].astype(str).to_numpy() == F["trial_key"].astype(str).to_numpy()).all():
        raise SystemExit("scores_final.csv and scores_channel.csv list the trials in different orders")
    s = F["participant"].astype(str).to_numpy()
    n = len(s)
    act = d["activity"].astype(str).to_numpy()
    exo = (d["exo"].astype(str) == "with").astype(int).to_numpy()
    tmin = d["start_min"].to_numpy(float)
    block = np.array([f"{a}|{e}" for a, e in zip(act, exo)])
    rep = pd.Series(tmin).groupby(pd.Series(s + "|" + block)).rank(method="first").to_numpy()
    Y = {r: F[f"y_{r}"].to_numpy(float) for r, _ in RATINGS}

    # ------------------------------------------------------------ models (all saved; nothing is trained here)
    common = sorted(set(seeds_of(folds, "context_only")) & set(seeds_of(folds, "proposed")))
    M, LAB = {}, {}

    def add(key, lab, sc2):
        if sc2 is not None:
            M[key], LAB[key] = sc2, lab

    add("order", "Order rule (later trial higher)", np.c_[tmin, tmin])
    if "score__ctx_logged__VAS" in F:
        add("ctx_lin", "Linear task-context model", np.c_[F["score__ctx_logged__VAS"], F["score__ctx_logged__Borg"]])
    for v, lab in [("context_only", "Context-only network (A)"), ("no_emg", "EEG + context (B)"),
                   ("no_eeg", "EMG + context (C)"), ("no_cross", "Concatenation (D)"),
                   ("signals_only", "Signals-only network (no task record)")]:
        sd_v = [x for x in seeds_of(folds, v) if x in common] or seeds_of(folds, v)
        add(v, lab, ensemble(folds, v, n, sd_v)[0])
    add("full5", "TEEM, same 5 seeds (E)", ensemble(folds, "proposed", n, common)[0] if common else None)
    add("full10", "TEEM, all seeds (Table 2)", ensemble(folds, "proposed", n)[0])
    if "no_emg" in M and "no_eeg" in M:
        add("arm_avg", "Average of the EEG and EMG arms",
            np.c_[[zw(M["no_emg"][:, j], s) + zw(M["no_eeg"][:, j], s) for j in range(2)]].T)
    if "ctx_lin" in M and "signals_only" in M:
        add("add_lin", "Linear task context + signals-only score (sum of z)",
            np.c_[[zw(M["ctx_lin"][:, j], s) + zw(M["signals_only"][:, j], s) for j in range(2)]].T)
    if "score__ridge_ctx__VAS" in d:
        add("ridge", "Linear task context + features (ridge)", np.c_[d["score__ridge_ctx__VAS"], d["score__ridge_ctx__Borg"]])

    keep = {"all": lambda a, b: np.ones(len(a), bool),
            "diff_act": lambda a, b: act[a] != act[b],
            "same_block": lambda a, b: block[a] == block[b],
            "same_block_off": lambda a, b: (block[a] == block[b]) & (exo[a] == 0),
            "same_block_on": lambda a, b: (block[a] == block[b]) & (exo[a] == 1),
            "cross_exo": lambda a, b: (act[a] == act[b]) & (exo[a] != exo[b]),
            "cross_exo_rep": lambda a, b: (act[a] == act[b]) & (exo[a] != exo[b]) & (rep[a] == rep[b])}

    # ------------------------------------------------------------ concordance by model and pair type
    PP, rows = {}, []
    for j, (r, rname) in enumerate(RATINGS):
        sd = float(np.std(Y[r]))
        for pt, plab in PAIR_TYPES:
            row = {"Outcome": rname, "Pairs": plab}
            first = True
            for k, sc2 in M.items():
                v, c = pair_scores(Y[r], sc2[:, j], s, keep[pt], sd)
                PP[(r, pt, k)] = v
                if first:
                    row["Participants"], row["Pairs (n)"] = len(v), int(c.sum())
                    first = False
                lo, hi = boot(v)
                row[LAB[k]] = f"{v.mean():.3f} [{lo:.3f}, {hi:.3f}]" if len(v) else "N/A"
            rows.append(row)
    T1 = pd.DataFrame(rows)
    T1.to_csv(out / "context_value_by_pairs.csv", index=False)

    # ------------------------------------------------------------ paired contrasts
    CON = [("full5", "context_only", "E − A: sensors beyond the task record (same network)", True),
           ("full5", "ctx_lin", "E − linear task context: sensors + network beyond a simple task model", True),
           ("context_only", "ctx_lin", "A − linear task context: does the network make the task record more useful?", True),
           ("full5", "no_emg", "E − B: adding EMG to EEG + context", True),
           ("full5", "no_eeg", "E − C: adding EEG to EMG + context", True),
           ("full5", "no_cross", "E − D: cross-modal attention vs concatenation", True),
           ("full5", "arm_avg", "E − average of the two arms", False),
           ("full5", "add_lin", "E − (linear context + signals-only score)", False),
           ("full5", "ridge", "E − linear context + features (ridge)", False),
           ("full5", "signals_only", "E − signals only: task context added to the fused signals", False),
           ("signals_only", "ctx_lin", "Signals only − linear task context", False),
           ("context_only", "order", "A − order rule", False),
           ("full5", "order", "E − order rule", False),
           ("no_cross", "no_emg", "D − B: concatenation vs EEG + context", False),
           ("no_cross", "no_eeg", "D − C: concatenation vs EMG + context", False),
           ("arm_avg", "no_emg", "Arm avg − B: late fusion vs EEG + context", False),
           ("arm_avg", "no_eeg", "Arm avg − C: late fusion vs EMG + context", False)]
    rows = []
    for j, (r, rname) in enumerate(RATINGS):
        for pt, plab in PAIR_TYPES:
            for a_, b_, lab, prim in CON:
                if (r, pt, a_) not in PP or (r, pt, b_) not in PP:
                    continue
                va, vb = PP[(r, pt, a_)], PP[(r, pt, b_)]
                k = va.index.intersection(vb.index)
                dd = (va[k] - vb[k]).to_numpy()
                if len(dd) < 3:
                    continue
                lo, hi = boot(dd)
                rows.append({"Outcome": rname, "Pairs": plab, "Contrast": lab, "Primary": prim and pt == "all",
                             "Δ": dd.mean(), "CI low": lo, "CI high": hi, "p": wil(dd),
                             "Participants better": f"{int((dd > 0).sum())}/{len(dd)}"})
    C = pd.DataFrame(rows)
    C["p (Holm, primary)"] = np.nan
    for rname in C["Outcome"].unique():
        m = (C["Outcome"] == rname) & C["Primary"]
        if m.any():
            C.loc[m, "p (Holm, primary)"] = holm(C.loc[m, "p"].to_numpy())
    C.to_csv(out / "context_value_contrasts.csv", index=False)

    # ------------------------------------------------------------ rating patterns within blocks (raw order)
    pat = []
    for r, rname in RATINGS:
        for e_, elab in [(0, "without exoskeleton"), (1, "with exoskeleton")]:
            hi_, tie_, lo_ = 0, 0, 0
            for p in np.unique(s):
                for blk in np.unique(block[(s == p) & (exo == e_)]):
                    i = np.where((s == p) & (block == blk))[0]
                    i = i[np.argsort(tmin[i])]
                    for x in range(len(i)):
                        for z in range(x + 1, len(i)):
                            dlt = Y[r][i[z]] - Y[r][i[x]]
                            hi_ += dlt > 1e-9
                            lo_ += dlt < -1e-9
                            tie_ += abs(dlt) <= 1e-9
            tot = hi_ + tie_ + lo_
            pat.append({"Outcome": rname, "Condition": elab, "Repetition pairs": tot, "Later higher": hi_,
                        "Tied": tie_, "Later lower": lo_,
                        "Later higher among non-tied": f"{hi_ / max(hi_ + lo_, 1):.3f}"})
    PAT = pd.DataFrame(pat)
    PAT.to_csv(out / "rating_patterns.csv", index=False)

    # ------------------------------------------------------------ EEG–EMG complementarity by pair type
    comp_rows = []
    if all(k in M for k in ("full5", "no_emg", "no_eeg")):
        for j, (r, rname) in enumerate(RATINGS):
            sd = float(np.std(Y[r]))
            e_, m_ = M["no_emg"][:, j], M["no_eeg"][:, j]
            for pt, plab in PAIR_TYPES:
                row = {"Outcome": rname, "Pairs": plab}
                vf, ve, vm = PP[(r, pt, "full5")], PP[(r, pt, "no_emg")], PP[(r, pt, "no_eeg")]
                kk = vf.index.intersection(ve.index).intersection(vm.index)
                row["E ≥ both arms"] = f"{int((vf[kk] >= np.maximum(ve[kk], vm[kk])).sum())}/{len(kk)}" if len(kk) else "N/A"
                for mk, mlab in (("full5", "TEEM (E)"), ("no_cross", "Concat (D)"), ("arm_avg", "Arm avg")):
                    if mk not in M:
                        continue
                    vd, cd = disagreement_by_pairs(Y[r], M[mk][:, j], e_, m_, s, keep[pt], sd)
                    if mk == "full5":
                        row["Disagree pairs (n)"] = int(cd.sum()) if len(cd) else 0
                        row["Participants (disagree)"] = len(vd)
                    if len(vd) >= 3:
                        lo, hi = boot(vd)
                        row[f"{mlab} on disagreements [95% CI]"] = f"{vd.mean():.3f} [{lo:.3f}, {hi:.3f}] (p={fp(wil(vd - 0.5))})"
                    else:
                        row[f"{mlab} on disagreements [95% CI]"] = "N/A"
                comp_rows.append(row)
    COMP = pd.DataFrame(comp_rows)
    if len(COMP):
        COMP.to_csv(out / "fusion_complementarity_by_pairs.csv", index=False)

    # ------------------------------------------------------------ figure: sensor gains by pair type
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=True)
    shown = [("E − A: sensors beyond the task record (same network)", "#2a78d6", "E − A (context-only network)"),
             ("E − linear task context: sensors + network beyond a simple task model", "#c8620f", "E − linear task context"),
             ("E − C: adding EEG to EMG + context", "#5f6670", "E − C (adding EEG)")]
    for ax, (r, rname) in zip(axes, RATINGS):
        for k_, (lab, col, leg) in enumerate(shown):
            q = C[(C["Outcome"] == rname) & (C["Contrast"] == lab)]
            q = q.set_index("Pairs").reindex([p for _, p in PAIR_TYPES])
            yy = np.arange(len(PAIR_TYPES)) + (k_ - 1) * 0.22
            ax.errorbar(q["Δ"], yy, xerr=[q["Δ"] - q["CI low"], q["CI high"] - q["Δ"]], fmt="o", ms=3.5,
                        color=col, lw=1.1, capsize=0, label=leg)
        ax.axvline(0, color="#222", lw=0.8)
        ax.set_title(rname, loc="left", fontsize=9)
        ax.set_yticks(range(len(PAIR_TYPES)))
        ax.set_yticklabels([p.strip() for _, p in PAIR_TYPES], fontsize=7)
        ax.invert_yaxis()
        ax.set_xlabel("Δ concordance (95% CI)", fontsize=8)
        ax.tick_params(labelsize=7)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, fontsize=7, frameon=False, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out / "FigureX_context_value.png", dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------ report
    Cs = C.copy()
    Cs["Δ [95% CI]"] = [f"{a:+.3f} [{b:+.3f}, {c:+.3f}]" for a, b, c in zip(Cs["Δ"], Cs["CI low"], Cs["CI high"])]
    Cs["p"] = Cs["p"].map(fp)
    Cs["p (Holm, primary)"] = [fp(x) if np.isfinite(x) else "" for x in Cs["p (Holm, primary)"]]
    Cs = Cs[["Outcome", "Pairs", "Contrast", "Δ [95% CI]", "p", "p (Holm, primary)", "Participants better"]]
    md = ["# Value of EEG and EMG beyond the task record (no training)\n",
          f"Seeds used for the matched comparisons (E and A–D): {common}. Models: "
          + "; ".join(f"{k} = {LAB[k]}" for k in M) + ".\n",
          "## 1. Concordance by model and pair type\n", md_table(T1), "",
          "## 2. Paired contrasts (Δ = first − second, per participant)\n", md_table(Cs), "",
          "## 3. Ratings across repetitions of one block (raw order, all repetition pairs)\n", md_table(PAT), "",
          "## 4. EEG–EMG complementarity by pair type (disagreement pairs and beats-both-arms)\n",
          md_table(COMP) if len(COMP) else "Not available.", "",
          "Concordance = share of correctly ordered pairs (pairs >= 0.6 SD apart; score ties 1/2), per participant, "
          "mean over participants with >= 3 pairs; brackets = participant bootstrap 95% CI. Primary contrasts are "
          "Holm-adjusted within each outcome on all pairs; everything else is descriptive. Figure: "
          "FigureX_context_value.png."]
    (out / "context_value.md").write_text("\n".join(md), encoding="utf-8")
    print("written", out / "context_value.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
