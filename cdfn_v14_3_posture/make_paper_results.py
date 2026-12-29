"""Stage 6: every table and figure of the paper, from the finished stage 5 outputs (no training).

Reads final_v2/scores_final.csv, the saved network outputs in final_v2/folds and channel_fusion/scores_channel.csv.
Task context is an input of TEEM, so it is not listed as a comparator; its contribution is tested in the
ablation (Table 3) and in stages 7-8.

Outputs (--out-dir, default ./paper_results)
  Table2_main.csv, Figure5_baselines, Figure6_per_participant     TEEM vs baselines (Wilcoxon, Holm)
  Table3_ablation.csv          one component removed at a time; seed-matched (each variant is compared with TEEM
                               averaged over the same 5 seeds)
  Table4_modality.csv          EEG and EMG contributions to the signal part of the scores
  Figure7_activity_confusion   activity recognised by the auxiliary head (held-out participants)
  TableS4-S8, FigureS2-S4      signals-only model vs baselines, fusion analyses, personal task difficulty, activity
                               recognition, within-activity ranking, window lengths, EEG weight, reference levels
  further CSV files            modality specificity and EEG contribution analyses
  paper_results.md             all tables as text;  paper_results.pptx  one slide per table and figure
Run:  python -m cdfn_v14_3_posture.make_paper_results
      Options: --final-dir ./final_v2 --channel-dir ./channel_fusion --out-dir ./paper_results
"""
from __future__ import annotations

import argparse
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

GAP, GAP_BIG, MIN_PAIRS, N_BOOT = 0.6, 1.5, 3, 10_000
RATINGS = [("VAS", "Mental fatigue"), ("Borg", "Physical fatigue")]
PROPOSED = "TEEM (proposed)"
BASE = [("mlp_eeg", "EEG only", "—", "Basic models"), ("mlp_emg", "EMG only", "—", "Basic models"),
        ("mlp_early", "Early fusion", "Feature", "Basic models"), ("mlp_late", "Late fusion", "Decision", "Basic models"),
        ("tryon_cnn", "(Tryon and Trejos 2021)", "Input", "Published EEG–EMG fusion models"),
        ("frfnet", "FRFNet (Cao et al. 2026)", "Intermediate", "Published EEG–EMG fusion models"),
        ("mehmood_dt", "(Mehmood et al. 2023)", "Feature", "Published EEG–EMG fusion models")]
ABL = [("(a) Modalities and task context", [("no_eeg", "Remove EEG (EMG + context)"),
                                           ("no_emg", "Remove EMG (EEG + context)"),
                                           ("signals_only", "Remove task context (signals only)"),
                                           ("context_only", "Remove both signals (task context only)")]),
       ("(b) Fusion and interaction", [("no_cross", "Remove cross-modal attention (concatenation)"),
                                       ("no_film", "Remove task-aware FiLM"),
                                       ("no_marker", "Remove fatigue-marker path")]),
       ("(c) Temporal design and training", [("no_memory", "Remove fatigue-accumulation memory"),
                                             ("no_multiscale", "Single 8-s window instead of multi-scale"),
                                             ("no_aux", "Remove auxiliary objectives")])]
ACT_NAME = {"lifting": "Lifting in place", "overhead": "Overhead work", "squatting": "Deep squatting",
            "standing": "Prolonged standing", "outstretched_reach": "Outstretched arm reach",
            "twisting": "Twisting/asymmetrical reach", "walking": "Weighted walking"}
BLUE, GREY, RANGE, INK = "#2a78d6", "#5f6670", "#cfd3d9", "#222222"
SCALES = list(range(1, 11))


# ================================================================== metrics
def pp_auroc(y, sc, s, cell=None, gap=GAP, min_pairs=MIN_PAIRS, sd=None):
    thr = gap * (np.std(y) if sd is None else sd)
    out = {}
    for p in np.unique(s):
        idx = np.where(s == p)[0]
        groups = [idx] if cell is None else [idx[cell[idx] == c] for c in np.unique(cell[idx])]
        hits = []
        for i in groups:
            a, b = np.nonzero(y[i][:, None] - y[i][None, :] >= thr)
            hits += list((sc[i][a] > sc[i][b]) + 0.5 * (sc[i][a] == sc[i][b]))
        if len(hits) >= min_pairs:
            out[p] = float(np.mean(hits))
    return pd.Series(out, dtype=float)


def boot(v, seed=0):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return np.nan, np.nan
    m = v[np.random.default_rng(seed).integers(0, len(v), (N_BOOT, len(v)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def wil(d):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    return float(wilcoxon(d).pvalue) if len(d) >= 3 and np.any(d != 0) else 1.0


def holm(p):
    p = np.asarray(p, float)
    o, m, adj, run = np.argsort(p), len(p), np.empty(len(p)), 0.0
    for k, i in enumerate(o):
        run = max(run, (m - k) * p[i])
        adj[i] = min(1.0, run)
    return adj


def paired(a, b):
    """a, b per-participant Series -> mean Δ (a − b), CI, p, #a better."""
    k = a.index.intersection(b.index)
    d = (a[k] - b[k]).to_numpy()
    lo, hi = boot(d)
    return d.mean(), lo, hi, wil(d), int((d > 0).sum()), len(d)


def fp(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def ci_txt(v):
    lo, hi = boot(v)
    return f"{np.mean(v):.3f} [{lo:.3f}, {hi:.3f}]"


def zw(v, s):
    v = np.asarray(v, float).copy()
    for p in np.unique(s):
        i = s == p
        v[i] = (v[i] - v[i].mean()) / (v[i].std() + 1e-12)
    return v


def n_pairs(y, s, cell=None, gap=GAP):
    """Eligible pairs and participants with >= MIN_PAIRS pairs (the units behind the AUROC)."""
    thr = gap * np.std(y)
    tot, used = 0, 0
    for p in np.unique(s):
        idx = np.where(s == p)[0]
        groups = [idx] if cell is None else [idx[cell[idx] == c] for c in np.unique(cell[idx])]
        k = sum(int((y[i][:, None] - y[i][None, :] >= thr).sum()) for i in groups)
        if k >= MIN_PAIRS:
            tot, used = tot + k, used + 1
    return tot, used


def manuscript_numbers(Y, s, cellT, PW, abl_p):
    """Counts quoted in the manuscript text: pairs, per-participant results (Fig. 6), Holm over the ablations."""
    L = ["## Numbers for the manuscript", "",
         "| Rating | Pairs (participants), all | Pairs, gap >= 1.5 SD | Pairs, same activity | TEEM > 0.5 | "
         "TEEM >= baseline median | TEEM > best baseline | TEEM range |", "|---|---|---|---|---|---|---|---|"]
    for r, name in RATINGS:
        a, b, c = n_pairs(Y[r], s), n_pairs(Y[r], s, gap=GAP_BIG), n_pairs(Y[r], s, cell=cellT)
        prop = PW[r][PROPOSED]
        base = pd.DataFrame({k: v for k, v in PW[r].items() if k != PROPOSED}).reindex(prop.index)
        med, best = base.median(1), base.max(1)
        L.append(f"| {name} | {a[0]} ({a[1]}) | {b[0]} ({b[1]}) | {c[0]} ({c[1]}) | {int((prop > 0.5).sum())}/{len(prop)} | "
                 f"{int((prop >= med).sum())}/{len(prop)} | {int((prop > best).sum())}/{len(prop)} | "
                 f"{prop.min():.3f}-{prop.max():.3f} |")
    L += ["", "Ablation p (Table 3) after Holm adjustment over the variants of each rating:", ""]
    for r, name in RATINGS:
        labs = list(abl_p[r])
        if labs:
            adj = holm([abl_p[r][x] for x in labs])
            L.append(f"- {name}: " + "; ".join(f"{x} {fp(q)}" for x, q in zip(labs, adj)))
    return "\n".join(L) + "\n"


# ================================================================== data
def seeds_of(folds: Path, v):
    return sorted({int(m.group(1)) for f in folds.glob(f"{v}__*__*.pkl")
                   for m in [re.match(rf"{re.escape(v)}__.+__(\d+)\.pkl$", f.name)] if m})


def ensemble(folds: Path, v, n, seeds=None):
    """z-scored mean over the given seeds (per held-out participant), activity probabilities summed."""
    seeds = seeds_of(folds, v) if seeds is None else seeds
    acc, cnt, pa = np.zeros((n, 3)), np.zeros(n), None
    for f in folds.glob(f"{v}__*__*.pkl"):
        m = re.match(rf"{re.escape(v)}__.+__(\d+)\.pkl$", f.name)
        if not m or int(m.group(1)) not in seeds:
            continue
        q = pickle.load(open(f, "rb"))
        o = q["o"]
        if not np.isfinite(o).all():
            continue
        acc[q["rows"]] += (o - o.mean(0)) / (o.std(0) + 1e-9)
        cnt[q["rows"]] += 1
        if q.get("pa") is not None:
            pa = np.zeros((n, q["pa"].shape[1])) if pa is None else pa
            pa[q["rows"]] += q["pa"]
    if (cnt == 0).any():
        return None, None
    return acc / cnt[:, None], pa


# ================================================================== figures
def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.edgecolor": "#9a9a9a",
                         "axes.linewidth": 0.6, "xtick.color": "#444", "ytick.color": "#222"})


def pairwise_roc(y, sc, s):
    thr = GAP * np.std(y)
    d = []
    for p in np.unique(s):
        i = np.where(s == p)[0]
        z = (sc[i] - sc[i].mean()) / (sc[i].std() + 1e-12)
        a, b = np.nonzero(y[i][:, None] - y[i][None, :] >= thr)
        if len(a) >= MIN_PAIRS:
            d.append(z[a] - z[b])
    d = np.concatenate(d)
    v = np.concatenate([d, -d])
    lab = np.concatenate([np.ones(len(d)), np.zeros(len(d))])
    o = np.argsort(-v, kind="mergesort")
    v, lab = v[o], lab[o]
    keep = np.r_[np.diff(v) != 0, True]
    return np.r_[0, np.cumsum(1 - lab)[keep] / (1 - lab).sum()], np.r_[0, np.cumsum(lab)[keep] / lab.sum()]


def figure5(S, Y, s, PW, out):
    from matplotlib.gridspec import GridSpec
    style()
    order = [PROPOSED] + [lab for _, lab, _, _ in BASE if lab in S]
    group = {lab: g for _, lab, _, g in BASE}
    ypos, heads, yv, seen = {}, [], 0.0, set()
    for k in order:
        g = group.get(k)
        if g and g not in seen:
            seen.add(g)
            yv += 0.45
            heads.append((yv, g))
            yv += 0.7
        ypos[k] = yv
        yv += 1.0 + (0.2 if k == PROPOSED else 0)
    rs = {"Basic models": dict(color="#9aa1aa", lw=0.8, ls="-"),
          "Published EEG–EMG fusion models": dict(color="#5f6670", lw=0.8, ls="-")}
    fig = plt.figure(figsize=(6.5, 5.0))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.4, 1], hspace=0.32, wspace=0.16, left=0.27, right=0.985,
                  top=0.96, bottom=0.07)
    allv = [boot(PW[r][k])[0] for r, _ in RATINGS for k in order]
    lo_all = min(0.55, np.floor(np.nanmin(allv) * 20) / 20)
    hi_all = max(0.80, np.ceil(np.nanmax([boot(PW[r][k])[1] for r, _ in RATINGS for k in order]) * 20) / 20)
    ax0 = None
    for c, (r, name) in enumerate(RATINGS):
        ax = fig.add_subplot(gs[0, c], sharey=ax0)
        ax0 = ax0 or ax
        ax.axvline(PW[r][PROPOSED].mean(), color=BLUE, lw=0.7, ls=(0, (3, 3)), alpha=0.7, zorder=0)
        for k in order:
            v = PW[r][k]
            lo, hi = boot(v)
            col = BLUE if k == PROPOSED else GREY
            ax.plot([lo, hi], [ypos[k]] * 2, color=col, lw=1.9 if k == PROPOSED else 1.2, solid_capstyle="round", zorder=2)
            ax.plot(v.mean(), ypos[k], "o", ms=5.5 if k == PROPOSED else 4.3, mfc=col, mec="white", mew=1.0, zorder=3)
        ax.set_xlim(lo_all, hi_all)
        ax.set_xticks([x for x in np.arange(0.50, hi_all + 0.001, 0.05) if x >= lo_all - 1e-9])
        ax.set_xlabel("Pairwise concordance (95% CI)")
        ax.set_yticks([ypos[k] for k in order])
        ax.tick_params(axis="y", length=0)
        if c == 0:
            ax.set_yticklabels(order)
            for tl in ax.get_yticklabels():
                if tl.get_text() == PROPOSED:
                    tl.set_fontweight("bold")
                    tl.set_color(BLUE)
            for hy, g in heads:
                ax.text(-0.02, hy, g, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=6.3,
                        color="#777777", style="italic")
            ax.set_ylim(yv - 0.5, -0.6)
        else:
            plt.setp(ax.get_yticklabels(), visible=False)
        ax.grid(axis="x", color="#ececec", lw=0.5)
        ax.set_axisbelow(True)
        for sp in ["top", "right", "left"]:
            ax.spines[sp].set_visible(False)
        ax.set_title(f"({'ab'[c]}) {name}: concordance by model", loc="left", fontsize=7.8, color=INK, pad=4)
        ax = fig.add_subplot(gs[1, c])
        ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=0.6, ls=(0, (2, 2)), zorder=0)
        for k in order[1:]:
            f_, t_ = pairwise_roc(Y[r], S[k][r], s)
            ax.plot(f_, t_, zorder=1, **rs[group[k]])
        f_, t_ = pairwise_roc(Y[r], S[PROPOSED][r], s)
        ax.plot(f_, t_, color=BLUE, lw=1.7, zorder=3)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.set_xticks([0, 0.5, 1])
        ax.set_yticks([0, 0.5, 1])
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.grid(color="#f0f0f0", lw=0.5)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
        ax.set_title(f"({'cd'[c]}) {name}: pairwise ROC", loc="left", fontsize=7.8, color=INK, pad=4)
        if c == 1:
            h = [Line2D([0], [0], color=BLUE, lw=1.7, label="TEEM"),
                 Line2D([0], [0], label="Published fusion models", **rs["Published EEG–EMG fusion models"]),
                 Line2D([0], [0], label="Basic models", **rs["Basic models"]),
                 Line2D([0], [0], color="#bbbbbb", lw=0.6, ls=(0, (2, 2)), label="Chance")]
            ax.legend(handles=h, loc="lower right", frameon=False, fontsize=6.0, handlelength=1.8, borderaxespad=0.2)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"Figure5_baselines.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def figure6(PW, out):
    """Per-participant AUROC, participants ordered by TEEM within each outcome: baseline range (bar) and median
    (tick) for the same participant, TEEM (filled when at or above the baseline median, open otherwise), chance
    line, and the counts above chance / at or above the baseline median / above the best baseline."""
    style()
    comps = [lab for _, lab, _, _ in BASE if lab in PW["VAS"]]
    fig, axes = plt.subplots(2, 1, figsize=(6.5, 4.1), gridspec_kw={"hspace": 0.55})
    rows = []
    for ax, (r, name) in zip(axes, RATINGS):
        P = PW[r][PROPOSED]
        ks = sorted(P.index, key=lambda q: P[q])
        x = np.arange(len(ks))
        C = np.array([[PW[r][m].get(q, np.nan) for m in comps] for q in ks])
        cmin, cmax, cmed = np.nanmin(C, 1), np.nanmax(C, 1), np.nanmedian(C, 1)
        pv = P[ks].to_numpy()
        ax.vlines(x, cmin, cmax, color=RANGE, lw=5, capstyle="round", zorder=1)
        ax.hlines(cmed, x - 0.3, x + 0.3, color=GREY, lw=1.3, zorder=2)
        up = pv >= cmed
        ax.plot(x[up], pv[up], "o", ms=5, mfc=BLUE, mec=BLUE, zorder=4, ls="none")
        ax.plot(x[~up], pv[~up], "o", ms=5, mfc="white", mec=BLUE, mew=1.1, zorder=4, ls="none")
        ax.axhline(0.5, color="#8a8a8a", lw=0.8, ls=(0, (4, 3)), zorder=0)
        ax.text(len(ks) - 0.4, 0.505, "chance", fontsize=6, color="#6a6a6a", ha="right", va="bottom")
        n_ = len(ks)
        above, ge_med, gt_best = int((pv > 0.5).sum()), int(up.sum()), int((pv > cmax).sum())
        ax.set_title(f"({'ab'[r == 'Borg']}) {name}", loc="left", fontsize=7.8, pad=4)
        ax.text(1.0, 1.02, f"above chance {above}/{n_}  ·  ≥ baseline median {ge_med}/{n_}  ·  > best baseline "
                f"{gt_best}/{n_}", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.8, color=INK)
        ax.set_ylim(0.0, 1.0)      # same full scale in both panels
        ax.set_ylabel("Pairwise concordance")
        ax.grid(axis="y", color="#efefef", lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xticks(x)
        ax.set_xticklabels(ks, rotation=90, fontsize=6.0)
        ax.set_xlim(-0.7, len(ks) - 0.3)
        for q, a_, lo_, md_, hi_ in zip(ks, pv, cmin, cmed, cmax):
            rows.append({"outcome": name, "participant": q, "teem": a_, "baseline_min": lo_,
                         "baseline_median": md_, "baseline_max": hi_})
    axes[1].set_xlabel("Held-out participant, ordered by TEEM concordance within each outcome")
    h = [Line2D([0], [0], marker="o", ls="none", mfc=BLUE, mec=BLUE, ms=5, label="TEEM (≥ baseline median)"),
         Line2D([0], [0], marker="o", ls="none", mfc="white", mec=BLUE, ms=5, label="TEEM (< baseline median)"),
         Line2D([0], [0], color=RANGE, lw=5, label="Range of the seven baselines"),
         Line2D([0], [0], color=GREY, lw=1.3, label="Baseline median")]
    fig.legend(handles=h, loc="upper center", ncol=4, frameon=False, fontsize=6.3, bbox_to_anchor=(0.5, 1.01))
    fig.savefig(out / "Figure6_per_participant.png", dpi=300, bbox_inches="tight")
    fig.savefig(out / "Figure6_per_participant.pdf", bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(rows).to_csv(out / "Figure6_per_participant.csv", index=False)


def figure_eeg_weight(cur, out):
    """Fig. S3: mean AUROC of the late combination w * EEG arm + (1 - w) * EMG arm against the EEG weight w, for the
    two ratings (a) and their outcome-specific parts (b); open marker = best weight; y axis starts at chance (0.5)."""
    from matplotlib.lines import Line2D
    style()
    ORANGE = "#c8620f"
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.9), sharey=True, gridspec_kw={"wspace": 0.20})
    cols = list(cur.columns[1:])
    w = cur.iloc[:, 0].to_numpy()
    panels = (("(a) Ratings", cols[0], cols[1]), ("(b) Outcome-specific variation", cols[2], cols[3]))
    for ax, (ttl, cm_, cp_) in zip(axes, panels):
        for c_, col, mk in ((cm_, BLUE, "o"), (cp_, ORANGE, "s")):
            y_ = cur[c_].to_numpy()
            ax.plot(w, y_, color=col, lw=1.6, marker=mk, ms=3.2, zorder=3)
            k = int(np.argmax(y_))
            ax.plot(w[k], y_[k], mk, ms=7.5, mfc="white", mec=col, mew=1.4, zorder=4)
        ax.set_title(ttl, loc="left", fontsize=7.8, pad=4)
        ax.set_xlim(-0.06, 1.06)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xticklabels(["0\nEMG arm", "0.25", "0.5", "0.75", "1\nEEG arm"])
        ax.set_xlabel("EEG weight w")
        ax.set_ylim(0.5, 0.8)
        ax.grid(axis="y", color="#efefef", lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Mean pairwise concordance")
    h = [Line2D([0], [0], color=BLUE, lw=1.6, marker="o", ms=3.2, label="Mental fatigue / mental-specific"),
         Line2D([0], [0], color=ORANGE, lw=1.6, marker="s", ms=3.2, label="Physical fatigue / physical-specific"),
         Line2D([0], [0], ls="none", marker="o", ms=7, mfc="white", mec="#555", mew=1.2, label="Best weight")]
    fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, fontsize=6.8, bbox_to_anchor=(0.5, 1.06))
    for ext in ("png", "pdf"):
        fig.savefig(out / f"FigureS3_EEG_weight.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def figure7(cm, acts, out):
    style()
    names = [ACT_NAME.get(a, a) for a in acts]
    prop = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    im = ax.imshow(prop, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(acts)):
        for j in range(len(acts)):
            if cm[i, j]:
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=7,
                        color="white" if prop[i, j] > 0.55 else "#222")
    ax.set_xticks(range(len(acts)), names, rotation=40, ha="right")
    ax.set_yticks(range(len(acts)), names)
    ax.set_xlabel("Predicted activity")
    ax.set_ylabel("True activity")
    bal = float(np.mean(np.diag(cm) / cm.sum(1)))
    ax.set_title(f"Accuracy {np.trace(cm) / cm.sum():.3f}, balanced accuracy {bal:.3f}\n(held-out participants)",
                 fontsize=7.6, loc="left")
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cb.set_label("Share of the true activity", fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "Figure7_activity_confusion.png", dpi=300, bbox_inches="tight")
    fig.savefig(out / "Figure7_activity_confusion.pdf", bbox_inches="tight")
    plt.close(fig)


def figureS2(win, ms_ref, out):
    """win[r] = list of (w, Series); ms_ref[r] = seed-matched multi-scale Series."""
    rows = []
    for r, name in RATINGS:
        ref = ms_ref[r]
        deltas = [paired(v, ref) for _, v in win[r]]
        ph = holm([d[3] for d in deltas])
        for (w, v), d, p in zip(win[r], deltas, ph):
            lo, hi = boot(v)
            rows.append(dict(rating=r, window_s=w, auroc=v.mean(), ci=f"[{lo:.3f}, {hi:.3f}]",
                             delta_vs_multiscale=d[0], delta_ci=f"[{d[1]:+.3f}, {d[2]:+.3f}]", p_holm=p))
    df = pd.DataFrame(rows)
    plot_figureS2(df, {r: float(ms_ref[r].mean()) for r, _ in RATINGS}, out)
    return df


def plot_figureS2(df, ms_mean, out):
    """Fig. S2 from its data table: (a, b) AUROC of each single window length with 95% CI against the seed-matched
    multi-scale model (dashed line); (c, d) paired difference from the multi-scale model with 95% CI. Larger type for a
    two-column layout; the Holm-adjusted test result is reported in the caption, not inside the panels."""
    style()
    plt.rcParams.update({"font.size": 9})
    rng = lambda t: [float(x) for x in t.strip("[]").split(",")]
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 5.0), sharex=True, gridspec_kw={"hspace": 0.42, "wspace": 0.30})
    for c, (r, name) in enumerate(RATINGS):
        d = df[df["rating"] == r].sort_values("window_s")
        ws = d["window_s"].to_numpy()
        ci = np.array([rng(t) for t in d["ci"]])
        dci = np.array([rng(t) for t in d["delta_ci"]])
        ax = axes[0, c]
        ax.axhline(ms_mean[r], color=BLUE, lw=1.2, ls=(0, (4, 3)), zorder=1)
        ax.text(10.45, ms_mean[r], "multi-\nscale", color=BLUE, fontsize=8, va="center", ha="left")
        ax.vlines(ws, ci[:, 0], ci[:, 1], color=GREY, lw=1.1)
        ax.plot(ws, d["auroc"], "-o", color=GREY, ms=4, lw=1.1)
        ax.set_title(f"({'ab'[c]}) {name}", loc="left", fontsize=9.5)
        if c == 0:
            ax.set_ylabel("Pairwise concordance")
        ax = axes[1, c]
        ax.axhline(0, color=BLUE, lw=1.0, ls=(0, (4, 3)))
        ax.vlines(ws, dci[:, 0], dci[:, 1], color=GREY, lw=1.1)
        ax.plot(ws, d["delta_vs_multiscale"], "o", color=GREY, ms=4)
        ax.set_title(f"({'cd'[c]}) Single window − multi-scale", loc="left", fontsize=9.5)
        ax.set_xlabel("Window length (s)")
        if c == 0:
            ax.set_ylabel("Δ concordance")
    for ax in axes.flat:
        ax.set_xticks(SCALES)
        ax.set_xlim(0.5, 11.3)
        ax.tick_params(labelsize=8.5)
        ax.grid(axis="y", color="#efefef", lw=0.6)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
    fig.savefig(out / "FigureS2_windows.png", dpi=300, bbox_inches="tight")
    fig.savefig(out / "FigureS2_windows.pdf", bbox_inches="tight")
    plt.close(fig)


# ================================================================== modality decomposition
def r2(y, X):
    X = np.c_[X, np.ones(len(y))]
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    return 1 - ((y - X @ b) ** 2).sum() / ((y - y.mean()) ** 2).sum(), b[:-1]


def decompose(f, e, m, s, ctx=None):
    f, e, m = zw(f, s), zw(e, s), zw(m, s)
    if ctx is not None:                                    # remove the part explained by task context
        c = zw(ctx, s)
        f, e, m = (zw(v - np.polyval(np.polyfit(c, v, 1), c), s) for v in (f, e, m))
    rb, beta = r2(f, np.c_[e, m])
    re_, _ = r2(f, e[:, None])
    rm, _ = r2(f, m[:, None])
    ue, um = rb - rm, rb - re_
    w = np.abs(beta) / np.abs(beta).sum()
    return dict(R2=rb, weight_EEG=w[0], weight_EMG=w[1], unique_EEG=ue, unique_EMG=um, shared=max(rb - ue - um, 0.0))


def disagreement_acc(y, f, e, m, s, gap=GAP):
    """Per participant, on rating pairs (>= gap SD apart) that the EEG arm e and the EMG arm m order differently: share
    ordered correctly by the fused score f. 0.5 = no better than picking one arm at random."""
    thr = gap * np.std(y)
    out = {}
    for p in np.unique(s):
        i = np.where(s == p)[0]
        a, b = np.nonzero(y[i][:, None] - y[i][None, :] >= thr)
        a, b = i[a], i[b]
        dis = np.sign(e[a] - e[b]) != np.sign(m[a] - m[b])
        if dis.sum() >= MIN_PAIRS:
            out[p] = float(np.mean((f[a][dis] > f[b][dis]) + 0.5 * (f[a][dis] == f[b][dis])))
    return pd.Series(out, dtype=float)


def adjust_for(a, b, s):
    """a with the part linearly explained by b removed, within each participant (both z-scored first)."""
    a, b, out = zw(a, s), zw(b, s), np.empty(len(a))
    for p in np.unique(s):
        k = s == p
        out[k] = a[k] - (a[k] @ b[k]) / max(b[k] @ b[k], 1e-12) * b[k]
    return out


def commonality_boot(y, e, m, s, n_boot=2000, seed=0):
    """Unique variance of y explained by e and by m (pooled, within-participant z-scores), with a participant
    bootstrap of the difference unique(e) - unique(m)."""
    def uu(idx):
        rb, _ = r2(y[idx], np.c_[e[idx], m[idx]])
        re_, _ = r2(y[idx], e[idx][:, None])
        rm, _ = r2(y[idx], m[idx][:, None])
        return rb, rb - rm, rb - re_
    parts = np.unique(s)
    rows_of = {p: np.where(s == p)[0] for p in parts}
    rb, ue, um = uu(np.arange(len(y)))
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        idx = np.concatenate([rows_of[p] for p in rng.choice(parts, len(parts))])
        _, a_, b_ = uu(idx)
        d.append(a_ - b_)
    d = np.asarray(d)
    return rb, ue, um, float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), \
        float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))


def pp_auroc_mode(y, sc, s, g, mode, sd, gap=GAP, min_pairs=MIN_PAIRS):
    """Per-participant pairwise AUROC on pairs whose group labels g are the same (mode='same') or differ
    (mode='diff'); threshold = gap x sd (sd of the full rating distribution)."""
    thr = gap * sd
    out = {}
    for p in np.unique(s):
        i = np.where(s == p)[0]
        a, b = np.nonzero(y[i][:, None] - y[i][None, :] >= thr)
        keep = (g[i][a] == g[i][b]) if mode == "same" else (g[i][a] != g[i][b])
        a, b = i[a[keep]], i[b[keep]]
        if len(a) >= min_pairs:
            out[p] = float(np.mean((sc[a] > sc[b]) + 0.5 * (sc[a] == sc[b])))
    return pd.Series(out, dtype=float)


def _exo_pairs(y, sc, s, act, exo, sd, gap=GAP, min_pairs=MIN_PAIRS):
    """pairs of the same activity but different exoskeleton condition."""
    thr = gap * sd
    out = {}
    for p in np.unique(s):
        i = np.where(s == p)[0]
        a, b = np.nonzero(y[i][:, None] - y[i][None, :] >= thr)
        keep = (act[i][a] == act[i][b]) & (exo[i][a] != exo[i][b])
        a, b = i[a[keep]], i[b[keep]]
        if len(a) >= min_pairs:
            out[p] = float(np.mean((sc[a] > sc[b]) + 0.5 * (sc[a] == sc[b])))
    return pd.Series(out, dtype=float)


# ================================================================== ceiling analysis
def personal_r_pp(score, y, s, cell):
    """Personal task difficulty seen by a score, per participant: correlation between the participant's deviation from the
    population (other participants) in each activity x exoskeleton cell for the score and for the rating."""
    df = pd.DataFrame({"s": s, "c": cell, "sc": zw(score, s), "y": y})
    m = df.groupby(["s", "c"])[["sc", "y"]].mean().reset_index()
    rs = {}
    for p in m["s"].unique():
        o = m[m["s"] != p].groupby("c")[["sc", "y"]].mean()
        q = m[m["s"] == p].set_index("c")
        ds, dy = q["sc"] - o["sc"].reindex(q.index), q["y"] - o["y"].reindex(q.index)
        ok = ds.notna() & dy.notna()
        if ok.sum() >= 4 and ds[ok].std() > 0 and dy[ok].std() > 0:
            rs[p] = float(np.corrcoef(ds[ok], dy[ok])[0, 1])
    return pd.Series(rs, dtype=float)


def personal_r(score, y, s, cell):
    v = personal_r_pp(score, y, s, cell)
    return float(v.mean()) if len(v) else np.nan


def plot_reference_levels(rows, path_stem):
    """Fig. S4: one compact panel. rows = [(label, kind, (m, lo, hi) mental, (m, lo, hi) physical)], kind in
    {'baseline', 'proposed', 'reference'}. Models are filled markers; references (which use the held-out participant's
    own ratings and are not models) are open markers below a separator. The x-axis starts at chance (0.5)."""
    style()
    fig, ax = plt.subplots(figsize=(6.5, 2.35))
    n = len(rows)
    for k, (lab, kind, mv, pv) in enumerate(rows):
        y_ = n - 1 - k
        col = BLUE if kind == "proposed" else (GREY if kind == "baseline" else "#8a9099")
        for (m_, lo, hi), dy, mk in ((mv, 0.13, "o"), (pv, -0.13, "s")):
            ax.plot([lo, hi], [y_ + dy] * 2, color=col, lw=1.0, solid_capstyle="butt", zorder=2)
            ax.plot(m_, y_ + dy, mk, ms=5.2, mec=col, mew=1.0, zorder=3,
                    mfc="white" if kind == "reference" else col)
            ax.text(hi + 0.006, y_ + dy, f"{m_:.3f}", va="center", fontsize=6.2, color=INK,
                    fontweight="bold" if kind == "proposed" else "normal")
    n_mod = sum(1 for r_ in rows if r_[1] != "reference")
    ax.axhline(n - n_mod - 0.5, color="#9a9a9a", lw=0.6, ls=":")
    ax.text(0.502, n - n_mod - 0.62, "References using the participant's own ratings (not models)", fontsize=6,
            color=GREY, va="top", style="italic")
    ax.set_yticks(range(n))
    ax.set_yticklabels([r_[0] for r_ in rows][::-1], fontsize=6.8)
    ax.set_xlim(0.5, 0.92)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlabel("Pairwise concordance (0.5 = chance)", fontsize=6.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#efefef", lw=0.6)
    ax.set_axisbelow(True)
    h = [Line2D([0], [0], marker="o", ls="none", mfc=GREY, mec=GREY, ms=5, label="Mental fatigue"),
         Line2D([0], [0], marker="s", ls="none", mfc=GREY, mec=GREY, ms=5, label="Physical fatigue"),
         Line2D([0], [0], color=GREY, lw=1.0, label="95% CI")]
    ax.legend(handles=h, loc="lower right", frameon=False, fontsize=6.2, ncol=3, bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{path_stem}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def figure8(CEIL, out):
    """Fig. S4 (formerly Fig. 8): models and participant-specific reference levels in one compact panel."""
    short = {"proposed": "TEEM", "rate": "Participant's own session trend",
             "exo": "Participant's own exoskeleton response", "cell": "Participant's own block means"}
    rows = []
    for k in range(len(CEIL["VAS"])):
        key, lab, _, kind = CEIL["VAS"][k]
        vals = []
        for r, _ in RATINGS:
            v = CEIL[r][k][2]
            lo, hi = boot(v)
            vals.append((float(v.mean()), lo, hi))
        name = (f"Best physiological baseline ({lab.split(': ', 1)[1]})" if key == "baseline" else short[key])
        rows.append((name, "baseline" if key == "baseline" else "proposed" if key == "proposed" else "reference",
                     vals[0], vals[1]))
    plot_reference_levels(rows, out / "FigureS4_reference_levels")


# ================================================================== pptx
def build_pptx(out: Path, slides):
    try:
        from pptx import Presentation
        from pptx.util import Inches, Pt
        from pptx.dml.color import RGBColor
        from pptx.enum.text import PP_ALIGN
    except ImportError:
        print("python-pptx not installed: paper_results.pptx skipped (pip install python-pptx, then rerun)")
        return
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    blank = prs.slide_layouts[6]
    for title, kind, payload in slides:
        sl = prs.slides.add_slide(blank)
        tb = sl.shapes.add_textbox(Inches(0.6), Inches(0.35), Inches(12.1), Inches(0.9))
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        m = re.match(r"^((?:Table|Fig\.) S?\d+\.)\s*(.*)$", title)
        bold, rest = (m.group(1), m.group(2)) if m else ("", title)
        if bold:
            r1 = p.add_run()
            r1.text = bold + " "
            r1.font.bold, r1.font.size = True, Pt(22)
        r2_ = p.add_run()
        r2_.text = rest
        r2_.font.size = Pt(22)
        if kind == "image":
            from PIL import Image
            path, cap = payload
            im = Image.open(path)
            maxw, maxh = 12.1, 5.0 if cap else 5.7
            ar = im.width / im.height
            w = min(maxw, maxh * ar)
            h = w / ar
            sl.shapes.add_picture(str(path), Inches((13.333 - w) / 2), Inches(1.4), Inches(w), Inches(h))
            if cap:
                nb = sl.shapes.add_textbox(Inches(0.6), Inches(1.5 + h), Inches(12.1), Inches(0.7))
                nb.text_frame.word_wrap = True
                r_ = nb.text_frame.paragraphs[0].add_run()
                r_.text = cap
                r_.font.size = Pt(11)
                r_.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
        else:
            df, note = payload
            nr, nc = len(df) + 1, df.shape[1]
            fs = 11 if nc <= 6 else 9 if nc <= 9 else 8
            rh = min(0.42, 5.6 / nr)
            shp = sl.shapes.add_table(nr, nc, Inches(0.6), Inches(1.4), Inches(12.1), Inches(rh * nr))
            tbl = shp.table
            # plain style: no banding, thin grid
            tblPr = shp._element.graphic.graphicData.tbl.tblPr
            tblPr.set("bandRow", "0")
            tblPr.set("firstRow", "1")
            sid = tblPr.find("{http://schemas.openxmlformats.org/drawingml/2006/main}tableStyleId")
            if sid is not None:
                sid.text = "{5940675A-B579-460E-94D1-54222C63F5DA}"
            first_w = 3.4 if nc > 4 else 4.5
            tbl.columns[0].width = Inches(first_w)
            for j in range(1, nc):
                tbl.columns[j].width = Inches((12.1 - first_w) / (nc - 1))
            for j, col in enumerate(df.columns):
                cell = tbl.cell(0, j)
                cell.text = str(col)
                for para in cell.text_frame.paragraphs:
                    para.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
                    for run in para.runs:
                        run.font.size, run.font.bold = Pt(fs), True
                        run.font.color.rgb = RGBColor(0x22, 0x22, 0x22)
            for i, (_, row) in enumerate(df.iterrows(), 1):
                is_head = all(str(v) == "" for v in list(row)[1:])
                for j, v in enumerate(row):
                    cell = tbl.cell(i, j)
                    cell.text = "" if (isinstance(v, float) and not np.isfinite(v)) else (f"{v:.3f}" if isinstance(v, float) else str(v))
                    for para in cell.text_frame.paragraphs:
                        para.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
                        for run in para.runs:
                            run.font.size = Pt(fs)
                            run.font.italic = is_head
                            run.font.bold = str(row.iloc[0]).startswith(PROPOSED[:8]) and not is_head
                            run.font.color.rgb = RGBColor(0x22, 0x22, 0x22)
            if note:
                nb = sl.shapes.add_textbox(Inches(0.6), Inches(1.5 + rh * nr), Inches(12.1), Inches(0.6))
                nb.text_frame.word_wrap = True
                r_ = nb.text_frame.paragraphs[0].add_run()
                r_.text = note
                r_.font.size = Pt(10)
                r_.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
    prs.save(out / "paper_results.pptx")
    print(f"written {out / 'paper_results.pptx'}")


def md_table(df):
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * df.shape[1]]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if (isinstance(v, float) and not np.isfinite(v)) else
                                      (f"{v:.3f}" if isinstance(v, float) else str(v)) for v in r) + " |")
    return "\n".join(lines)


# ================================================================== main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser("make_paper_results")
    ap.add_argument("--final-dir", default="./final_v2")
    ap.add_argument("--imu-dir", default="./imu_check")
    ap.add_argument("--hidden-dir", default="./hidden_signals")
    ap.add_argument("--channel-dir", default="./channel_fusion")
    ap.add_argument("--out-dir", default="./paper_results")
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
    acts = sorted(np.unique(act))
    cellT = np.array([f"{a}|{b}" for a, b in zip(s, act)])
    Y = {r: F[f"y_{r}"].to_numpy(float) for r, _ in RATINGS}
    ctx = {r: F[f"score__ctx_logged__{r}"].to_numpy(float) for r, _ in RATINGS} if "score__ctx_logged__VAS" in F else None
    # scores: proposed (all seeds), baselines, context
    sc_prop, pa_prop = ensemble(folds, "proposed", n)
    if sc_prop is None:
        raise SystemExit("final/folds has no complete set of 'proposed' networks")
    S = {PROPOSED: {r: sc_prop[:, j] for j, (r, _) in enumerate(RATINGS)}}
    for key, lab, _, _ in BASE:                       # task context is part of TEEM, not a comparator
        if f"score__{key}__VAS" in F:
            S[lab] = {r: F[f"score__{key}__{r}"].to_numpy(float) for r, _ in RATINGS}
    PW = {r: {k: pp_auroc(Y[r], v[r], s) for k, v in S.items()} for r, _ in RATINGS}
    PB = {r: {k: pp_auroc(Y[r], v[r], s, gap=GAP_BIG) for k, v in S.items()} for r, _ in RATINGS}
    PT = {r: {k: pp_auroc(Y[r], v[r], s, cell=cellT) for k, v in S.items()} for r, _ in RATINGS}
    pd.DataFrame({f"{r} | {k}": v for r, _ in RATINGS for k, v in PW[r].items()}).rename_axis("participant").to_csv(
        out / "per_participant_auroc.csv")                   # every model, every participant (for re-plotting)
    md, slides = ["# Paper results (TEEM)\n"], []
    n_prop = len(seeds_of(folds, "proposed"))

    # ---------------------------------------------------------------- Table 2
    rows, praw = [], {r: {} for r, _ in RATINGS}
    for r, _ in RATINGS:
        for _, lab, _, _ in BASE:
            if lab in PW[r]:
                praw[r][lab] = paired(PW[r][lab], PW[r][PROPOSED])[3]
    padj = {}
    for r, _ in RATINGS:
        labs = [lab for _, lab, _, _ in BASE if lab in praw[r]]
        padj[r] = dict(zip(labs, holm([praw[r][x] for x in labs])))
    cur = None
    for key, lab, lvl, grp in BASE + [("proposed", PROPOSED, "Intermediate", None)]:
        if lab not in S:
            continue
        if grp and grp != cur:
            rows.append({"Model": grp, "Fusion level": "", **{c: "" for r, _ in RATINGS for c in
                                                            (f"{r} AUROC [95% CI]", f"{r} gap ≥ 1.5 SD", f"{r} p vs TEEM")}})
            cur = grp
        row = {"Model": lab, "Fusion level": lvl}
        for r, _ in RATINGS:
            row[f"{r} AUROC [95% CI]"] = ci_txt(PW[r][lab])
            row[f"{r} gap ≥ 1.5 SD"] = f"{PB[r][lab].mean():.3f}"
            row[f"{r} p vs TEEM"] = "—" if lab == PROPOSED else fp(padj[r][lab])
        rows.append(row)
    T2 = pd.DataFrame(rows)
    T2.to_csv(out / "Table2_main.csv", index=False)
    note2 = (f"VAS = mental fatigue, Borg CR10 = physical fatigue (perceived exertion). Within-participant pairwise AUROC (pairs ≥ {GAP} SD apart), "
             f"leave-one-participant-out, mean over {len(np.unique(s))} participants; 95% CI by participant bootstrap. "
             f"Gap ≥ 1.5 SD = AUROC on clearly different pairs only. p = Wilcoxon signed-rank vs TEEM, Holm-adjusted "
             f"over the {sum(lab in S for _, lab, _, _ in BASE)} baselines. TEEM = ensemble of {n_prop} networks. Task context is "
             f"an input of TEEM, not a comparator; its contribution is tested in the ablation (Table 3).")
    md.append("## Table 2\n\n" + md_table(T2) + "\n\n" + note2 + "\n")
    slides.append(("Table 2. Fatigue ranking performance of TEEM, basic models and published EEG–EMG fusion models",
                   "table", (T2, note2)))

    # ---------------------------------------------------------------- Figures 5, 6
    figure5(S, Y, s, PW, out)
    figure6(PW, out)
    slides.append(("Fig. 5. Within-participant fatigue ranking of TEEM and comparator models", "image",
                   (out / "Figure5_baselines.png", "(a, b) Mean AUROC with 95% CI for mental fatigue and physical fatigue "
                    "(dashed line, TEEM); (c, d) pooled pairwise ROC curves.")))
    slides.append(("Fig. 6. Per-participant within-participant AUROC for mental fatigue and physical fatigue", "image",
                   (out / "Figure6_per_participant.png", "")))

    # ---------------------------------------------------------------- Table 3 ablation (seed-matched)
    rows, abl_p = [], {r: {} for r, _ in RATINGS}
    for sec, items in ABL:
        rows.append({"Variant": sec, **{c: "" for r, _ in RATINGS for c in (f"{r} AUROC", f"{r} Δ [95% CI]", f"{r} p")}})
        for v, lab in items:
            sd = seeds_of(folds, v)
            if not sd:
                continue
            sv, _ = ensemble(folds, v, n, sd)
            sp, _ = ensemble(folds, "proposed", n, [x for x in sd if x in seeds_of(folds, "proposed")])
            if sv is None or sp is None:
                continue
            row = {"Variant": lab}
            for j, (r, _) in enumerate(RATINGS):
                a, b = pp_auroc(Y[r], sv[:, j], s), pp_auroc(Y[r], sp[:, j], s)
                dm, lo, hi, p, _, _ = paired(a, b)
                row[f"{r} AUROC"] = f"{a.mean():.3f}"
                row[f"{r} Δ [95% CI]"] = f"{dm:+.3f} [{lo:+.3f}, {hi:+.3f}]"
                row[f"{r} p"] = fp(p)
                abl_p[r][lab] = p
            rows.append(row)
    sd_abl = seeds_of(folds, "no_eeg") or seeds_of(folds, "no_cross")
    ref_txt = ""
    if sd_abl:
        sp, _ = ensemble(folds, "proposed", n, [x for x in sd_abl if x in seeds_of(folds, "proposed")])
        if sp is not None:
            ref_txt = " / ".join(f"{pp_auroc(Y[r], sp[:, j], s).mean():.3f}" for j, (r, _) in enumerate(RATINGS))
    T3 = pd.DataFrame(rows)
    T3.to_csv(out / "Table3_ablation.csv", index=False)
    note3 = (f"Δ = variant − TEEM, per participant, 95% CI by bootstrap; p = Wilcoxon signed-rank. Seed-matched: "
             f"each variant ({len(sd_abl)} networks per participant) is compared with TEEM averaged over the same "
             f"{len(sd_abl)} seeds (AUROC VAS / Borg = {ref_txt}).")
    md.append("## Table 3\n\n" + md_table(T3) + "\n\n" + note3 + "\n")
    # ---------------------------------------------------------------- signals-only TEEM vs each baseline
    # Same inputs as the baselines (signals only): answers whether the architecture itself outperforms them.
    sd_so = seeds_of(folds, "signals_only")
    so = ensemble(folds, "signals_only", n, sd_so)[0] if sd_so else None
    if so is not None:
        rows = []
        for j, (r, name) in enumerate(RATINGS):
            a = pp_auroc(Y[r], so[:, j], s)
            labs = [lab for _, lab, _, _ in BASE if lab in PW[r]]
            res = [paired(a, PW[r][lab]) for lab in labs]
            for lab, x, pa in zip(labs, res, holm([x[3] for x in res])):
                rows.append({"Outcome": name, "Baseline": lab, "Signals-only TEEM": f"{a.mean():.3f}",
                             "Baseline AUROC": f"{PW[r][lab].mean():.3f}",
                             "Δ [95% CI]": f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]", "p (Holm)": fp(pa),
                             "Participants higher": f"{x[4]}/{x[5]}"})
        TSO = pd.DataFrame(rows)
        TSO.to_csv(out / "TableS4_signals_only_vs_baselines.csv", index=False)
        md.append("## Table S4 (signals-only TEEM vs baselines, same inputs)\n\n" + md_table(TSO) + "\n\n"
                  f"Signals-only variant of TEEM ({len(sd_so)} networks per participant; no task context, no FiLM) "
                  "against each baseline. Δ = signals-only − baseline, paired by participant, 95% CI by bootstrap; "
                  "p = Wilcoxon signed-rank, Holm-adjusted across the baselines within each outcome.\n")
    md.append(manuscript_numbers(Y, s, cellT, PW, abl_p))
    if "exo" in d:                                         # repetitions of one block (same activity and exoskeleton)
        blk = np.array([f"{a}|{b}|{e}" for a, b, e in zip(s, act, d["exo"].astype(str))])
        L = ["Same activity and exoskeleton condition (repetitions of one block):", "",
             "| Rating | Pairs (participants) | TEEM (10 seeds) [95% CI] | Context only vs TEEM, same 5 seeds: "
             "AUROC, Δ [95% CI], p |", "|---|---|---|---|"]
        sd_c = seeds_of(folds, "context_only")
        sv_c, _ = ensemble(folds, "context_only", n, sd_c) if sd_c else (None, None)
        sp_c, _ = (ensemble(folds, "proposed", n, [x for x in sd_c if x in seeds_of(folds, "proposed")])
                   if sd_c else (None, None))
        for j, (r, name) in enumerate(RATINGS):
            npr = n_pairs(Y[r], s, cell=blk)
            a = pp_auroc(Y[r], sc_prop[:, j], s, cell=blk)
            lo, hi = boot(a)
            cmp = ""
            if sv_c is not None and sp_c is not None:
                ac, ap = pp_auroc(Y[r], sv_c[:, j], s, cell=blk), pp_auroc(Y[r], sp_c[:, j], s, cell=blk)
                dm, l2, h2, pv, _, _ = paired(ac, ap)
                cmp = f"{ac.mean():.3f} vs {ap.mean():.3f}, {dm:+.3f} [{l2:+.3f}, {h2:+.3f}], p {fp(pv)}"
            L.append(f"| {name} | {npr[0]} ({npr[1]}) | {a.mean():.3f} [{lo:.3f}, {hi:.3f}] | {cmp} |")
        md.append("\n".join(L) + "\n")
    slides.append(("Table 3. Ablation of TEEM: (a) modalities and task context; (b) fusion and interaction; "
                   "(c) temporal design and training", "table", (T3, note3)))

    # ---------------------------------------------------------------- Table 4 modality decomposition
    se, _ = ensemble(folds, "no_emg", n)                 # EEG arm (EEG + context)
    sm, _ = ensemble(folds, "no_eeg", n)                 # EMG arm (EMG + context)
    rows = []
    if se is not None and sm is not None:
        for j, (r, name) in enumerate(RATINGS):
            c = ctx[r] if ctx else None                   # signal part: task-context path removed first
            for _ in [0]:
                q = decompose(sc_prop[:, j], se[:, j], sm[:, j], s, c)
                rows.append({"Target": name, "R²": f"{q['R2']:.2f}",
                             "Weight share EEG": f"{q['weight_EEG']:.2f}", "Weight share EMG": f"{q['weight_EMG']:.2f}",
                             "Unique variance EEG": f"{q['unique_EEG']:.2f}", "Unique variance EMG": f"{q['unique_EMG']:.2f}",
                             "Shared variance": f"{q['shared']:.2f}"})
    T4 = pd.DataFrame(rows)
    if len(T4):
        T4.to_csv(out / "Table4_modality.csv", index=False)
        note4 = ("Signal part of the TEEM scores regressed on the signal part of its EEG arm (EMG removed) and EMG arm "
                 "(EEG removed), all z-scored within participant; the part explained by the linear task-context model is "
                 "removed from every score first" + ("" if ctx else " (not available: raw scores used)") + ". Weight "
                 "share = |standardised β| normalised to 1; unique/shared = commonality analysis.")
        md.append("## Score decomposition (numbers reported in the text, no table)\n\n" + md_table(T4) + "\n\n" + note4 + "\n")
        pass


    # ---------------------------------------------------------------- Table S5 is the fusion of EEG and EMG needed?
    # Seed-matched, from the saved networks only (no retraining): TEEM vs its own single-modality arms and vs the
    # average of those arms (what a late fusion of the two arms would give).
    sd_f = [x for x in seeds_of(folds, "no_eeg") if x in seeds_of(folds, "no_emg") and x in seeds_of(folds, "proposed")]
    if sd_f:
        fp_, _ = ensemble(folds, "proposed", n, sd_f)
        fe_, _ = ensemble(folds, "no_emg", n, sd_f)          # EEG arm (EEG + context)
        fm_, _ = ensemble(folds, "no_eeg", n, sd_f)          # EMG arm (EMG + context)
    if sd_f and fp_ is not None and fe_ is not None and fm_ is not None:
        rows, rel = [], {}
        for j, (r, name) in enumerate(RATINGS):
            f_, e_, m_ = fp_[:, j], fe_[:, j], fm_[:, j]
            av = (zw(e_, s) + zw(m_, s)) / 2
            A = {k: pp_auroc(Y[r], v, s) for k, v in (("full", f_), ("eeg", e_), ("emg", m_), ("avg", av))}
            W = {k: pp_auroc(Y[r], v, s, cell=cellT) for k, v in (("full", f_), ("eeg", e_), ("emg", m_), ("avg", av))}
            rel[r] = A["eeg"] - A["emg"]
            k_ = A["full"].index.intersection(A["eeg"].index).intersection(A["emg"].index)
            both = int((A["full"][k_] >= np.maximum(A["eeg"][k_], A["emg"][k_])).sum())
            dis = disagreement_acc(Y[r], f_, e_, m_, s)
            dav = disagreement_acc(Y[r], av, e_, m_, s)
            lo, hi = boot(dis)
            for lab, a_, b_ in (("All pairs: TEEM vs EEG arm", A["full"], A["eeg"]),
                                ("All pairs: TEEM vs EMG arm", A["full"], A["emg"]),
                                ("All pairs: TEEM vs average of the two arms", A["full"], A["avg"]),
                                ("Same activity: TEEM vs EEG arm", W["full"], W["eeg"]),
                                ("Same activity: TEEM vs EMG arm", W["full"], W["emg"]),
                                ("Same activity: TEEM vs average of the two arms", W["full"], W["avg"])):
                dm, l_, h_, pv, nb, nn = paired(a_, b_)
                rows.append({"Outcome": name, "Comparison": lab, "TEEM": f"{a_.mean():.3f}",
                             "Comparator": f"{b_.mean():.3f}", "Δ [95% CI]": f"{dm:+.3f} [{l_:+.3f}, {h_:+.3f}]",
                             "p": fp(pv), "Participants TEEM better": f"{nb}/{nn}"})
            rows.append({"Outcome": name, "Comparison": "Pairs the two arms order differently: share TEEM gets right",
                         "TEEM": f"{dis.mean():.3f}", "Comparator": f"{dav.mean():.3f} (average of arms)",
                         "Δ [95% CI]": f"vs 0.5: [{lo:.3f}, {hi:.3f}]", "p": fp(wil(dis - 0.5)),
                         "Participants TEEM better": f"{int((dis > 0.5).sum())}/{len(dis)}"})
            rows.append({"Outcome": name, "Comparison": "Participants for whom TEEM ≥ both arms",
                         "TEEM": f"{both}/{len(k_)}", "Comparator": "", "Δ [95% CI]": "", "p": "",
                         "Participants TEEM better": ""})
        k_ = rel["VAS"].index.intersection(rel["Borg"].index)
        dd = (rel["VAS"][k_] - rel["Borg"][k_]).to_numpy()
        lo, hi = boot(dd)
        rows.append({"Outcome": "Mental vs physical", "Comparison": "Relative weight of EEG: (EEG arm − EMG arm) for "
                     "mental fatigue minus the same for physical fatigue", "TEEM": "",
                     "Comparator": f"mental {rel['VAS'][k_].mean():+.3f}, physical {rel['Borg'][k_].mean():+.3f}",
                     "Δ [95% CI]": f"{dd.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]", "p": fp(wil(dd)),
                     "Participants TEEM better": f"{int((dd > 0).sum())}/{len(dd)} (EEG relatively stronger for mental)"})
        TS11 = pd.DataFrame(rows)
        TS11.to_csv(out / "TableS5_fusion.csv", index=False)
        note11 = (f"Seed-matched ({len(sd_f)} networks per participant for each single model). EEG arm = TEEM without EMG, "
                  "EMG arm = TEEM without EEG (both keep the task context). Average of the two arms = mean of their "
                  f"within-participant z-scores (a late fusion of the arms; it pools 2 x {len(sd_f)} networks against "
                  f"TEEM's {len(sd_f)}, which favours the average). Same activity = pairs of the same participant "
                  "and activity, where the task context cannot order the trials. Disagreement pairs: rating pairs the two "
                  "arms order in opposite directions; 0.5 = no better than following one arm at random. p = Wilcoxon "
                  "signed-rank across participants, unadjusted.")
        md.append("## Table S5 (fusion of EEG and EMG)\n\n" + md_table(TS11) + "\n\n" + note11 + "\n")
        slides.append(("Table S5. Contribution of EEG–EMG fusion beyond either modality", "table", (TS11, note11)))


    # ---------------------------------------------------------------- Modality specificity: EEG for mental, EMG for physical?
    # Hypothesis fixed before the run: EEG carries more of mental fatigue and EMG more of physical fatigue. Because the
    # two ratings are correlated within participants, each is also tested after removing the part shared with the other
    # rating (outcome-specific targets). PRIMARY test = modality x outcome interaction on the outcome-specific targets
    # with the TEEM arms (all pairs and same-activity pairs); everything else is supporting or exploratory.
    if sd_f and fe_ is not None and fm_ is not None:
        TGT = [("Mental fatigue (VAS)", Y["VAS"], 0), ("Physical fatigue (Borg CR10)", Y["Borg"], 1),
               ("Mental-specific (VAS adjusted for Borg)", adjust_for(Y["VAS"], Y["Borg"], s), 0),
               ("Physical-specific (Borg adjusted for VAS)", adjust_for(Y["Borg"], Y["VAS"], s), 1)]
        stat = np.isin(act, ["overhead", "outstretched_reach", "standing"])
        PAIRS = [("All pairs", None, np.ones(n, bool)), ("Same activity", cellT, np.ones(n, bool)),
                 ("Same activity, static activities", cellT, stat), ("Same activity, dynamic activities", cellT, ~stat)]
        MODELS = [("TEEM arms (EEG + context vs EMG + context)", fe_, fm_)]
        if "EEG only" in S and "EMG only" in S:
            MODELS.append(("Signal-only baselines (EEG only vs EMG only)",
                           np.c_[S["EEG only"]["VAS"], S["EEG only"]["Borg"]],
                           np.c_[S["EMG only"]["VAS"], S["EMG only"]["Borg"]]))
        rows, DIFF = [], {}
        for mlab, E_, M_ in MODELS:
            for tlab, yt, j in TGT:
                for plab, cl, k in PAIRS:
                    ae = pp_auroc(yt[k], E_[k, j], s[k], cell=None if cl is None else cl[k])
                    am = pp_auroc(yt[k], M_[k, j], s[k], cell=None if cl is None else cl[k])
                    kk = ae.index.intersection(am.index)
                    if len(kk) < 3:
                        continue
                    DIFF[(mlab, tlab, plab)] = ae[kk] - am[kk]
                    dm, lo, hi, pv, nb, nn = paired(ae, am)
                    rows.append({"Models": mlab, "Target": tlab, "Pairs": plab, "EEG AUROC": f"{ae[kk].mean():.3f}",
                                 "EMG AUROC": f"{am[kk].mean():.3f}", "EEG − EMG [95% CI]": f"{dm:+.3f} [{lo:+.3f}, {hi:+.3f}]",
                                 "p": fp(pv), "EEG higher": f"{nb}/{nn}"})
            for tA, tB in ((TGT[2][0], TGT[3][0]), (TGT[0][0], TGT[1][0])):
                for plab, _, _ in PAIRS[:2]:
                    if (mlab, tA, plab) not in DIFF or (mlab, tB, plab) not in DIFF:
                        continue
                    d1, d2 = DIFF[(mlab, tA, plab)], DIFF[(mlab, tB, plab)]
                    kk = d1.index.intersection(d2.index)
                    dd = (d1[kk] - d2[kk]).to_numpy()
                    lo, hi = boot(dd)
                    rows.append({"Models": mlab, "Target": f"Interaction: (EEG − EMG) for {tA.split(' (')[0].lower()} minus "
                                 f"for {tB.split(' (')[0].lower()}", "Pairs": plab, "EEG AUROC": "", "EMG AUROC": "",
                                 "EEG − EMG [95% CI]": f"{dd.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]", "p": fp(wil(dd)),
                                 "EEG higher": f"{int((dd > 0).sum())}/{len(dd)}"})
        TSP = pd.DataFrame(rows)
        TSP.to_csv(out / "Modality_specificity_ranking.csv", index=False)
        noteSP = ("Per-participant pairwise AUROC (pairs ≥ 0.6 SD apart) of the EEG and EMG versions of each model; mental "
                  "targets are scored with the mental head and physical targets with the physical head. Outcome-specific "
                  "targets remove, within each participant, the part of one rating linearly explained by the other. "
                  "Static activities = overhead work, outstretched arm reach and prolonged standing; dynamic = lifting, "
                  "deep squatting, twisting/asymmetrical reach and weighted walking. TEEM arms: "
                  f"{len(sd_f)} seeds each. Interaction > 0 = EEG relatively stronger for the first outcome. p = Wilcoxon "
                  "signed-rank across participants, unadjusted; the primary test is the interaction on the "
                  "outcome-specific targets for the TEEM arms.")
        md.append("## Table 4 (outcome specificity of EEG and EMG; full version, the paper shows the TEEM arms, all pairs and same activity)\n\n"
                  + md_table(TSP) + "\n\n" + noteSP + "\n")
        # rating-level: unique variance of each rating (signal part) explained by the EEG arm and the EMG arm
        rows = []
        for tlab, yt, j in TGT:
            y_, e_, m_ = zw(yt, s), zw(fe_[:, j], s), zw(fm_[:, j], s)
            if ctx is not None:
                c = zw(ctx["VAS" if j == 0 else "Borg"], s)
                y_, e_, m_ = (v - np.polyval(np.polyfit(c, v, 1), c) for v in (y_, e_, m_))
            rb, ue, um, lo, hi, pv = commonality_boot(y_, e_, m_, s)
            rows.append({"Target": tlab, "R² (both arms)": f"{rb:.3f}", "Unique to EEG": f"{ue:.3f}",
                         "Unique to EMG": f"{um:.3f}", "Shared": f"{max(rb - ue - um, 0):.3f}",
                         "EEG − EMG unique [95% CI]": f"{ue - um:+.3f} [{lo:+.3f}, {hi:+.3f}]", "p (bootstrap)": fp(pv)})
        TSV = pd.DataFrame(rows)
        TSV.to_csv(out / "Modality_specificity_variance.csv", index=False)
        noteSV = ("Variance of each rating explained by the scores of the EEG arm and the EMG arm of TEEM (commonality "
                  "analysis), all z-scored within participant, after removing from the rating and from both scores the part "
                  "explained by the linear task-context model, so only signal-driven variation is compared. 95% CI and "
                  "two-sided p from 2,000 participant bootstrap resamples.")
        md.append("## Outcome specificity: share of each rating explained (reported in the text)\n\n" + md_table(TSV) + "\n\n" + noteSV + "\n")



    # ---------------------------------------------------------------- Exploratory: where and when EEG contributes
    # Aim: understand the EEG and EMG contributions, mental fatigue first, and find directions for improvement. All
    # analyses below are reported in full whatever their outcome.
    if sd_f and fp_ is not None and fe_ is not None and fm_ is not None:
        exo_ = d["exo"].astype(str).to_numpy()
        block_ = np.array([f"{a}|{b}" for a, b in zip(act, exo_)])
        rows = []
        for j, (r, name) in enumerate(RATINGS):
            sdy = float(np.std(Y[r]))
            sets = [("All pairs", None, None, GAP),
                    ("Clearly different pairs (≥ 1.5 SD)", None, None, GAP_BIG),
                    ("Same activity and exoskeleton block (time on task only)", block_, "same", GAP),
                    ("Same activity, other exoskeleton condition", None, "exo", GAP),
                    ("Different activities", act, "diff", GAP)]
            for lab, g_, mode, gap_ in sets:
                def A(v, g_=g_, mode=mode, gap_=gap_):
                    if mode is None:
                        return pp_auroc(Y[r], v[:, j], s, gap=gap_)
                    if mode == "exo":
                        return _exo_pairs(Y[r], v[:, j], s, act, exo_, sdy)
                    return pp_auroc_mode(Y[r], v[:, j], s, g_, mode, sdy, gap=gap_)
                a_f, a_ne, a_e, a_m = A(fp_), A(fm_), A(fe_), A(fm_)
                dm, lo, hi, pv, nb, nn = paired(a_f, a_ne)
                dm2, lo2, hi2, pv2, _, _ = paired(a_e, a_m)
                kk = a_f.index.intersection(a_ne.index)
                rows.append({"Outcome": name, "Pairs": lab, "TEEM": f"{a_f[kk].mean():.3f}",
                             "Without EEG": f"{a_ne[kk].mean():.3f}",
                             "EEG contribution [95% CI]": f"{dm:+.3f} [{lo:+.3f}, {hi:+.3f}]", "p": fp(pv),
                             "EEG arm − EMG arm [95% CI]": f"{dm2:+.3f} [{lo2:+.3f}, {hi2:+.3f}]", "p (arms)": fp(pv2),
                             "Participants": nn})
        TW_ = pd.DataFrame(rows)
        TW_.to_csv(out / "EEG_contribution_by_pairs.csv", index=False)
        md.append("## Exploratory: EEG contribution by type of pair (new)\n\n" + md_table(TW_) + "\n\n"
                  f"Seed-matched ({len(sd_f)} networks). EEG contribution = TEEM − TEEM without EEG; EEG arm = "
                  "without EMG, EMG arm = without EEG. Same block = same activity and exoskeleton condition, so the pair "
                  "differs only in time on task; other exoskeleton condition = same activity, with vs without the "
                  "exoskeleton. p = Wilcoxon signed-rank, unadjusted.\n")
        # participant level: does EEG matter more for people whose mental fatigue diverges from their physical fatigue?
        rows = []
        coup = pd.Series({p_: (np.corrcoef(Y["VAS"][s == p_], Y["Borg"][s == p_])[0, 1]
                               if np.std(Y["VAS"][s == p_]) > 0 and np.std(Y["Borg"][s == p_]) > 0 else np.nan)
                          for p_ in np.unique(s)})
        for j, (r, name) in enumerate(RATINGS):
            a_f, a_ne = pp_auroc(Y[r], fp_[:, j], s), pp_auroc(Y[r], fm_[:, j], s)
            a_e, a_m = pp_auroc(Y[r], fe_[:, j], s), pp_auroc(Y[r], fm_[:, j], s)
            for lab, v_ in (("EEG contribution (TEEM − without EEG)", a_f - a_ne),
                            ("EEG arm − EMG arm", a_e - a_m)):
                kk = v_.dropna().index.intersection(coup.dropna().index)
                rho, pr_ = spearmanr(1 - coup[kk], v_[kk])
                lo_ = kk[(coup[kk] >= coup[kk].median()).to_numpy()]
                hi_ = kk[(coup[kk] < coup[kk].median()).to_numpy()]
                rows.append({"Outcome": name, "Measure": lab,
                             "Spearman ρ with mental–physical dissociation": f"{rho:+.2f}", "p": fp(pr_),
                             "Mean, strongly coupled half": f"{v_[lo_].mean():+.3f}",
                             "Mean, weakly coupled half": f"{v_[hi_].mean():+.3f}", "Participants": len(kk)})
        TD_ = pd.DataFrame(rows)
        TD_.to_csv(out / "EEG_contribution_vs_dissociation.csv", index=False)
        md.append("## Exploratory: EEG contribution and the coupling of mental and physical ratings (new)\n\n"
                  + md_table(TD_) + "\n\nDissociation = 1 − within-participant correlation between the VAS and Borg "
                  f"ratings (median coupling r = {coup.median():.2f}). Halves split at the median coupling. "
                  "Spearman across participants, unadjusted.\n")
    # EEG markers of each outcome (do the EEG features carry mental-specific information, and where?)
    wf2 = fin / "window_features.npz"
    if wf2.exists():
        W2 = np.load(wf2, allow_pickle=True)
        pos2 = {str(k): i for i, k in enumerate(W2["keys"])}
        idx2 = np.array([pos2.get(str(k), -1) for k in F["trial_key"].astype(str)])
        X_ = np.nanmean(W2["eeg"][..., :14].astype(float), axis=(1, 2))[np.maximum(idx2, 0)]   # [trials, 14 el, 14 f]
        X_[idx2 < 0] = np.nan
        CH = ["AF3", "F7", "F3", "FC5", "T7", "P7", "O1", "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"]
        REG = {"Frontal (AF3, AF4, F3, F4, F7, F8)": ["AF3", "AF4", "F3", "F4", "F7", "F8"],
               "Frontocentral (FC5, FC6)": ["FC5", "FC6"], "Temporal (T7, T8)": ["T7", "T8"],
               "Parietal (P7, P8)": ["P7", "P8"], "Occipital (O1, O2)": ["O1", "O2"]}
        FEAT = {"θ relative power": 6, "α relative power": 7, "β relative power": 8, "θ/α": 10, "(θ + α)/β": 11,
                "Spectral entropy": 13}
        tg = {"Mental fatigue (VAS)": Y["VAS"], "Physical fatigue (Borg)": Y["Borg"],
              "Mental-specific (VAS adjusted for Borg)": adjust_for(Y["VAS"], Y["Borg"], s),
              "Physical-specific (Borg adjusted for VAS)": adjust_for(Y["Borg"], Y["VAS"], s)}
        rows = []
        for reg, chs in REG.items():
            ci = [CH.index(c) for c in chs]
            for fl, fi in FEAT.items():
                x = np.nanmean(X_[:, ci, fi], 1)
                for tl, yv in tg.items():
                    rs = []
                    for p_ in np.unique(s):
                        k_ = (s == p_) & np.isfinite(x)
                        if k_.sum() >= 8 and np.std(x[k_]) > 0 and np.std(yv[k_]) > 0:
                            rs.append(spearmanr(x[k_], yv[k_])[0])
                    rs = np.array(rs)
                    z_ = np.arctanh(np.clip(rs, -0.999, 0.999))
                    rows.append({"Region": reg, "Feature": fl, "Target": tl, "Mean within-participant r": rs.mean(),
                                 "Participants with that sign": f"{int(max((rs > 0).sum(), (rs < 0).sum()))}/{len(rs)}",
                                 "p": wil(z_)})
        TM_ = pd.DataFrame(rows)
        q_ = np.ones(len(TM_))                              # Benjamini-Hochberg over all region x feature x target tests
        pv_ = TM_["p"].to_numpy()
        o_ = np.argsort(pv_)
        m_ = len(pv_)
        run_ = 1.0
        for rank in range(m_ - 1, -1, -1):
            k_ = o_[rank]
            run_ = min(run_, pv_[k_] * m_ / (rank + 1))
            q_[k_] = run_
        TM_["q (FDR)"] = q_
        TM_ = TM_.sort_values(["Target", "p"])
        TM_["Mean within-participant r"] = TM_["Mean within-participant r"].map(lambda v: f"{v:+.2f}")
        TM_["p"] = TM_["p"].map(fp)
        TM_["q (FDR)"] = TM_["q (FDR)"].map(fp)
        TM_.to_csv(out / "EEG_markers_by_region.csv", index=False)
        summ = TM_.assign(sig=TM_["q (FDR)"].map(lambda v: v == "<0.001" or float(v) < 0.05)).groupby("Target")["sig"].sum()
        md.append("## Exploratory: EEG markers of each outcome by region (new)\n\nFDR-significant region × feature "
                  "markers per target: " + "; ".join(f"{k} {int(v)}" for k, v in summ.items()) + "\n\n"
                  + md_table(TM_.groupby("Target").head(6)) + "\n\nTrial EEG features averaged over window lengths "
                  "and task parts and over the electrodes of each region; within-participant Spearman r with each target, "
                  "Wilcoxon on Fisher-z across participants, Benjamini-Hochberg over all region × feature × target tests. "
                  "Top six per target shown; full table in EEG_markers_by_region.csv.\n")

    # ---------------------------------------------------------------- EEG signal quality and the EEG contribution
    # Hypothesis fixed before the run: EEG from a wireless headset during whole-body work is often contaminated, so its
    # contribution should be larger where the EEG is clean. Trial quality = share of artifact-free EEG windows (all
    # scales and task parts; 0 if the EEG was unusable), from final_v2/window_features.npz. Within each participant the
    # trials are split at that participant's median quality; pairs are formed within each half. EEG contribution =
    # TEEM minus the variant without EEG (same seeds).
    wf = fin / "window_features.npz"
    if sd_f and fp_ is not None and fe_ is not None and fm_ is not None and wf.exists():
        W_ = np.load(wf, allow_pickle=True)
        pos_ = {str(k): i for i, k in enumerate(W_["keys"])}
        mE_ = W_["mE"].reshape(len(W_["keys"]), -1).astype(float)
        qual_all = np.nanmean(mE_, 1) * W_["eeg_ok"].astype(float)
        idx_ = np.array([pos_.get(str(k), -1) for k in F["trial_key"].astype(str)])
        qual = np.where(idx_ >= 0, qual_all[np.maximum(idx_, 0)], np.nan)
        clean = np.zeros(n, bool)
        for p_ in np.unique(s):
            k_ = s == p_
            clean[k_] = qual[k_] >= np.nanmedian(qual[k_])
        rows, CON = [], {}
        for j, (r, name) in enumerate(RATINGS):
            sdy = float(np.std(Y[r]))
            for hl, k_ in (("Cleaner half of each participant's EEG", clean), ("Noisier half", ~clean)):
                a_full = pp_auroc(Y[r][k_], fp_[k_, j], s[k_], sd=sdy)
                a_noeeg = pp_auroc(Y[r][k_], fm_[k_, j], s[k_], sd=sdy)
                a_eegarm = pp_auroc(Y[r][k_], fe_[k_, j], s[k_], sd=sdy)
                kk = a_full.index.intersection(a_noeeg.index)
                CON[(r, hl)] = a_full[kk] - a_noeeg[kk]
                dm, lo, hi, pv, nb, nn = paired(a_full, a_noeeg)
                dm2, lo2, hi2, pv2, nb2, nn2 = paired(a_eegarm, a_noeeg)
                rows.append({"Outcome": name, "Pairs": hl, "Artifact-free EEG share": f"{np.nanmean(qual[k_]):.2f}",
                             "TEEM": f"{a_full[kk].mean():.3f}", "Without EEG": f"{a_noeeg[kk].mean():.3f}",
                             "EEG contribution [95% CI]": f"{dm:+.3f} [{lo:+.3f}, {hi:+.3f}]", "p": fp(pv),
                             "EEG arm − EMG arm [95% CI]": f"{dm2:+.3f} [{lo2:+.3f}, {hi2:+.3f}]", "p (arms)": fp(pv2),
                             "Participants": nn})
            c1, c2 = CON[(r, "Cleaner half of each participant's EEG")], CON[(r, "Noisier half")]
            kk = c1.index.intersection(c2.index)
            dd = (c1[kk] - c2[kk]).to_numpy()
            lo, hi = boot(dd)
            rows.append({"Outcome": name, "Pairs": "Difference: cleaner minus noisier", "Artifact-free EEG share": "",
                         "TEEM": "", "Without EEG": "",
                         "EEG contribution [95% CI]": f"{dd.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]", "p": fp(wil(dd)),
                         "EEG arm − EMG arm [95% CI]": "", "p (arms)": "", "Participants": len(dd)})
            # participant level: is the EEG contribution larger for participants with cleaner EEG?
            a_full = pp_auroc(Y[r], fp_[:, j], s)
            a_noeeg = pp_auroc(Y[r], fm_[:, j], s)
            kk = a_full.index.intersection(a_noeeg.index)
            qp = pd.Series({p_: np.nanmean(qual[s == p_]) for p_ in kk})
            rho, pr_ = spearmanr(qp[kk], (a_full[kk] - a_noeeg[kk]))
            rows.append({"Outcome": name, "Pairs": "Across participants: EEG quality vs EEG contribution",
                         "Artifact-free EEG share": f"{qp.min():.2f}–{qp.max():.2f}", "TEEM": "", "Without EEG": "",
                         "EEG contribution [95% CI]": f"Spearman ρ = {rho:+.2f}", "p": fp(pr_),
                         "EEG arm − EMG arm [95% CI]": "", "p (arms)": "", "Participants": len(kk)})
        TQ = pd.DataFrame(rows)
        TQ.to_csv(out / "EEG_quality_contribution.csv", index=False)
        noteQ = (f"Seed-matched ({len(sd_f)} networks per model). Trial EEG quality = share of artifact-free EEG windows "
                 "(0 when the EEG was unusable); each participant's trials split at that participant's median; pairs "
                 "(≥ 0.6 SD of the full rating distribution apart) formed within each half. EEG contribution = TEEM − "
                 "TEEM without EEG. p = Wilcoxon signed-rank across participants (Spearman for the across-participant "
                 "row), unadjusted. Hypothesis fixed before the run: larger EEG contribution where the EEG is cleaner.")
        md.append("## EEG signal quality and the EEG contribution (new)\n\n" + md_table(TQ) + "\n\n" + noteQ + "\n")
    elif not wf.exists():
        md.append("## EEG signal quality and the EEG contribution (new)\n\nfinal_v2/window_features.npz not found.\n")

    # ---------------------------------------------------------------- EEG weight in a late combination of the two arms
    # Question: when the scores of the EEG arm and the EMG arm are combined, S_w = w * z(EEG arm) + (1 - w) * z(EMG arm),
    # which EEG weight w ranks each outcome best, and is it higher for mental fatigue than for physical fatigue?
    # No network is retrained and no checkpoint is needed: the saved trial scores of the two arms are reused. w is
    # chosen without the held-out participant (leave-one-participant-out over the 25 others), so the AUROC of the
    # selected combination is not tuned on the participant it is scored on. Hypothesis fixed before the run: the
    # selected EEG weight is higher for mental fatigue than for physical fatigue.
    if sd_f and fe_ is not None and fm_ is not None:
        WGRID = np.round(np.linspace(0, 1, 11), 2)
        sd_ctx = [x for x in seeds_of(folds, "context_only") if x in sd_f]
        fc_ = ensemble(folds, "context_only", n, sd_ctx)[0] if sd_ctx else None
        TGTW = [("Mental fatigue", Y["VAS"], 0), ("Physical fatigue", Y["Borg"], 1),
                ("Mental-specific (adjusted for physical fatigue)", adjust_for(Y["VAS"], Y["Borg"], s), 0),
                ("Physical-specific (adjusted for mental fatigue)", adjust_for(Y["Borg"], Y["VAS"], s), 1)]
        CURVE, WSEL, rows = {}, {}, []
        for tlab, yt, j in TGTW:
            ze, zm = zw(fe_[:, j], s), zw(fm_[:, j], s)
            M = pd.DataFrame({w: pp_auroc(yt, w * ze + (1 - w) * zm, s) for w in WGRID})   # participants x weights
            M = M.dropna()
            CURVE[tlab] = M
            ps = list(M.index)
            sel = pd.Series({q: float(M.drop(index=q).mean().idxmax()) for q in ps})          # w chosen without q
            nested = pd.Series({q: float(M.loc[q, sel[q]]) for q in ps})
            WSEL[tlab] = sel
            full_ = pp_auroc(yt, fp_[:, j], s)
            ctx_ = pp_auroc(yt, fc_[:, j], s) if fc_ is not None else None
            best_w = float(M.mean().idxmax())
            row = {"Target": tlab, "Best EEG weight (all participants)": f"{best_w:.1f}",
                   "Selected EEG weight, held-out folds (mean, range)": f"{sel.mean():.2f} ({sel.min():.1f}–{sel.max():.1f})",
                   "EMG arm (w = 0)": f"{M[0.0].mean():.3f}", "Average (w = 0.5)": f"{M[0.5].mean():.3f}",
                   "EEG arm (w = 1)": f"{M[1.0].mean():.3f}", "Selected w (nested)": f"{nested.mean():.3f}",
                   "TEEM": f"{full_[ps].mean():.3f}"}
            dm, lo, hi, pv, nb, nn = paired(nested, full_[ps])
            row["Selected w − TEEM [95% CI]"] = f"{dm:+.3f} [{lo:+.3f}, {hi:+.3f}]"
            row["p"] = fp(pv)
            if ctx_ is not None and j == (0 if tlab.startswith("Mental") else 1) and "specific" not in tlab:
                row["Task context only"] = f"{ctx_.reindex(ps).mean():.3f}"
            else:
                row["Task context only"] = ""
            rows.append(row)
        # primary test: selected EEG weight, mental minus physical (participant bootstrap of the best weight)
        rng = np.random.default_rng(0)
        for (ta, tb, lab) in ((TGTW[0][0], TGTW[1][0], "Mental fatigue minus physical fatigue"),
                              (TGTW[2][0], TGTW[3][0], "Mental-specific minus physical-specific")):
            Ma, Mb = CURVE[ta], CURVE[tb]
            kk = Ma.index.intersection(Mb.index)
            Ma, Mb = Ma.loc[kk], Mb.loc[kk]
            diff0 = float(Ma.mean().idxmax()) - float(Mb.mean().idxmax())
            bs = []
            for _ in range(N_BOOT):
                ii = rng.integers(0, len(kk), len(kk))
                bs.append(float(Ma.iloc[ii].mean().idxmax()) - float(Mb.iloc[ii].mean().idxmax()))
            bs = np.array(bs)
            # per participant: AUROC gain from leaning toward EEG (w = 0.7 vs 0.3), mental minus physical
            g = ((Ma[0.7] - Ma[0.3]) - (Mb[0.7] - Mb[0.3])).to_numpy()
            lo, hi = boot(g)
            rows.append({"Target": lab, "Best EEG weight (all participants)": f"{diff0:+.1f}",
                         "Selected EEG weight, held-out folds (mean, range)":
                             f"{WSEL[ta].reindex(kk).mean() - WSEL[tb].reindex(kk).mean():+.2f}",
                         "EMG arm (w = 0)": "", "Average (w = 0.5)": "", "EEG arm (w = 1)": "",
                         "Selected w (nested)": f"bootstrap 95% CI of the weight difference "
                                                f"[{np.percentile(bs, 2.5):+.1f}, {np.percentile(bs, 97.5):+.1f}]; "
                                                f"share > 0: {np.mean(bs > 0):.2f}",
                         "TEEM": "",
                         "Selected w − TEEM [95% CI]": f"gain of w 0.7 vs 0.3, mental minus physical: "
                                                           f"{g.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]",
                         "p": fp(wil(g)), "Task context only": f"{int((g > 0).sum())}/{len(g)} participants > 0"})
        TW = pd.DataFrame(rows)
        TW.to_csv(out / "EEG_weight_late_combination.csv", index=False)
        cur = pd.DataFrame({t: CURVE[t].mean() for t in CURVE}).rename_axis("EEG weight w").reset_index()
        cur.to_csv(out / "EEG_weight_curve.csv", index=False)
        figure_eeg_weight(cur, out)
        noteW = (f"Seed-matched ({len(sd_f)} networks per arm). S_w = w × z(EEG arm) + (1 − w) × z(EMG arm), z-scored "
                 "within participant; EEG arm = TEEM without EMG, EMG arm = TEEM without EEG (both keep the task "
                 "context), so w weights the two arms, not EEG and EMG in isolation. Nested: for each held-out "
                 "participant, w (grid 0, 0.1, ..., 1) maximizes the mean AUROC of the other participants and is then "
                 "scored on the held-out participant. Mental targets use the mental fatigue head, physical targets the "
                 "physical fatigue head. The combination pools 2 x 5 networks against TEEM's 5, which favours the "
                 "combination. p = Wilcoxon signed-rank across participants, unadjusted. Hypothesis fixed "
                 "before the run: higher EEG weight for mental fatigue than for physical fatigue.")
        md.append("## Exploratory: EEG weight in a late combination of the EEG and EMG arms (new)\n\n" + md_table(TW)
                  + "\n\nMean AUROC by EEG weight:\n\n" + md_table(cur.round(3)) + "\n\n" + noteW + "\n")
        slides.append(("Fig. S3. Ranking by a late combination of the EEG and EMG arms against the EEG weight", "image",
                       (out / "FigureS3_EEG_weight.png", noteW)))

    # ---------------------------------------------------------------- Fig 7, Table S7 (activity recognition)
    if pa_prop is not None:
        a_idx = np.array([acts.index(a) for a in act])
        raw_pred = pa_prop.argmax(1)
        # the activity head is trained with plain cross-entropy, and twisting/asymmetrical reach has one trial per
        # condition (50 trials vs 155-156), so its posterior is pulled toward the frequent classes. Dividing by the
        # class frequencies of the training participants (logit adjustment; Menon et al. 2021) gives the decision rule
        # for balanced accuracy; no network is retrained and no held-out label is used.
        pred = np.empty(n, int)
        for p_ in np.unique(s):
            k_ = s == p_
            prior = np.bincount(a_idx[~k_], minlength=len(acts)) / (~k_).sum()
            pred[k_] = (pa_prop[k_] / np.maximum(prior, 1e-9)).argmax(1)
        cm = np.zeros((len(acts), len(acts)), int)
        for t_, p_ in zip(a_idx, pred):
            cm[t_, p_] += 1
        figure7(cm, acts, out)
        slides.append(("Fig. 7. Activity recognised from the signals by the TEEM backbone for held-out participants",
                       "image", (out / "Figure7_activity_confusion.png", "Counts; colour = share of the true activity.")))
        rows = []
        for k, a in enumerate(acts):
            tp = cm[k, k]
            rec, pre = tp / cm[k].sum(), tp / max(cm[:, k].sum(), 1)
            rows.append({"Activity": ACT_NAME.get(a, a), "Trials": int(cm[k].sum()), "Correct": int(tp),
                         "Recall": f"{rec:.3f}", "Precision": f"{pre:.3f}",
                         "F1": f"{2 * rec * pre / max(rec + pre, 1e-9):.3f}"})
        R = np.array([[float(x["Recall"]), float(x["Precision"]), float(x["F1"])] for x in rows])
        rows.append({"Activity": "Macro average", "Trials": int(cm.sum()), "Correct": int(np.trace(cm)),
                     "Recall": f"{R[:, 0].mean():.3f}", "Precision": f"{R[:, 1].mean():.3f}", "F1": f"{R[:, 2].mean():.3f}"})
        T7 = pd.DataFrame(rows)
        T7.to_csv(out / "TableS7_activity_class.csv", index=False)
        acc, bacc = float((pred == a_idx).mean()), float(R[:, 0].mean())
        racc = float((raw_pred == a_idx).mean())
        rbacc = float(np.mean([(raw_pred[a_idx == k] == k).mean() for k in range(len(acts))]))
        note7 = (f"Held-out participants; decision corrected for the activity frequencies of the training participants "
                 f"(logit adjustment). Accuracy {acc:.3f}, balanced accuracy {bacc:.3f} (chance {1 / len(acts):.3f}); "
                 f"uncorrected argmax: accuracy {racc:.3f}, balanced accuracy {rbacc:.3f}.")
        md.append("## Table S7\n\n" + md_table(T7) + "\n\n" + note7 + "\n\nConfusion matrix (rows = true):\n\n"
                  + md_table(pd.DataFrame(cm, index=[ACT_NAME.get(a, a) for a in acts],
                                          columns=[ACT_NAME.get(a, a) for a in acts]).rename_axis("True activity").reset_index()) + "\n")
        slides.append(("Table S7. Activity classification by the TEEM backbone for held-out participants", "table",
                       (T7, note7)))

    # ---------------------------------------------------------------- Table S8 within-activity ranking
    rows = []
    for a in acts + ["all"]:
        row = {"Activity": "All activities" if a == "all" else ACT_NAME.get(a, a)}
        for r, name in RATINGS:
            if a == "all":
                v = PT[r][PROPOSED]
            else:
                k = act == a
                once = pd.Series(s[k]).value_counts().max() <= 2      # performed once per exoskeleton condition
                v = pp_auroc(Y[r][k], sc_prop[k, [x for x, _ in RATINGS].index(r)], s[k],
                             min_pairs=1 if once else MIN_PAIRS)
            row[f"{name} AUROC [95% CI]"] = ci_txt(v) if len(v) else "n/a"
            row[f"{name} participants"] = len(v)
        rows.append(row)
    T6 = pd.DataFrame(rows)
    T6.to_csv(out / "TableS8_within_activity.csv", index=False)
    md.append("## Table S8\n\n" + md_table(T6) + "\n")
    slides.append(("Table S8. Within-activity fatigue ranking of TEEM", "table",
                   (T6, "Pairs of the same participant and activity (≥ 0.6 SD apart); participants with ≥ 3 such pairs. "
                        "Twisting/asymmetrical reach was performed once per exoskeleton condition, so it gives at most one "
                        "pair per participant (with vs without the exoskeleton); its AUROC is the share of participants "
                        "whose pair was ordered correctly.")))

    # ---------------------------------------------------------------- Fig S2 windows (seed-matched)
    sw = seeds_of(folds, "win_1s")
    if sw:
        sp, _ = ensemble(folds, "proposed", n, [x for x in sw if x in seeds_of(folds, "proposed")])
        win = {r: [] for r, _ in RATINGS}
        for w in SCALES:
            sv, _ = ensemble(folds, f"win_{w}s", n)
            if sv is not None:
                for j, (r, _) in enumerate(RATINGS):
                    win[r].append((w, pp_auroc(Y[r], sv[:, j], s)))
        if sp is not None and all(win[r] for r, _ in RATINGS):
            ref = {r: pp_auroc(Y[r], sp[:, j], s) for j, (r, _) in enumerate(RATINGS)}
            TW = figureS2(win, ref, out)
            TW.to_csv(out / "FigureS2_windows.csv", index=False)
            md.append("## Fig. S2 data\n\n" + md_table(TW) + "\n")
            slides.append(("Fig. S2. Effect of window length on TEEM", "image",
                           (out / "FigureS2_windows.png",
                            f"(a, b) AUROC with 95% CI for single windows of 1–10 s against the multi-scale model (blue); "
                            f"(c, d) difference from multi-scale with 95% CI, Holm-adjusted Wilcoxon. Seed-matched "
                            f"({len(sw)} networks per participant).")))
    # ---------------------------------------------------------------- Fig 8 reference levels
    from . import run_hidden_signals as H
    exo = d["exo"].astype(str).to_numpy()
    ex = (exo == "with").astype(float)
    t_h = d["start_min"].to_numpy(float) / 60.0
    cell = np.array([f"{a}|{b}" for a, b in zip(act, exo)])
    pop = ctx if ctx is not None else {r: np.zeros(len(s)) for r, _ in RATINGS}
    if sc_prop is not None:
        pr = {r: personal_r(sc_prop[:, j], Y[r], s, cell) for j, (r, _) in enumerate(RATINGS)}
        # Fig. 8 / Table 5: models vs references that know the participant's own ratings (no task-context comparator;
        # the trend and exoskeleton references add the participant's personal term to the population task means)
        CEIL, rows = {}, []
        for r, name in RATINGS:
            base = [lab for _, lab, _, _ in BASE if lab in PW[r]]
            best = max(base, key=lambda lab: PW[r][lab].mean()) if base else None
            items = ([("baseline", f"Best physiological baseline: {best}", PW[r][best], "model")] if best else [])
            items += [("proposed", "TEEM (proposed)", PW[r][PROPOSED], "model")]
            for kind, lab in (("rate", "Participant's own session trend"), ("exo", "Participant's own exoskeleton response"),
                              ("cell", "Participant's own block means (ceiling)")):
                items.append((kind, lab, pp_auroc(Y[r], H.oracle(Y[r], s, cell, pop[r], t_h, ex, kind), s), "oracle"))
            CEIL[r] = items
        figure8(CEIL, out)
        for k in range(len(CEIL["VAS"])):
            key, lab, _, kind = CEIL["VAS"][k]
            row = {"Model or reference": "Best physiological baseline" if key == "baseline" else lab,
                   "Type": "model" if kind == "model" else "reference (uses the participant's own ratings)"}
            for r, _ in RATINGS:
                _, lab_r, v, _ = CEIL[r][k]
                row[f"{r} AUROC [95% CI]"] = ci_txt(v) + ((lambda x: f" {x}" if x.startswith("(") else f" ({x})")(lab_r.split(': ', 1)[1])
                                                          if key == "baseline" else "")
            rows.append(row)
        T5 = pd.DataFrame(rows)
        T5.to_csv(out / "FigureS4_data.csv", index=False)
        note5 = ("References are not models: each uses the held-out participant's own ratings to show what knowing that "
                 "personal term is worth. Session trend = slope of the participant's ratings over the session; exoskeleton "
                 "response = their with-minus-without difference; both are estimated from the participant's other task "
                 "blocks (leave one block out) and added to a linear task-context model fitted on the other participants "
                 "(the exoskeleton blocks fill one half of the session, so the two overlap). Block means = mean of the "
                 "participant's other ratings in the same activity x exoskeleton block (leave one trial out). "
                 f"TEEM scores correlate r = {pr['VAS']:.2f} (mental) / {pr['Borg']:.2f} (physical) with each "
                 "participant's personal task difficulty (Table S6).")
        md.append("## Fig. S4 data (reference levels)\n\n" + md_table(T5) + "\n\n" + note5 + "\n")
        slides.append(("Fig. S4. TEEM performance relative to participant-specific reference levels: remaining "
                       "scope for personalization", "image", (out / "FigureS4_reference_levels.png",
                                                               "Mean AUROC with 95% CI; open markers are references "
                                                               "that use the participant's own ratings, not models.")))

    # ---------------------------------------------------------------- Table S6 personal difficulty: TEEM vs its variants
    # Within an activity x exoskeleton cell the activity and exoskeleton inputs are identical for every participant, so a
    # score can follow a participant's personal deviation only through the signals (or elapsed time and repetition).
    rows = []
    for v, lab in (("context_only", "Task context only (no EEG, no EMG)"), ("signals_only", "Signals only (no task context)"),
                   ("no_eeg", "Remove EEG (EMG + context)"), ("no_emg", "Remove EMG (EEG + context)")):
        sd = seeds_of(folds, v)
        if not sd:
            continue
        sv, _ = ensemble(folds, v, n, sd)
        sp, _ = ensemble(folds, "proposed", n, [x for x in sd if x in seeds_of(folds, "proposed")])
        if sv is None or sp is None:
            continue
        row = {"Variant": lab}
        for j, (r, _) in enumerate(RATINGS):
            a, b = personal_r_pp(sp[:, j], Y[r], s, cell), personal_r_pp(sv[:, j], Y[r], s, cell)
            dm, lo, hi, p, k, m_ = paired(a, b)
            row[f"{r} r TEEM"] = f"{a.mean():.2f}"
            row[f"{r} r variant"] = f"{b.mean():.2f}"
            row[f"{r} Δ [95% CI]"] = f"{dm:+.2f} [{lo:+.2f}, {hi:+.2f}]"
            row[f"{r} p"] = fp(p)
            row[f"{r} participants higher"] = f"{k}/{m_}"
        rows.append(row)
    if rows:
        TS9 = pd.DataFrame(rows)
        TS9.to_csv(out / "TableS6_personal_difficulty_variants.csv", index=False)
        md.append("## Table S6 (personal task difficulty: TEEM vs its variants)\n\n" + md_table(TS9) + "\n\n"
                  "Personal-difficulty r = within-participant correlation between the predicted and the actual deviation of the "
                  "participant's rating from the other participants in each activity x exoskeleton cell. Seed-matched: TEEM averaged over the "
                  "variant's seeds. Δ = TEEM − variant, paired by participant, 95% CI by bootstrap; p = Wilcoxon "
                  "signed-rank, unadjusted. Within an activity x exoskeleton cell the activity and exoskeleton inputs are "
                  "the same for every participant.\n")

    # ---------------------------------------------------------------- Extra: ratings with vs without the exoskeleton
    # Descriptive: the exoskeleton condition formed one half of each session (order randomized across participants), so
    # the raw difference combines assistance and session order; the order-balanced row averages the two order groups.
    first_with = {}
    for p in np.unique(s):
        i = s == p
        tw, tn = t_h[i & (ex == 1)], t_h[i & (ex == 0)]
        if len(tw) and len(tn):
            first_with[p] = bool(np.mean(tw) < np.mean(tn))
    rows = []
    for r, name in RATINGS:
        dd = pd.DataFrame({"s": s, "a": act, "x": ex, "y": Y[r]})
        g = dd.groupby(["s", "a", "x"])["y"].mean().unstack("x")
        g = g.dropna()
        g["d"] = g[1.0] - g[0.0]
        per_act = {a: g.xs(a, level="a")["d"] for a in acts if a in g.index.get_level_values("a")}
        ps = {a: wil(v) for a, v in per_act.items()}
        padj = dict(zip(per_act, holm(list(ps.values())))) if ps else {}
        for a, v in per_act.items():
            lo, hi = boot(v.to_numpy())
            rows.append({"Outcome": name, "Activity": ACT_NAME.get(a, a), "Participants": len(v),
                         "Δ with − without (SD) [95% CI]": f"{v.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]",
                         "Lower with exoskeleton": f"{int((v < 0).sum())}/{len(v)}", "p (Holm)": fp(padj[a])})
        allp = g.groupby(level="s")["d"].mean()
        lo, hi = boot(allp.to_numpy())
        rows.append({"Outcome": name, "Activity": "All activities", "Participants": len(allp),
                     "Δ with − without (SD) [95% CI]": f"{allp.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]",
                     "Lower with exoskeleton": f"{int((allp < 0).sum())}/{len(allp)}", "p (Holm)": fp(wil(allp))})
        grp = pd.Series({p: first_with.get(p) for p in allp.index}).dropna()
        if grp.nunique() == 2:
            mA, mB = allp[grp[grp].index].mean(), allp[grp[~grp].index].mean()
            rows.append({"Outcome": name, "Activity": "All activities, order-balanced",
                         "Participants": f"{int(grp.sum())} with first / {int((~grp).sum())} without first",
                         "Δ with − without (SD) [95% CI]": f"{(mA + mB) / 2:+.2f}",
                         "Lower with exoskeleton": "", "p (Holm)": ""})
    if rows:
        TS10 = pd.DataFrame(rows)
        TS10.to_csv(out / "Extra_exoskeleton_ratings.csv", index=False)
        md.append("## Extra, not in the paper (ratings with vs without the exoskeleton, descriptive)\n\n" + md_table(TS10) + "\n\n"
                  "Per participant and activity, mean within-participant z-scored rating with minus without the "
                  "exoskeleton; mean across participants with bootstrap 95% CI; p = Wilcoxon signed-rank, Holm-adjusted "
                  "across activities within each outcome (the All-activities row is unadjusted). The exoskeleton condition "
                  "formed one half of each session, so these differences combine assistance with session order; the "
                  "order-balanced value averages the participants who started with and without the exoskeleton.\n")

    rep_f = fin / "data_report_final.md"
    if rep_f.exists():
        line = [x for x in rep_f.read_text(encoding="utf-8").splitlines() if x.startswith("EMG sensors recorded")]
        if line:
            md.insert(1, "Data note: " + line[0] + "\n")
    (out / "paper_results.md").write_text("\n".join(md), encoding="utf-8")
    print(f"written {out / 'paper_results.md'}")
    build_pptx(out, slides)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
