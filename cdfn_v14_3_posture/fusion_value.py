"""Stage 8: where EEG-EMG fusion and the network add to the task record (no training).

Reads the same saved held-out scores as context_value. All analyses were defined on Dec 17, 2026, after the
context_value results had been seen, and are reported as exploratory. Metric, pairs, bootstrap and tests as in
context_value.

  F1  Fused signals vs single signals on the same inputs (no task record): signals-only TEEM vs EEG-only,
      EMG-only, early-fusion, late-fusion and the three published EEG-EMG models (Holm over the comparators).
  F2  Information beyond the task record: each rating minus the out-of-fold linear task-context prediction, ranked
      by each model (0.5 = no information beyond the record).
  F3  Personal task difficulty: correlation between a participant's predicted and actual deviation from the other
      participants in each activity x exoskeleton cell.
  F4  Task record + fused-signal score: z(linear context) + z(signals-only TEEM) vs the linear context model.
  F5  Without a logged task record: activity recognised from the signals, alone and with the signals.
  F6  Clearly different pairs (>= 1.5 SD).
  F7  EEG-EMG complementarity with ties handled (better than both arms / tied / worse).

Outputs (--out-dir): fusion_value.md and fusion_value_F1.csv ... fusion_value_F7.csv
Run:  python -m cdfn_v14_3_posture.fusion_value --final-dir final_v2 --channel-dir channel_fusion --out-dir fusion_value
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .make_paper_results import (GAP, GAP_BIG, MIN_PAIRS, RATINGS, boot, ensemble, fp, holm, md_table,
                                 personal_r_pp, seeds_of, wil, zw)

PAIR_TYPES = [("all", "All pairs"),
              ("diff_act", "Different activities"),
              ("same_block", "Same activity, same exoskeleton condition"),
              ("cross_exo", "Same activity, different exoskeleton condition"),
              ("cross_exo_rep", "  same repetition number")]


def conc(y, sc, s, keep_fn=None, gap=GAP, sd=None, min_pairs=MIN_PAIRS):
    thr = gap * (np.std(y) if sd is None else sd)
    out = {}
    for p in np.unique(s):
        i = np.where(s == p)[0]
        a, b = np.nonzero(y[i][:, None] - y[i][None, :] >= thr)
        a, b = i[a], i[b]
        if keep_fn is not None:
            k = keep_fn(a, b)
            a, b = a[k], b[k]
        if len(a) >= min_pairs:
            out[p] = float(np.mean((sc[a] > sc[b]) + 0.5 * (sc[a] == sc[b])))
    return pd.Series(out, dtype=float)


def cell_txt(v):
    if len(v) == 0:
        return "N/A"
    lo, hi = boot(v)
    return f"{v.mean():.3f} [{lo:.3f}, {hi:.3f}]"


def diff_row(a, b):
    k = a.index.intersection(b.index)
    d = (a[k] - b[k]).to_numpy()
    if len(d) < 3:
        return None
    lo, hi = boot(d)
    return d.mean(), lo, hi, wil(d), int((d > 0).sum()), len(d)


def fmt_diff(r):
    if r is None:
        return "N/A", "", ""
    m, lo, hi, p, nb, nn = r
    return f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]", fp(p), f"{nb}/{nn}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser("fusion_value")
    ap.add_argument("--final-dir", default="./final_v2")
    ap.add_argument("--channel-dir", default="./channel_fusion")
    ap.add_argument("--out-dir", default="./fusion_value")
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
    keep = {"all": None,
            "diff_act": lambda a, b: act[a] != act[b],
            "same_block": lambda a, b: block[a] == block[b],
            "cross_exo": lambda a, b: (act[a] == act[b]) & (exo[a] != exo[b]),
            "cross_exo_rep": lambda a, b: (act[a] == act[b]) & (exo[a] != exo[b]) & (rep[a] == rep[b])}

    def col(frame, key):
        if f"score__{key}__VAS" in frame:
            return np.c_[frame[f"score__{key}__VAS"].to_numpy(float), frame[f"score__{key}__Borg"].to_numpy(float)]
        return None

    common = sorted(set(seeds_of(folds, "context_only")) & set(seeds_of(folds, "proposed")))
    M, LAB = {}, {}

    def add(k, lab, sc2):
        if sc2 is not None:
            M[k], LAB[k] = sc2, lab

    add("ctx_lin", "Linear task-context model (logged record)", col(F, "ctx_logged"))
    add("ctx_auto", "Linear task-context model, activity recognized from EEG/EMG", col(d, "ctx_auto"))
    add("fusion_auto", "Linear fusion: signals + recognized context", col(d, "fusion_auto"))
    for v, lab in [("context_only", "Context-only network (A)"), ("no_emg", "EEG + context (B)"),
                   ("no_eeg", "EMG + context (C)"), ("no_cross", "Concatenation (D)"),
                   ("signals_only", "Fused signals only, TEEM without task record")]:
        sd_v = [x for x in seeds_of(folds, v) if x in common] or seeds_of(folds, v)
        add(v, lab, ensemble(folds, v, n, sd_v)[0])
    add("full5", "TEEM, same 5 seeds (E)", ensemble(folds, "proposed", n, common)[0] if common else None)
    add("full10", "TEEM, all seeds", ensemble(folds, "proposed", n)[0])
    for k, lab in [("mlp_eeg", "EEG only (MLP)"), ("mlp_emg", "EMG only (MLP)"), ("mlp_early", "Early fusion (MLP)"),
                   ("mlp_late", "Late fusion (MLP)"), ("tryon_cnn", "Tryon and Trejos 2021"),
                   ("frfnet", "FRFNet (Cao et al. 2026)"), ("mehmood_dt", "Mehmood et al. 2023")]:
        add(k, lab, col(F, k))
    if "ctx_lin" in M and "signals_only" in M:
        add("add_lin", "Linear task context + fused-signal score",
            np.c_[[zw(M["ctx_lin"][:, j], s) + zw(M["signals_only"][:, j], s) for j in range(2)]].T)
    md = ["# Where EEG–EMG fusion and the network add to the task record (exploratory, no training)\n",
          f"Matched seeds: {common}. " + "; ".join(f"{k} = {LAB[k]}" for k in M) + ".\n"]

    # ---------------------------------------------------------------- F1 fused signals vs single signals
    rows = []
    comps = [k for k in ("mlp_eeg", "mlp_emg", "mlp_early", "mlp_late", "tryon_cnn", "frfnet", "mehmood_dt") if k in M]
    if "signals_only" in M and comps:
        for j, (r, rname) in enumerate(RATINGS):
            vs = conc(Y[r], M["signals_only"][:, j], s)
            res = [diff_row(vs, conc(Y[r], M[k][:, j], s)) for k in comps]
            ph = holm([x[3] for x in res])
            for k, x, p_ in zip(comps, res, ph):
                dtxt, ptxt, btxt = fmt_diff(x)
                rows.append({"Outcome": rname, "Comparator (signals only, same inputs)": LAB[k],
                             "Fused signals (TEEM)": cell_txt(vs), "Comparator": cell_txt(conc(Y[r], M[k][:, j], s)),
                             "Δ [95% CI]": dtxt, "p": ptxt, "p (Holm)": fp(p_), "Participants better": btxt})
    T_F1 = pd.DataFrame(rows)
    md += ["## F1. Fused signals vs single-signal and published fusion models (no task record in either)\n",
           md_table(T_F1) if len(T_F1) else "N/A", ""]

    # ---------------------------------------------------------------- F2 information beyond the task record
    rows = []
    if "ctx_lin" in M:
        show = [k for k in ("context_only", "no_emg", "no_eeg", "no_cross", "signals_only", "full5", "full10",
                            "fusion_auto", "add_lin") if k in M]
        for j, (r, rname) in enumerate(RATINGS):
            resid = Y[r] - M["ctx_lin"][:, j]
            for k in show:
                v = conc(resid, M[k][:, j], s)
                lo, hi = boot(v)
                rows.append({"Outcome": rname, "Model": LAB[k], "Concordance on the part the record cannot explain":
                             f"{v.mean():.3f} [{lo:.3f}, {hi:.3f}]", "p vs 0.5": fp(wil(v.to_numpy() - 0.5)),
                             "Participants > 0.5": f"{int((v > 0.5).sum())}/{len(v)}"})
            for a_, b_ in [("full5", "context_only"), ("signals_only", "no_emg"), ("signals_only", "no_eeg"),
                           ("full5", "no_emg"), ("full5", "no_eeg")]:
                if a_ in M and b_ in M:
                    x = diff_row(conc(resid, M[a_][:, j], s), conc(resid, M[b_][:, j], s))
                    dtxt, ptxt, btxt = fmt_diff(x)
                    rows.append({"Outcome": rname, "Model": f"Δ {LAB[a_]} − {LAB[b_]}",
                                 "Concordance on the part the record cannot explain": dtxt, "p vs 0.5": ptxt,
                                 "Participants > 0.5": btxt})
    T_F2 = pd.DataFrame(rows)
    md += ["## F2. Ranking what the task record cannot explain (rating − linear task-context prediction)\n",
           md_table(T_F2) if len(T_F2) else "N/A",
           "\nThe linear task-context prediction is out of fold (fitted on the other 25 participants); 0.5 = no "
           "information beyond the record. Rows starting with Δ are paired differences (column 3 = Δ [95% CI], column "
           "4 = p, column 5 = participants better).", ""]

    # ---------------------------------------------------------------- F3 personal task difficulty
    rows = []
    cell = block
    show = [k for k in ("ctx_lin", "context_only", "no_emg", "no_eeg", "no_cross", "signals_only", "full5", "full10",
                        "add_lin") if k in M]
    for j, (r, rname) in enumerate(RATINGS):
        R = {k: personal_r_pp(M[k][:, j], Y[r], s, cell) for k in show}
        for k in show:
            v = R[k]
            lo, hi = boot(v)
            row = {"Outcome": rname, "Model": LAB[k], "Personal difficulty r [95% CI]": f"{v.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]"}
            for ref in ("ctx_lin", "context_only"):
                if ref in R and k != ref:
                    dtxt, ptxt, btxt = fmt_diff(diff_row(v, R[ref]))
                    row[f"Δ vs {LAB[ref]}"] = f"{dtxt}, p {ptxt} ({btxt})"
                else:
                    row[f"Δ vs {LAB[ref]}"] = ""
            rows.append(row)
    T_F3 = pd.DataFrame(rows)
    md += ["## F3. Personal task difficulty (what the record cannot know: the same cell for everyone)\n",
           md_table(T_F3), ""]

    # ---------------------------------------------------------------- F4 adding the fused-signal score to the record
    rows = []
    if "add_lin" in M:
        for j, (r, rname) in enumerate(RATINGS):
            sd = float(np.std(Y[r]))
            for pt, plab in PAIR_TYPES:
                va = conc(Y[r], M["add_lin"][:, j], s, keep[pt], sd=sd)
                vb = conc(Y[r], M["ctx_lin"][:, j], s, keep[pt], sd=sd)
                dtxt, ptxt, btxt = fmt_diff(diff_row(va, vb))
                rows.append({"Outcome": rname, "Pairs": plab, "Record + fused signals": cell_txt(va),
                             "Record only": cell_txt(vb), "Δ [95% CI]": dtxt, "p": ptxt, "Participants better": btxt})
    T_F4 = pd.DataFrame(rows)
    md += ["## F4. Adding the fused-signal score to the linear task record\n", md_table(T_F4) if len(T_F4) else "N/A", ""]

    # ---------------------------------------------------------------- F5 without a logged task record
    rows = []
    for j, (r, rname) in enumerate(RATINGS):
        base = conc(Y[r], M["ctx_lin"][:, j], s) if "ctx_lin" in M else None
        for k in ("ctx_auto", "fusion_auto", "signals_only", "ctx_lin"):
            if k not in M:
                continue
            v = conc(Y[r], M[k][:, j], s)
            dtxt, ptxt, btxt = fmt_diff(diff_row(v, base)) if (base is not None and k != "ctx_lin") else ("", "", "")
            rows.append({"Outcome": rname, "Model": LAB[k], "Concordance": cell_txt(v),
                         "Δ vs logged record [95% CI]": dtxt, "p": ptxt, "Participants better": btxt})
    T_F5 = pd.DataFrame(rows)
    md += ["## F5. Without a logged task record (activity recognized from the signals)\n",
           md_table(T_F5) if len(T_F5) else "N/A", ""]

    # ---------------------------------------------------------------- F6 clearly different pairs
    rows = []
    show = [k for k in ("ctx_lin", "context_only", "no_emg", "no_eeg", "no_cross", "signals_only", "full5", "full10",
                        "add_lin") if k in M]
    for j, (r, rname) in enumerate(RATINGS):
        R = {k: conc(Y[r], M[k][:, j], s, gap=GAP_BIG) for k in show}
        for k in show:
            row = {"Outcome": rname, "Model": LAB[k], "Concordance (>= 1.5 SD)": cell_txt(R[k])}
            for ref in ("ctx_lin", "context_only"):
                if ref in R and k != ref:
                    dtxt, ptxt, btxt = fmt_diff(diff_row(R[k], R[ref]))
                    row[f"Δ vs {LAB[ref]}"] = f"{dtxt}, p {ptxt}"
                else:
                    row[f"Δ vs {LAB[ref]}"] = ""
            rows.append(row)
    T_F6 = pd.DataFrame(rows)
    md += ["## F6. Clearly different pairs (ratings >= 1.5 SD apart)\n", md_table(T_F6), ""]

    # ---------------------------------------------------------------- F7 complementarity, ties handled
    rows = []
    if all(k in M for k in ("full5", "no_emg", "no_eeg")):
        for j, (r, rname) in enumerate(RATINGS):
            sd = float(np.std(Y[r]))
            e_, m_ = M["no_emg"][:, j], M["no_eeg"][:, j]
            for pt, plab in PAIR_TYPES:
                vf = conc(Y[r], M["full5"][:, j], s, keep[pt], sd=sd)
                ve = conc(Y[r], e_, s, keep[pt], sd=sd)
                vm = conc(Y[r], m_, s, keep[pt], sd=sd)
                kk = vf.index.intersection(ve.index).intersection(vm.index)
                best = np.maximum(ve[kk], vm[kk])
                row = {"Outcome": rname, "Pairs": plab,
                       "E better than both arms / tied / worse":
                           f"{int((vf[kk] > best + 1e-12).sum())} / {int((np.abs(vf[kk] - best) <= 1e-12).sum())} / "
                           f"{int((vf[kk] < best - 1e-12).sum())}"}
                thr = GAP * sd
                for mk, mlab in (("full5", "TEEM (E)"), ("no_cross", "Concatenation (D)")):
                    if mk not in M:
                        continue
                    f_ = M[mk][:, j]
                    val, cnt = {}, 0
                    for p in np.unique(s):
                        i = np.where(s == p)[0]
                        a, b = np.nonzero(Y[r][i][:, None] - Y[r][i][None, :] >= thr)
                        a, b = i[a], i[b]
                        if keep[pt] is not None:
                            k2 = keep[pt](a, b)
                            a, b = a[k2], b[k2]
                        de, dm = np.sign(e_[a] - e_[b]), np.sign(m_[a] - m_[b])
                        dis = (de != 0) & (dm != 0) & (de != dm)
                        if dis.sum() >= MIN_PAIRS:
                            val[p] = float(np.mean((f_[a][dis] > f_[b][dis]) + 0.5 * (f_[a][dis] == f_[b][dis])))
                            cnt += int(dis.sum())
                    v = pd.Series(val, dtype=float)
                    row[f"{mlab} on disagreements"] = (f"{cell_txt(v)} p {fp(wil(v.to_numpy() - 0.5))} "
                                                       f"({cnt} pairs, {len(v)} participants)") if len(v) >= 3 else "N/A"
                rows.append(row)
    T_F7 = pd.DataFrame(rows)
    md += ["## F7. EEG–EMG complementarity, ties handled\n", md_table(T_F7) if len(T_F7) else "N/A", "",
           "Concordance = share of correctly ordered pairs (pairs >= 0.6 SD apart unless stated; score ties 1/2), "
           "per participant, mean over participants with >= 3 pairs; brackets = participant bootstrap 95% CI; "
           "p = two-sided Wilcoxon signed-rank across participants, unadjusted unless stated. Exploratory: defined "
           "after context_value v1/v2 had been seen."]
    for name, T in [("F1", T_F1), ("F2", T_F2), ("F3", T_F3), ("F4", T_F4), ("F5", T_F5), ("F6", T_F6), ("F7", T_F7)]:
        if len(T):
            T.to_csv(out / f"fusion_value_{name}.csv", index=False)
    (out / "fusion_value.md").write_text("\n".join(md), encoding="utf-8")
    print("written", out / "fusion_value.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
