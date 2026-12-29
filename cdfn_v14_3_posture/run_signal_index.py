"""Fatigue-marker index and earlier cross-modal networks (not a pipeline stage).

Stage 5 uses prepare (targets, cells, context and pipeline_v7 features), pairs, marker_scores and marker_inputs:
the fatigue markers that TEEM's marker path re-selects inside every training fold (per-participant Spearman
within participant x activity x exoskeleton, Wilcoxon across the training participants, top k).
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
from scipy import stats

from . import run_signal_indicators as SI

log = logging.getLogger("run_signal_index")
RATINGS = SI.RATINGS
VARIANTS = {
    "xfn": dict(emg=True, eeg=True, cross=True, marker=True),
    "xfn_concat": dict(emg=True, eeg=True, cross=False, marker=True),
    "xfn_emg": dict(emg=True, eeg=False, cross=False, marker=True),
    "xfn_eeg": dict(emg=False, eeg=True, cross=False, marker=True),
    "xfn_nomarker": dict(emg=True, eeg=True, cross=True, marker=False),
    "xfnc": dict(emg=True, eeg=True, cross=True, marker=True, ctx=True, film=True),
    "xfnc_nofilm": dict(emg=True, eeg=True, cross=True, marker=True, ctx=True, film=False),
    "ctx_net": dict(emg=False, eeg=False, cross=False, marker=False, ctx=True, film=False),
}
CTX_VARIANTS = [v for v, c in VARIANTS.items() if c.get("ctx")]
LABEL = {"xfn": "XFN: cross-modal network (full)", "xfn_concat": "XFN without cross-modal attention",
         "xfn_emg": "XFN, EMG only", "xfn_eeg": "XFN, EEG only", "xfn_nomarker": "XFN without marker path",
         "marker": "Marker index (EEG+EMG)", "marker_emg": "Marker index, EMG only",
         "marker_eeg": "Marker index, EEG only",
         "xfnc": "XFN-C: signals + task context (logged)", "xfnc@rec": "XFN-C, context recognised by the network",
         "xfnc@none": "XFN-C, no context", "xfnc_nofilm": "XFN-C without task-aware FiLM (logged)",
         "xfnc_nofilm@rec": "XFN-C without FiLM, context recognised", "xfnc_nofilm@none": "XFN-C without FiLM, no context",
         "ctx_net": "Same network, task context only (logged)"}
CFG = dict(d=32, heads=2, dropout=0.2, lr=2e-3, wd=1e-2, steps=600, patience=80, val_workers=5, batch_workers=6, w_work=0.5,
           w_act=0.3, moddrop=0.2)


# ================================================================== data
def prepare(channel_dir: Path, v7_dir: Path):
    D = SI.load(channel_dir, v7_dir)
    FT = SI.features(D)
    s = D["s"]
    n = len(s)
    # per-part tensors, within-participant z per channel x feature (over trials and parts), NaN -> 0 with mask
    def zparts(A):
        A = A.copy()
        for p in np.unique(s):
            i = s == p
            mu = np.nanmean(A[i], (0, 1))
            sd = np.nanstd(A[i], (0, 1))
            A[i] = (A[i] - mu) / np.where(sd > 1e-12, sd, 1.0)
        m = np.isfinite(A).all(-1)                                     # [n, 5, C]
        return np.nan_to_num(A).astype(np.float32), m
    EMG, mE = zparts(D["emg"])
    EEG, mG = zparts(D["eeg"])
    acts = sorted(np.unique(D["act"]))
    D.update(EMGt=EMG, EEGt=EEG, mEMG=mE, mEEG=mG, a_idx=np.array([acts.index(x) for x in D["act"]]), acts=acts,
             FT=FT, n=n)
    return D


# ================================================================== A lifting EEG check
def eeg_check(D):
    eeg, emg, act, s = D["eeg"], D["emg"], D["act"], D["s"]
    logb = eeg[:, :, :, :5]                                            # log band power [n, 5, 14, 5]
    x = np.arange(5) - 2.0
    band = np.nanmean(logb, 2)                                         # [n, 5 parts, 5 bands]
    sl = np.nansum((band - np.nanmean(band, 1, keepdims=True)) * x[None, :, None], 1) / 10.0    # [n, 5 bands]
    same = (np.all(sl > 0, 1) | np.all(sl < 0, 1)).astype(float)
    same[~np.isfinite(sl).all(1)] = np.nan
    broad = np.nanmean(band, 2)                                        # broadband EEG per part [n, 5]
    amp = np.nanmean(emg[:, :, 0:2, 0], 2)                             # lumbar log amplitude per part [n, 5]
    coup = np.array([stats.spearmanr(broad[i], amp[i])[0] if np.isfinite(broad[i]).all() and np.std(amp[i]) > 0
                     else np.nan for i in range(len(s))])
    rows = []
    for a in sorted(np.unique(act)):
        k = act == a
        wc = pd.Series(coup[k]).groupby(s[k]).mean().dropna()
        rows.append(dict(activity=a, trials=int(k.sum()), all_bands_same_direction=np.nanmean(same[k]),
                         broadband_slope=np.nanmean(np.nanmean(sl[k], 1)),
                         EEG_EMG_within_trial_coupling=wc.mean(), workers_positive=int((wc > 0).sum()),
                         p_coupling=SI.wil(wc.to_numpy())))
    t = pd.DataFrame(rows)
    # robustness of the EEG markers without lifting
    XG, nG = D["FT"]["level_group"]
    keep = act != "lifting"
    rob = []
    for r in RATINGS:
        full = SI.screen(XG, nG, D["Y"][r], s, D["cellR"])
        nol = SI.screen(XG[keep], nG, D["Y"][r][keep], s[keep], D["cellR"][keep])
        for j in full.sort_values("p").index[:10]:
            rob.append(dict(rating=r, modality=full.loc[j, "modality"], site=full.loc[j, "site"],
                            feature=full.loc[j, "feature"], r_all=full.loc[j, "mean_r"], q_all=full.loc[j, "q"],
                            r_without_lifting=nol.loc[j, "mean_r"], q_without_lifting=nol.loc[j, "q"]))
    return t, pd.DataFrame(rob)


# ================================================================== B marker index
def per_worker_r(F, y, s, cell):
    """[participants, features] per-participant Spearman of within-cell deviations (cells without rating change dropped)."""
    yr = SI.demean(y, cell)
    sd = pd.Series(y).groupby(cell).transform("std").to_numpy()
    yr[~(sd > 1e-9)] = np.nan
    Xr = np.column_stack([SI.demean(F[:, j], cell) for j in range(F.shape[1])])
    W = np.unique(s)
    R = np.full((len(W), F.shape[1]), np.nan)
    for a, p in enumerate(W):
        i = (s == p) & np.isfinite(yr)
        if i.sum() < 6:
            continue
        ry = stats.rankdata(yr[i])
        for j in range(F.shape[1]):
            x = Xr[i, j]
            ok = np.isfinite(x)
            if ok.sum() >= 6 and np.std(x[ok]) > 1e-12:
                R[a, j] = np.corrcoef(stats.rankdata(x[ok]), stats.rankdata(ry[ok]))[0, 1]
    return W, R


def select(R, rows, k, allowed):
    """Markers chosen on the training participants (rows): Wilcoxon of Fisher-z r, p < 0.05, top k by p; sign of mean r."""
    out = []
    for j in np.where(allowed)[0]:
        v = R[rows, j]
        v = v[np.isfinite(v)]
        if len(v) >= 8:
            out.append((SI.wil(np.arctanh(np.clip(v, -.999, .999))), j, np.sign(v.mean())))
    out = sorted(out)
    sel = [(j, sg) for p, j, sg in out if p < 0.05][:k]
    return sel or [(j, sg) for p, j, sg in out[:1]]


def marker_scores(D, k):
    """Leave-one-participant-out marker indices. Returns scores and the selection log."""
    XG, nG = D["FT"]["level_group"]
    Xz = SI._impute(XG)
    s = D["s"]
    emg = np.array([n[0] == "EMG" for n in nG])
    sc, picks = {}, []
    Rm = {r: per_worker_r(XG, D["Y"][r], s, D["cellR"]) for r in RATINGS}
    W = Rm["VAS"][0]
    sel_store = {}
    for r in RATINGS:
        _, R = Rm[r]
        for nm, allowed in (("marker", np.ones(len(nG), bool)), ("marker_emg", emg), ("marker_eeg", ~emg)):
            out = np.zeros(len(s))
            for a, p in enumerate(W):
                rows = np.arange(len(W)) != a
                sel = select(R, rows, k, allowed)
                te = s == p
                out[te] = np.mean([sg * Xz[te, j] for j, sg in sel], 0)
                sel_store[(r, nm, p)] = sel
                if nm == "marker":
                    picks += [dict(rating=r, worker=p, site=nG[j][1], feature=nG[j][2], modality=nG[j][0],
                                   sign=int(sg)) for j, sg in sel]
            sc[(r, nm)] = out
    # fatigue type: brain markers for VAS minus muscle markers for Borg
    sc[("type", "marker")] = SI.zw(sc[("VAS", "marker_eeg")], s) - SI.zw(sc[("Borg", "marker_emg")], s)
    return sc, pd.DataFrame(picks), sel_store


# ================================================================== C network
def _torch():
    import torch
    return torch


def build_net(dims, n_act, n_mark, cfg, var):
    torch = _torch()
    nn = torch.nn
    d, h, dr = cfg["d"], cfg["heads"], cfg["dropout"]

    class Modality(nn.Module):
        def __init__(self, C, F):
            super().__init__()
            self.proj = nn.Sequential(nn.Linear(F, d), nn.GELU(), nn.Dropout(dr), nn.Linear(d, d))
            self.chan = nn.Parameter(torch.randn(C, d) * 0.1)
            self.tconv = nn.Conv1d(d, d, 3, padding=1, groups=d)
            self.mix = nn.Linear(2 * d, d)
            self.att = nn.MultiheadAttention(d, h, dropout=dr, batch_first=True)
            self.n1 = nn.LayerNorm(d)
            self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dr), nn.Linear(2 * d, d))
            self.n2 = nn.LayerNorm(d)

        def forward(self, x, m):                                       # x [B, 5, C, F], m [B, 5, C]
            B, P, C, _ = x.shape
            t = self.proj(x) + self.chan                               # [B, 5, C, d]
            t = t * m[..., None]
            t = t.permute(0, 2, 3, 1).reshape(B * C, d, P)             # temporal conv over parts per channel
            t = t + self.tconv(t)
            t = t.reshape(B, C, d, P)
            w = m.permute(0, 2, 1)[:, :, None, :].float()              # [B, C, 1, 5]
            lvl = (t * w).sum(-1) / w.sum(-1).clamp(min=1)
            chg = t[..., -1] - t[..., 0]                               # end - start (within-trial dynamics)
            tok = self.mix(torch.cat([lvl, chg], -1))                  # [B, C, d]
            cm = m.any(1)                                              # channel present
            safe = cm | ~cm.any(1, keepdim=True)                       # trial without this modality: no all-masked rows
            tok = tok * cm[..., None]
            a, _ = self.att(tok, tok, tok, key_padding_mask=~safe)
            tok = self.n1(tok + a)
            tok = self.n2(tok + self.ff(tok))
            return tok, cm

    class Pool(nn.Module):
        def __init__(self):
            super().__init__()
            self.q = nn.Linear(d, 1)

        def forward(self, tok, cm):
            a = self.q(tok).squeeze(-1).masked_fill(~cm, -1e4)
            return (torch.softmax(a, -1)[..., None] * tok).sum(1)

    class XFN(nn.Module):
        """Signal encoders -> (task-aware FiLM) -> two-way cross-modal attention -> fusion; optional task context.
        Context vector = [activity (7), exoskeleton, time in session, flag recognised, flag missing]. The activity
        head reads the signals BEFORE any context enters, so the network can recognise the task itself."""

        def __init__(self):
            super().__init__()
            self.use_e, self.use_g, self.cross = var["emg"], var["eeg"], var["cross"]
            self.mark = var["marker"] and n_mark > 0
            self.ctx, self.film = var.get("ctx", False), var.get("film", False)
            n_sig = self.use_e + self.use_g
            if self.use_e:
                self.me, self.pe, self.pe0 = Modality(*dims["emg"]), Pool(), Pool()
            if self.use_g:
                self.mg, self.pg, self.pg0 = Modality(*dims["eeg"]), Pool(), Pool()
            if self.cross:
                self.xa_eg = nn.MultiheadAttention(d, h, dropout=dr, batch_first=True)   # EEG queries muscles
                self.xa_ge = nn.MultiheadAttention(d, h, dropout=dr, batch_first=True)   # muscles query EEG
                self.ng, self.ne = nn.LayerNorm(d), nn.LayerNorm(d)
            nc = n_act + 4
            if self.ctx:
                self.cenc = nn.Sequential(nn.Linear(nc, d), nn.GELU(), nn.Linear(d, d))
                self.clin = nn.Linear(nc, 3)                                 # linear task baseline (context path)
                if self.film:
                    if self.use_e:
                        self.fe = nn.Linear(d, 2 * d)
                        nn.init.zeros_(self.fe.weight); nn.init.zeros_(self.fe.bias)
                    if self.use_g:
                        self.fg = nn.Linear(d, 2 * d)
                        nn.init.zeros_(self.fg.weight); nn.init.zeros_(self.fg.bias)
            k = d * (n_sig + (1 if self.cross else 0) + (1 if self.ctx else 0)) + (n_mark if self.mark else 0)
            self.body = nn.Sequential(nn.Linear(max(k, 1), 2 * d), nn.GELU(), nn.Dropout(dr), nn.Linear(2 * d, d), nn.GELU())
            self.head = nn.Linear(d, 3)                                     # VAS, Borg, work
            self.act = nn.Linear(d * n_sig, n_act) if n_sig else None
            self.n_act = n_act

        def forward(self, xe, me, xg, mg, mk, drop_e=None, drop_g=None, cin=None, mode=None):
            B = xe.shape[0]
            parts, raw = [], []
            if self.use_e:
                te, ce = self.me(xe, me)
                he0 = self.pe0(te, ce)
                raw.append(he0 if drop_e is None else he0 * (~drop_e)[:, None])
            if self.use_g:
                tg, cg = self.mg(xg, mg)
                hg0 = self.pg0(tg, cg)
                raw.append(hg0 if drop_g is None else hg0 * (~drop_g)[:, None])
            logit = self.act(torch.cat(raw, -1)) if self.act is not None else torch.zeros(B, self.n_act)
            c = None
            if self.ctx:
                onehot, exo, tm = cin                                       # logged context
                mode = torch.zeros(B, dtype=torch.long) if mode is None else mode
                rec = (mode == 1)[:, None].float()
                mis = (mode == 2)[:, None].float()
                if self.act is None:                                        # context-only net cannot recognise
                    rec = torch.zeros_like(rec)
                soft = torch.softmax(logit, -1).detach()
                a_ = onehot * (1 - rec - mis) + soft * rec
                e_ = exo[:, None] * (1 - rec - mis) + 0.5 * rec             # exoskeleton not recognisable: unknown
                cv = torch.cat([a_, e_, tm[:, None], rec, mis], -1)
                c = self.cenc(cv)
                if self.film:                                               # task-aware reading of the signals
                    if self.use_e:
                        g, b_ = self.fe(c).chunk(2, -1)
                        te = te * (1 + g[:, None]) + b_[:, None]
                    if self.use_g:
                        g, b_ = self.fg(c).chunk(2, -1)
                        tg = tg * (1 + g[:, None]) + b_[:, None]
            if self.cross:
                ce2 = ce if drop_e is None else ce & ~drop_e[:, None]
                cg2 = cg if drop_g is None else cg & ~drop_g[:, None]
                safe_e = ce2 | ~ce2.any(1, keepdim=True)
                safe_g = cg2 | ~cg2.any(1, keepdim=True)
                ag, _ = self.xa_eg(tg, te, te, key_padding_mask=~safe_e)
                ae, _ = self.xa_ge(te, tg, tg, key_padding_mask=~safe_g)
                tg = self.ng(tg + ag * ce2.any(1, keepdim=True)[..., None])
                te = self.ne(te + ae * cg2.any(1, keepdim=True)[..., None])
            if self.use_e:
                he = self.pe(te, ce)
                if drop_e is not None:
                    he = he * (~drop_e)[:, None]
                parts.append(he)
            if self.use_g:
                hg = self.pg(tg, cg)
                if drop_g is not None:
                    hg = hg * (~drop_g)[:, None]
                parts.append(hg)
            if self.cross:
                parts.append(he * hg)                                      # bilinear brain-muscle interaction
            if self.ctx:
                parts.append(c)
            if self.mark:
                parts.append(mk)
            z = self.body(torch.cat(parts, -1) if parts else torch.zeros(B, 1))
            o = self.head(z)
            if self.ctx:
                o = o + self.clin(cv)
            return o, logit

    return XFN()


def pairs(y, s, cell, rows, thr):
    rows = np.asarray(rows)
    a_all, b_all = [], []
    for c in np.unique(cell[rows]):
        i = rows[cell[rows] == c]
        if len(i) < 2:
            continue
        d = y[i][:, None] - y[i][None, :]
        a, b = np.nonzero(d >= thr)
        a_all += list(i[a])
        b_all += list(i[b])
    return np.array(a_all, int), np.array(b_all, int)


def train_one(D, Mk, tr_workers, seed, var, cfg):
    """Mini-batches of whole participants, early stopping on inner-validation participants.
    Losses: within-task ranking (VAS, Borg), repetition-order ranking (work), activity classification; with context
    also all-pair ranking within participant. Context mode per trial during training: logged 50%, recognised by the
    network's own activity head 30%, missing 20% -> one network usable with logged, recognised or no context.
    Returns outputs [3 modes (logged, recognised, none), n, 3] and activity probabilities."""
    torch = _torch()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    s = D["s"]
    W = np.array(sorted(tr_workers))
    val_w = rng.choice(W, cfg["val_workers"], replace=False)
    fit_w = np.array([w for w in W if w not in set(val_w)])
    T = lambda a: torch.as_tensor(a)
    XE, ME, XG, MG, MKt = T(D["EMGt"]), T(D["mEMG"]), T(D["EEGt"]), T(D["mEEG"]), T(Mk.astype(np.float32))
    act = T(D["a_idx"]).long()
    OH = T(np.eye(len(D["acts"]), dtype=np.float32)[D["a_idx"]])
    EX = T(D["exo"].astype(np.float32))
    tm = D["tmin"].astype(np.float32)
    TM = T(((tm - tm.mean()) / (tm.std() + 1e-6)).astype(np.float32))
    use_ctx = var.get("ctx", False)
    thr = {r: SI.GAP * float(np.nanstd(D["Y"][r])) for r in RATINGS}
    rows_of = {w: np.where(s == w)[0] for w in W}
    allc = np.array(s, dtype=object)                              # "cell" = participant -> all pairs within participant

    def local_pairs(rows, y, cell, th):
        a, b = pairs(y, s, cell, rows, th)
        pos = {g: i for i, g in enumerate(rows)}
        return np.array([pos[x] for x in a], int), np.array([pos[x] for x in b], int)

    val = np.concatenate([rows_of[w] for w in val_w])
    V = {r: local_pairs(val, D["Y"][r], D["cellT"], thr[r]) for r in RATINGS}
    VA = {r: local_pairs(val, D["Y"][r], allc, thr[r]) for r in RATINGS}
    net = build_net({"emg": (10, 8), "eeg": (14, 14)}, len(D["acts"]), Mk.shape[1], cfg, var)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    sp = torch.nn.functional.softplus
    both = var["emg"] and var["eeg"]
    has_sig = var["emg"] or var["eeg"]

    def fwd(rows, de=None, dg=None, mode=None):
        i = T(rows)
        return net(XE[i], ME[i], XG[i], MG[i], MKt[i], de, dg, (OH[i], EX[i], TM[i]), mode)

    def rank_acc(o, P):
        return np.mean([np.mean(o[P[r][0], j] > o[P[r][1], j]) for j, r in enumerate(RATINGS) if len(P[r][0])])

    best, best_state, wait = -1.0, None, 0
    nb = min(cfg.get("batch_workers", 8), len(fit_w))
    for step in range(cfg["steps"]):
        net.train()
        ws = rng.choice(fit_w, nb, replace=False)
        rows = np.concatenate([rows_of[w] for w in ws])
        u = torch.rand(len(rows))
        de = (u < cfg["moddrop"] / 2) if both else None
        dg = ((u >= cfg["moddrop"] / 2) & (u < cfg["moddrop"])) if both else None
        mode = None
        if use_ctx:
            v = torch.rand(len(rows))
            mode = torch.where(v < 0.5, 0, torch.where(v < 0.8, 1, 2)) if has_sig else torch.zeros(len(rows), dtype=torch.long)
        out, logit = fwd(rows, de, dg, mode)
        loss = cfg["w_act"] * torch.nn.functional.cross_entropy(logit, act[T(rows)]) if has_sig else 0.0
        for j, r in enumerate(RATINGS):
            a, b = local_pairs(rows, D["Y"][r], D["cellT"], thr[r])
            if len(a):
                loss = loss + sp(-(out[a, j] - out[b, j])).mean()
            if use_ctx:
                a, b = local_pairs(rows, D["Y"][r], allc, thr[r])
                if len(a):
                    loss = loss + sp(-(out[a, j] - out[b, j])).mean()
        a, b = local_pairs(rows, D["rep"], D["cellR"], 0.5)
        if len(a):
            loss = loss + cfg["w_work"] * sp(-(out[a, 2] - out[b, 2])).mean()
        if not torch.is_tensor(loss) or not torch.isfinite(loss):
            continue
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if step % 10 == 9:
            net.eval()
            with torch.no_grad():
                o = fwd(val)[0].numpy()
                crit = rank_acc(o, V)
                if use_ctx:
                    crit = 0.5 * crit + 0.5 * rank_acc(o, VA)
                    if has_sig:
                        o1 = fwd(val, mode=torch.ones(len(val), dtype=torch.long))[0].numpy()
                        crit = 0.5 * crit + 0.5 * rank_acc(o1, VA)
            if crit > best + 1e-4:
                best, wait = crit, 0
                best_state = {k_: v_.clone() for k_, v_ in net.state_dict().items()}
            else:
                wait += 10
                if wait >= cfg["patience"]:
                    break
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    allr = np.arange(len(s))
    outs = []
    with torch.no_grad():
        for m in (0, 1, 2):
            o, lg = fwd(allr, mode=torch.full((len(s),), m, dtype=torch.long) if use_ctx else None)
            outs.append(o.numpy())
    return np.stack(outs), torch.softmax(lg, -1).numpy(), best


def _valid(f):
    """A cached training counts only if its outputs are finite (NaN outputs are recomputed)."""
    if not f.exists():
        return False
    try:
        q = pickle.load(open(f, "rb"))
        return bool(np.isfinite(q["o"]).all() and np.isfinite(q["pa"]).all())
    except Exception:
        return False


_G = {}


def _init(D, MK):
    _torch().set_num_threads(1)
    _G.update(D=D, MK=MK)


def _task(v, p, seed):
    D, MK = _G["D"], _G["MK"]
    t0 = time.time()
    W = [w for w in np.unique(D["s"]) if w != p]
    o, pa, best = train_one(D, MK[p], W, int(seed), VARIANTS[v], CFG)
    te = np.where(D["s"] == p)[0]
    return v, p, seed, te, o[:, te], pa[te], best, time.time() - t0


def marker_inputs(D, sel_store, k):
    """Per outer participant: the marker features chosen without that participant (VAS and Borg sets), signed, [n, 2k]."""
    XG, _ = D["FT"]["level_group"]
    Xz = SI._impute(XG)
    MK = {}
    for p in np.unique(D["s"]):
        cols = []
        for r in RATINGS:
            sel = sel_store[(r, "marker", p)]
            for j, sg in sel + [(sel[0][0], 0.0)] * (k - len(sel)):
                cols.append(sg * Xz[:, j])
        MK[p] = np.column_stack(cols).astype(np.float32)
    return MK


# ================================================================== evaluation
def evaluate(D, scores, ctx):
    s = D["s"]
    rows, PW = [], {}
    PWA = {}
    for r in RATINGS:
        y = D["Y"][r]
        for nm, sc in scores.items():
            if nm[0] != r:
                continue
            wT = SI.per_subject(sc, y, s, cell=D["cellT"])
            wR = SI.per_subject(sc, y, s, cell=D["cellR"])
            wA = SI.per_subject(sc, y, s)
            PW[nm] = wT
            PWA[nm] = wA
            lo, hi = SI.boot_ci(wT)
            rows.append(dict(rating=r, score=LABEL.get(nm[1], nm[1]), within_activity=wT.mean(), ci=f"[{lo:.3f}, {hi:.3f}]",
                             p_vs_chance=SI.wil(wT.to_numpy(), 0.5), within_repetitions=wR.mean(), all_pairs=wA.mean()))
        for cn, c in ctx.get(r, {}).items():
            wA = SI.per_subject(c, y, s)
            rows.append(dict(rating=r, score=cn, within_activity=SI.per_subject(c, y, s, cell=D["cellT"]).mean(),
                             ci="", p_vs_chance=np.nan, within_repetitions=SI.per_subject(c, y, s, cell=D["cellR"]).mean(),
                             all_pairs=wA.mean()))
            PW[(r, cn)] = wA
            PWA[(r, cn)] = wA
            if (r, "xfn") in scores:
                comb = SI.zw(c, s) + SI.zw(scores[(r, "xfn")], s)
                wC = SI.per_subject(comb, y, s)
                PW[(r, cn + " + XFN")] = wC
                rows.append(dict(rating=r, score=cn + " + XFN", within_activity=SI.per_subject(comb, y, s, cell=D["cellT"]).mean(),
                                 ci="", p_vs_chance=np.nan,
                                 within_repetitions=SI.per_subject(comb, y, s, cell=D["cellR"]).mean(), all_pairs=wC.mean()))
    return pd.DataFrame(rows), PW, PWA


def compare(a, b):
    k = a.index.intersection(b.index)
    d = a[k] - b[k]
    return d.mean(), f"{int((d > 0).sum())}/{len(k)}", SI.wil(d.to_numpy())


# ================================================================== main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser("run_signal_index")
    ap.add_argument("--channel-dir", default="./channel_fusion")
    ap.add_argument("--v7-dir", default="./pipeline_v7")
    ap.add_argument("--indicators-dir", default="./signal_indicators")
    ap.add_argument("--out-dir", default="./signal_index")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--jobs", type=int, default=0)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, datefmt="%H:%M:%S", format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    out = Path(args.out_dir)
    (out / "folds").mkdir(parents=True, exist_ok=True)
    jobs = args.jobs if args.jobs > 0 else max((os.cpu_count() or 2) - 1, 1)
    D = prepare(Path(args.channel_dir), Path(args.v7_dir))
    s = D["s"]
    md = ["# Signal fatigue index and cross-modal fatigue network\n"]

    # ---------------------------------------------------------------- A
    log.info("A lifting EEG check")
    tA, rob = eeg_check(D)
    tA.to_csv(out / "A_eeg_check.csv", index=False)
    rob.to_csv(out / "A_markers_without_lifting.csv", index=False)
    md.append("## A. EEG during lifting: brain activity or artifact?\n\n'All bands same direction' = share of trials whose "
              "5 band powers all rise or all fall from start to end (a broadband shift suggests artifact). Coupling = "
              "within-trial Spearman between EEG broadband power and lumbar EMG amplitude across the 5 parts (movement "
              "artifact follows the muscles).\n\n" + SI.md_table(tA) + "\n\nTop markers with and without lifting trials "
              "(cell R):\n\n" + SI.md_table(rob) + "\n")

    # ---------------------------------------------------------------- B
    log.info("B marker index (k=%d, selected inside each fold)", args.k)
    MS, picks, sel_store = marker_scores(D, args.k)
    picks.to_csv(out / "B_marker_selection.csv", index=False)
    freq = picks.groupby(["rating", "modality", "site", "feature", "sign"]).size().rename("folds").reset_index()
    freq = freq.sort_values(["rating", "folds"], ascending=[True, False])
    freq["feature"] = freq["feature"].map(lambda f: SI.FEAT_TEXT.get(f, f))
    md.append(f"\n## B. Marker index\n\nTop {args.k} markers re-selected inside every leave-one-worker-out fold; how "
              "often each was chosen (of 26 folds; sign +1 = rises with fatigue):\n\n"
              + SI.md_table(freq[freq["folds"] >= 13], floatfmt="{:.0f}") + "\n")
    yt = D["Y"]["VAS"] - D["Y"]["Borg"]
    wtT = SI.per_subject(MS[("type", "marker")], yt, s, cell=D["cellT"])
    wtA = SI.per_subject(MS[("type", "marker")], yt, s)
    md.append(f"\nFatigue type (brain markers − muscle markers) against (VAS − Borg): within-activity AUROC "
              f"{wtT.mean():.3f} (p vs 0.5 = {SI.fmt_p(SI.wil(wtT.to_numpy(), 0.5))}, {int((wtT > 0.5).sum())}/{len(wtT)} "
              f"workers above 0.5); all pairs {wtA.mean():.3f}.\n")

    # ---------------------------------------------------------------- C
    MK = marker_inputs(D, sel_store, args.k)
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    seeds = [1337 + i for i in range(args.seeds)]
    todo = [(v, p, sd) for v in variants for sd in seeds for p in np.unique(s)
            if not _valid(out / "folds" / f"{v}__{p}__{sd}.pkl")]
    log.info("C network: %d variants x %d seeds x %d workers -> %d trainings to run on %d processes",
             len(variants), len(seeds), len(np.unique(s)), len(todo), jobs)
    if todo:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor, as_completed
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=jobs, mp_context=mp.get_context("spawn"), initializer=_init,
                                 initargs=(D, MK)) as ex:
            futs = [ex.submit(_task, *t) for t in todo]
            for k_, fu in enumerate(as_completed(futs), 1):
                v, p, sd, te, o, pa, best, sec = fu.result()
                pickle.dump({"te": te, "o": o, "pa": pa, "best": best}, open(out / "folds" / f"{v}__{p}__{sd}.pkl", "wb"))
                if k_ % 25 == 0 or k_ == len(todo):
                    el = (time.time() - t0) / 60
                    log.info("%d/%d trainings, %.1f min, ~%.1f min left", k_, len(todo), el, el / k_ * (len(todo) - k_))
    scores = {}
    for (r, nm), sc in MS.items():
        if r in RATINGS:
            scores[(r, nm)] = sc
    act_acc = {}
    for v in variants:
        o_sum, pa_sum, cnt = np.zeros((3, len(s), 3)), np.zeros((len(s), len(D["acts"]))), np.zeros(len(s))
        for p in np.unique(s):
            for sd in seeds:
                f = out / "folds" / f"{v}__{p}__{sd}.pkl"
                if _valid(f):
                    q = pickle.load(open(f, "rb"))
                    o = q["o"] if q["o"].ndim == 3 else np.stack([q["o"]] * 3)       # [modes, trials, 3]
                    o_sum[:, q["te"]] += (o - o.mean(1, keepdims=True)) / (o.std(1, keepdims=True) + 1e-9)
                    pa_sum[q["te"]] += q["pa"]
                    cnt[q["te"]] += 1
        if (cnt == 0).any():
            log.warning("%s: missing trainings, skipped", v)
            continue
        modes = [("", 0), ("@rec", 1), ("@none", 2)] if v in CTX_VARIANTS and v != "ctx_net" else [("", 0)]
        for suf, m in modes:
            for j, r in enumerate(RATINGS):
                scores[(r, v + suf)] = o_sum[m, :, j] / cnt
            scores[("work", v + suf)] = o_sum[m, :, 2] / cnt
        if VARIANTS[v]["emg"] or VARIANTS[v]["eeg"]:
            act_acc[v] = float((pa_sum.argmax(1) == D["a_idx"]).mean())
    # context (logged, and recognised from the signals) from run_signal_indicators
    ctx = {}
    f7 = Path(args.indicators_dir) / "s7_scores.csv"
    onehot = np.eye(len(D["acts"]))[D["a_idx"]]
    for r in RATINGS:
        ctx[r] = {"Context logged": SI.loso_ridge(SI.ctx_design(onehot, D["exo"].astype(float), D["tmin"]), D["Y"][r], s)}
        if f7.exists():
            q = pd.read_csv(f7)
            if (q["trial_key"].astype(str).to_numpy() == D["d"]["trial_key"].astype(str).to_numpy()).all() \
                    and f"ctx_recognised__{r}" in q:
                ctx[r]["Context recognised from signals"] = q[f"ctx_recognised__{r}"].to_numpy(float)
    T, PW, PWA = evaluate(D, scores, ctx)
    T.to_csv(out / "C_index_auroc.csv", index=False)
    md.append("\n## C. Signal fatigue index: marker index and cross-modal network (signals only)\n\nAUROC (Eq. 10) within "
              "the same activity, within repetitions (same activity and exoskeleton), and over all pairs. The network "
              f"is an ensemble of {len(seeds)} seeds per held-out worker. The last rows add task context as equal-weight "
              "z-scores (no tuning).\n\n" + SI.md_table(T) + "\n")
    rows = []
    for r in RATINGS:
        if (r, "xfn") not in PW:
            continue
        for other in ["xfn_concat", "xfn_emg", "xfn_eeg", "xfn_nomarker", "marker", "marker_emg", "marker_eeg"]:
            if (r, other) in PW:
                d_, b_, p_ = compare(PW[(r, "xfn")], PW[(r, other)])
                rows.append(dict(rating=r, comparison=f"XFN vs {LABEL[other]} (within activity)", diff=d_, better=b_, p=p_))
        for cn in ctx[r]:
            if (r, cn + " + XFN") in PW:
                d_, b_, p_ = compare(PW[(r, cn + " + XFN")], PW[(r, cn)])
                rows.append(dict(rating=r, comparison=f"{cn} + XFN vs {cn} (all pairs)", diff=d_, better=b_, p=p_))
    for r in RATINGS:                                                    # signals + context network
        if (r, "xfnc") not in PWA:
            continue
        for a_, b_, kind in (("xfnc", ("Context logged",), "all"), ("xfnc", "ctx_net", "all"),
                             ("xfnc", "xfnc_nofilm", "all"), ("xfnc@rec", ("Context recognised from signals",), "all"),
                             ("xfnc@rec", "ctx_net", "all"), ("xfnc", "xfn", "within"), ("xfnc@none", "xfn", "within"),
                             ("xfnc@rec", "xfn", "all")):
            bk = (r, b_[0]) if isinstance(b_, tuple) else (r, b_)
            src = PWA if kind == "all" else PW
            if (r, a_) in src and bk in src:
                d_, bb, p_ = compare(src[(r, a_)], src[bk])
                rows.append(dict(rating=r, comparison=f"{LABEL.get(a_, a_)} vs {LABEL.get(bk[1], bk[1])} "
                                 f"({'all pairs' if kind == 'all' else 'within activity'})", diff=d_, better=bb, p=p_))
    C = pd.DataFrame(rows)
    C.to_csv(out / "C_comparisons.csv", index=False)
    md.append("\nComparisons (per worker, Wilcoxon):\n\n" + (SI.md_table(C) if len(C) else "(no network results)") + "\n")
    if ("work", "xfn") in scores:
        w = SI.per_subject(scores[("work", "xfn")], D["rep"].astype(float), s, cell=D["cellR"])
        md.append(f"\nWork head (time on task, objective): repetition order recognised with AUROC {w.mean():.3f} "
                  f"within worker x activity x exoskeleton.\n")
    if act_acc:
        md.append("\nActivity recognised by the network's auxiliary head (held-out workers): "
                  + ", ".join(f"{LABEL.get(v, v)} {a:.3f}" for v, a in act_acc.items()) + ".\n")
    if ("type", "marker") in MS and ("VAS", "xfn") in scores:
        tt = SI.zw(scores[("VAS", "xfn")], s) - SI.zw(scores[("Borg", "xfn")], s)
        w = SI.per_subject(tt, yt, s, cell=D["cellT"])
        md.append(f"\nFatigue type from the network (VAS head − Borg head) against (VAS − Borg): within-activity AUROC "
                  f"{w.mean():.3f} (p vs 0.5 = {SI.fmt_p(SI.wil(w.to_numpy(), 0.5))}).\n")
    sdf = pd.DataFrame({"participant": s, "trial_key": D["d"]["trial_key"]})
    for (r, nm), sc in scores.items():
        sdf[f"score__{nm}__{r}"] = sc
    sdf.to_csv(out / "scores_signal_index.csv", index=False)
    (out / "signal_index.md").write_text("\n".join(md), encoding="utf-8")
    log.info("written %s", out / "signal_index.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
