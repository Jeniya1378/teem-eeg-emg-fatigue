"""Stage 2: trial table, targets, task context and per-channel features.

Targets: the raw VAS and Borg CR10 ratings of the stage 0b-0c outputs (run_span_vas.load_data), z-scored within each
participant (run_span_vas.z_within). Task context: activity x exoskeleton cell, repetition, position in the
session, minutes since the start, session half and time since the previous trial (trial_times/trial_order.csv).

Per-channel features from the 8-s windows (cdfn_v9_data/windows), median over windows, z-scored within participant:
    EMG per muscle (20-450 Hz): log RMS, log waveform length, mean and median frequency, log Dimitrov index FInsm5,
        and within-trial slopes of log RMS, median frequency and FInsm5
    EEG per electrode (common average reference): log and relative band power (delta 1-4, theta 4-8, alpha 8-13,
        beta 13-30, gamma 30-45 Hz), theta/alpha, (theta+alpha)/beta, alpha/beta, spectral entropy, and within-trial
        slopes of relative theta, relative alpha and (theta+alpha)/beta

Models, on the same folds, pairs and seeds as TEEM: the task-context reference models used in the analyses
(ctx_logged: least-squares task-context model; ctx_auto: activity recognised from the signals; ridge_ctx, mlp_ctx,
xgb_ctx) and an earlier channel-fusion network with its variants (fusion, fusion_auto, eeg, emg, early, ...).

Outputs (--out-dir, default ./channel_fusion): scores_channel.csv (trial table, targets, context and scores; read by
stages 3-8), channel_features.npz, results_channel.md.
Run:  python -m cdfn_v14_3_posture.run_channel_fusion     (resumable; --report-only rebuilds the report)
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import pickle
import time
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from . import config as V9
from . import ablate_span as AB
from . import run_fusion_x as FX
from . import run_span_vas as RV

log = logging.getLogger("run_channel_fusion")
OUT = ["VAS", "Borg"]
PRIMARY = "fusion"
TAU_RANGE = (1.0, 720.0)          # allowed recovery times, minutes
TAU_LR_MULT = 10.0
EEG_BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}
LABEL = {
    "fusion": "EEG-EMG channel fusion + fatigue memory (proposed)",
    "fusion_noxm": "without cross-modal stage",
    "early": "new features simply joined (early fusion)",
    "eeg": "EEG only",
    "emg": "EMG only",
    "fusion_nomem": "without fatigue memory",
    "fusion_auto": "activity recognized from signals (no logging)",
    "fusion_eegrel": "EEG without absolute band power (motion-artifact check)",
    "fusion_profile": "+ worker activity profile (running mean of earlier same-activity trials)",
    "ridge_ctx": "context + new features, linear",
    "prev_fusion": "fusion + memory, current features (previous run)",
    "span": "SPAN, current features (previous run)",
    "ctx_mem": "context + time-on-task memory, no physiology",
    "ctx_logged": "context only, linear",
    "ctx_auto": "context only, activity recognized from signals",
    "mlp_sensor": "perceptron, new features only",
    "mlp_ctx": "perceptron, new features + context",
    "xgb_ctx": "gradient-boosted ranker, new features + context",
    "prev_xgb": "gradient-boosted ranker, current features + context (previous run)",
}
GROUP = {"fusion": "Proposed", "fusion_noxm": "Fusion design", "early": "Fusion design", "eeg": "Fusion design",
         "emg": "Fusion design", "fusion_nomem": "Fatigue memory", "fusion_auto": "Deployment",
         "fusion_eegrel": "Checks", "fusion_profile": "Checks",
         "ridge_ctx": "Features", "prev_fusion": "Features", "span": "Earlier model", "ctx_mem": "Context bar",
         "ctx_logged": "Context bar", "ctx_auto": "Context bar", "mlp_sensor": "Other baselines",
         "mlp_ctx": "Other baselines", "xgb_ctx": "Other baselines", "prev_xgb": "Other baselines"}
# Holm correction within each question: is the proposed model better than the alternatives? which parts matter?
FAMILY = {m: "alternatives" for m in ("ctx_logged", "ctx_auto", "ctx_mem", "ridge_ctx", "prev_fusion", "span",
                                      "mlp_sensor", "mlp_ctx", "xgb_ctx", "prev_xgb")}
FAMILY.update({m: "components" for m in ("fusion_noxm", "early", "eeg", "emg", "fusion_nomem")})
FAMILY.update({m: "checks" for m in ("fusion_auto", "fusion_eegrel", "fusion_profile")})
MUSCLES = ["Left ES L", "Right ES L", "Left ES T", "Right ES T", "Left Ant D", "Left Post D", "Right Ant D",
           "Right Post D", "Left Biceps", "Right Biceps"]


# ================================================================== features from the trial windows
def _slope(V):
    """V: [windows, channels] -> least-squares slope per window step."""
    t = np.arange(V.shape[0], dtype=float)
    t -= t.mean()
    d = V - np.nanmean(V, 0, keepdims=True)
    return np.nansum(t[:, None] * d, 0) / max((t ** 2).sum(), 1e-12)


def eeg_features(x, fs):
    """x: [windows, samples, electrodes] -> [electrodes, features]."""
    from scipy import signal
    x = np.asarray(x, float)
    x = x - x.mean(axis=2, keepdims=True)                         # common average reference
    x = signal.detrend(x, axis=1, type="linear")
    f, P = signal.welch(x, fs=fs, nperseg=int(min(x.shape[1], 2 * fs)), axis=1)      # [W, freqs, C]
    top = min(45.0, fs / 2 - 1)
    eps = 1e-20
    bp = {b: P[:, (f >= lo) & (f < min(hi, top)), :].sum(1) for b, (lo, hi) in EEG_BANDS.items()}
    tm = (f >= 1) & (f < top)
    tot = P[:, tm, :].sum(1)
    F = {}
    for b in EEG_BANDS:
        F[f"log_{b}"] = np.log10(bp[b] + eps)
    for b in EEG_BANDS:
        F[f"rel_{b}"] = bp[b] / (tot + eps)
    F["theta_alpha"] = np.log10((bp["theta"] + eps) / (bp["alpha"] + eps))
    F["theta+alpha_beta"] = np.log10((bp["theta"] + bp["alpha"] + eps) / (bp["beta"] + eps))
    F["alpha_beta"] = np.log10((bp["alpha"] + eps) / (bp["beta"] + eps))
    pn = P[:, tm, :] / (tot[:, None, :] + eps)
    F["spectral_entropy"] = -(pn * np.log(pn + eps)).sum(1) / np.log(max(tm.sum(), 2))
    cols = [np.nanmedian(v, 0) for v in F.values()]
    names = list(F)
    for k in ("rel_theta", "rel_alpha", "theta+alpha_beta"):
        cols.append(_slope(F[k]))
        names.append(f"slope_{k}")
    return np.stack(cols, 1), names


def emg_features(x, fs):
    """x: [windows, samples, muscles] -> [muscles, features]."""
    from scipy import signal
    x = np.asarray(x, float)
    x = x - x.mean(axis=1, keepdims=True)
    lo, hi = 20.0, min(450.0, 0.45 * fs)
    if hi > lo + 10:
        x = signal.sosfiltfilt(signal.butter(4, [lo, hi], btype="band", fs=fs, output="sos"), x, axis=1)
    eps = 1e-20
    F = {"log_rms": np.log10(np.sqrt((x ** 2).mean(1)) + eps),
         "log_wl": np.log10(np.abs(np.diff(x, axis=1)).mean(1) + eps)}
    f, P = signal.welch(x, fs=fs, nperseg=int(min(x.shape[1], max(256, fs // 2))), axis=1)
    m = (f >= lo) & (f <= hi)
    f2, P2 = f[m], P[:, m, :]
    tot = P2.sum(1) + eps
    F["mnf"] = (f2[None, :, None] * P2).sum(1) / tot
    F["mdf"] = f2[(np.cumsum(P2, 1) >= tot[:, None, :] / 2).argmax(1)]
    F["log_fi_nsm5"] = np.log10(((P2 / f2[None, :, None]).sum(1) + eps) / ((P2 * f2[None, :, None] ** 5).sum(1) + eps))
    cols = [np.nanmedian(v, 0) for v in F.values()]
    names = list(F)
    for k in ("log_rms", "mdf", "log_fi_nsm5"):
        cols.append(_slope(F[k]))
        names.append(f"slope_{k}")
    return np.stack(cols, 1), names


def _features_one(path):
    z = np.load(path, allow_pickle=True)
    e, en = eeg_features(z["eeg"], float(np.asarray(z["fs_eeg"]).ravel()[0]))
    m, mn = emg_features(z["emg"], float(np.asarray(z["fs_emg"]).ravel()[0]))
    ch = [c.decode(errors="ignore") if isinstance(c, (bytes, np.bytes_)) else str(c)
          for c in np.asarray(z["ch_names"]).ravel()] if "ch_names" in z.files else []
    return e, en, m, mn, ch


def channel_features(df, keys, root: Path, cache: Path, jobs: int):
    """Per-channel features for every trial (cached)."""
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if list(z["keys"]) == [str(k) for k in keys]:
            log.info("channel features loaded from %s", cache)
            return z["emg"], z["eeg"], list(z["emg_names"]), list(z["eeg_names"]), list(z["electrodes"])
        log.info("%s is for a different trial list: recomputing", cache)
    pcol = next((c for c in df.columns if df[c].astype(str).str.endswith(".npz").mean() > 0.5), None)
    names = [Path(str(v).replace("\\", "/")).name for v in (df[pcol] if pcol else keys)]
    names = [n if n.endswith(".npz") else n + ".npz" for n in names]
    index = {}
    for q in root.rglob("*.npz"):
        index.setdefault(q.name, q)
    files = [index.get(n) for n in names]
    miss = [n for n, f in zip(names, files) if f is None]
    if miss:
        raise SystemExit(f"{len(miss)} trial window files not found under {root} (e.g. {miss[:3]}); "
                         "use --windows-root <folder that contains them>")
    log.info("computing per-channel features from %d trial files under %s", len(files), root)
    if jobs > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            R = list(ex.map(_features_one, files, chunksize=8))
    else:
        R = [_features_one(f) for f in files]
    eeg = np.stack([r[0] for r in R]).astype(np.float32)
    emg = np.stack([r[2] for r in R]).astype(np.float32)
    en, mn, ch = R[0][1], R[0][3], R[0][4] or [f"EEG{i + 1}" for i in range(eeg.shape[1])]
    np.savez(cache, keys=np.array([str(k) for k in keys]), emg=emg, eeg=eeg, emg_names=np.array(mn),
             eeg_names=np.array(en), electrodes=np.array(ch))
    return emg, eeg, mn, en, ch


def z_tokens(T, s):
    n, C, F = T.shape
    return np.nan_to_num(FX.zscore_within(T.reshape(n, C * F), s)).reshape(n, C, F).astype(np.float32)


def activity_profile(T, s, act, tmin):
    """Participant activity profile: for each trial, the mean of this participant's tokens over the current trial and all
    EARLIER trials of the same activity (either EXO condition). Causal: no later trial is used."""
    P = np.zeros_like(T)
    for p in np.unique(s):
        idx = np.where(s == p)[0]
        idx = idx[np.argsort(tmin[idx], kind="stable")]
        tot, cnt = {}, {}
        for i in idx:
            a = act[i]
            tot[a] = tot.get(a, 0.0) + T[i]
            cnt[a] = cnt.get(a, 0) + 1
            P[i] = tot[a] / cnt[a]
    return np.concatenate([T, P], axis=2)


# ================================================================== time and context
def scalar_time(v):
    try:
        if isinstance(v, (bytes, np.bytes_)):
            v = v.decode(errors="ignore")
        if isinstance(v, str):
            try:
                return float(v)
            except ValueError:
                t = pd.to_datetime(v, errors="coerce")
                return None if pd.isna(t) else t.value / 1e9
        x = float(v)
        return x if np.isfinite(x) else None
    except Exception:
        return None


def run_position(order_idx, act_lab, exo):
    rep = np.zeros(len(order_idx))
    prev, k = None, 0
    for n, i in enumerate(order_idx):
        key = (act_lab[i], exo[i])
        k = k + 1 if key == prev else 1
        rep[n], prev = k, key
    return rep


def context_matrix(P, exo01, rep, tmin, order_by_subj):
    n = P.shape[0]
    cell = np.hstack([P * (1 - exo01)[:, None], P * exo01[:, None]])
    pos = np.zeros(n); el = np.zeros(n); half = np.zeros(n); dtp = np.zeros(n)
    for idx in order_by_subj:
        pos[idx] = np.arange(1, len(idx) + 1) / 38.0
        el[idx] = (tmin[idx] - tmin[idx[0]]) / 60.0
        half[idx] = (exo01[idx] != exo01[idx[0]]).astype(float)
        dtp[idx] = np.r_[0.0, np.diff(tmin[idx])] / 10.0
    return np.c_[cell, rep / 3.0, pos, el, half, np.clip(dtp, 0, 6)]


def infer_activity(X, act, s, tr, te, inner_folds=5, seed=0):
    from sklearn.linear_model import LogisticRegression
    n_act = int(act.max()) + 1
    P = np.zeros((len(act), n_act))

    def fit_pred(a, b):
        m = LogisticRegression(C=0.1, max_iter=3000).fit(X[a], act[a])
        out = np.zeros((len(b), n_act))
        out[:, m.classes_] = m.predict_proba(X[b])
        return out
    P[te] = fit_pred(tr, te)
    for g in np.array_split(np.random.default_rng(seed).permutation(np.unique(s[tr])), inner_folds):
        b = tr[np.isin(s[tr], g)]
        P[b] = fit_pred(tr[~np.isin(s[tr], g)], b)
    return P


def linear_ctx(C, y, tr, te):
    w = np.linalg.lstsq(np.c_[C[tr], np.ones(len(tr))], y[tr], rcond=None)[0]
    return np.c_[C[te], np.ones(len(te))] @ w


def ridge_ctx(C, X, y, s, tr, te, alphas=(10.0, 100.0, 1000.0, 10000.0), folds=5, seed=0):
    """Context (least squares) + ridge of the features on what context leaves; penalty chosen on inner
    participant groups by pairwise accuracy."""
    def fit(rows):
        w = np.linalg.lstsq(np.c_[C[rows], np.ones(len(rows))], y[rows], rcond=None)[0]
        r = y[rows] - np.c_[C[rows], np.ones(len(rows))] @ w
        return w, r

    def pred(w, b, rows):
        return np.c_[C[rows], np.ones(len(rows))] @ w + X[rows] @ b

    def ridge(rows, r, a):
        A = X[rows]
        return np.linalg.solve(A.T @ A + a * np.eye(A.shape[1]), A.T @ r)
    groups = np.array_split(np.random.default_rng(seed).permutation(np.unique(s[tr])), folds)
    score = {a: [] for a in alphas}
    for g in groups:
        b_rows, a_rows = tr[np.isin(s[tr], g)], tr[~np.isin(s[tr], g)]
        w, r = fit(a_rows)
        pr = AB._pairs_within(y[b_rows], s[b_rows], None)
        for a in alphas:
            sc = pred(w, ridge(a_rows, r, a), b_rows)
            score[a].append(np.mean(sc[pr[:, 0]] > sc[pr[:, 1]]) if len(pr) else np.nan)
    best = max(alphas, key=lambda a: np.nanmean(score[a]))
    w, r = fit(tr)
    return pred(w, ridge(tr, r, best), te)


# ================================================================== networks
def _memory(torch, tmin, same, u, log_tau):
    D = tmin[:, None] - tmin[None, :]
    M = (same & (D >= 0)).float()
    Dc = torch.clamp(D, min=0.0)
    tau = torch.exp(torch.clamp(log_tau, float(np.log(TAU_RANGE[0])), float(np.log(TAU_RANGE[1]))))
    return torch.stack([(torch.exp(-Dc / tau[k]) * M) @ u for k in range(2)], 1)


def build_channel_fusion(dims: Dict, d_c, n_sub, cfg, xmodal, memory, inputs=None):
    """dims: {"EMG": (channels, features), "EEG": (channels, features)} (one or both); inputs: sensor -> batch key."""
    torch = AB._torch()
    nn = torch.nn
    sp = torch.nn.functional.softplus
    GRL = FX._grl()
    d = int(cfg["embed_dim"])
    sensors = [m for m in ("EMG", "EEG") if m in dims]
    both = len(sensors) == 2

    class XAttn(nn.Module):                         # SPAN's cross-modal attention (output starts at zero)
        def __init__(self):
            super().__init__()
            self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))
            nn.init.zeros_(self.o.weight)
            nn.init.zeros_(self.o.bias)

        def forward(self, A, B):
            att = torch.softmax(self.q(A) @ self.k(B).transpose(1, 2) / d ** 0.5, dim=-1)
            return self.o(att @ self.v(B))

    class SensorEncoder(nn.Module):                 # identical design for muscles and electrodes
        def __init__(self, n_ch, n_f):
            super().__init__()
            self.proj = nn.Linear(n_f, d)
            self.chan = nn.Parameter(torch.randn(n_ch, d) * 0.1)
            self.norm = nn.LayerNorm(d)
            self.within = XAttn()
            self.pk = nn.Linear(d, d)
            self.pq = nn.Parameter(torch.randn(d) * 0.1)
            self.drop = nn.Dropout(cfg["dropout"])

        def tokens(self, x):
            T = self.norm(self.proj(x) + self.chan)
            return T + self.within(T, T)

        def pool(self, T):
            a = torch.softmax((self.pk(T) @ self.pq) / d ** 0.5, dim=1)
            return self.drop((T * a.unsqueeze(-1)).sum(1)), a

    class ChannelFusion(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = nn.ModuleDict({m: SensorEncoder(*dims[m]) for m in sensors})
            self.xmodal = xmodal and both
            if self.xmodal:
                self.emg_from_eeg, self.eeg_from_emg = XAttn(), XAttn()
            if both:
                self.sk = nn.Linear(d, d)
                self.sq = nn.Parameter(torch.randn(d) * 0.1)
                self.bu, self.bv, self.bo = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
                nn.init.zeros_(self.bo.weight)
                nn.init.zeros_(self.bo.bias)
            self.ctx = nn.Linear(d_c, 2)
            self.d_head = nn.Linear(d + d_c, 2)
            self.u_head = nn.ModuleDict({m: nn.Linear(d + d_c, 1) for m in sensors})
            for m in [self.d_head, *self.u_head.values()]:
                nn.init.zeros_(m.weight)
                nn.init.zeros_(m.bias)
            self.log_tau = nn.Parameter(torch.log(torch.full((len(sensors), 2), 30.0)))
            self.beta = nn.Parameter(torch.zeros(len(sensors), 2))
            self.subj = nn.Linear(d, max(n_sub, 1))
            self.memory, self.sensors = memory, sensors
            self.inputs = {m: (inputs or {}).get(m, m) for m in sensors}

        def forward(self, B, lamb=0.0):
            T = {m: self.enc[m].tokens(B[self.inputs[m]]) for m in self.sensors}
            if self.xmodal:
                T = {"EMG": T["EMG"] + self.emg_from_eeg(T["EMG"], T["EEG"]),
                     "EEG": T["EEG"] + self.eeg_from_emg(T["EEG"], T["EMG"])}
            z, att = {}, {}
            for m in self.sensors:
                z[m], att[m] = self.enc[m].pool(T[m])
            if len(self.sensors) == 2:
                Zs = torch.stack([z["EMG"], z["EEG"]], 1)
                w = torch.softmax((self.sk(Zs) @ self.sq) / d ** 0.5, dim=1)
                h = (Zs * w.unsqueeze(-1)).sum(1) + self.bo(self.bu(z["EMG"]) * self.bv(z["EEG"]))
                att["sensor"] = w
            else:
                h = z[self.sensors[0]]
            c = B["c"]
            out = self.ctx(c) + self.d_head(torch.cat([h, c], 1))
            if self.memory:
                for i, m in enumerate(self.sensors):
                    u = sp(self.u_head[m](torch.cat([z[m], c], 1))).squeeze(-1)
                    out = out + self.beta[i] * _memory(torch, B["tmin"], B["same"], u, self.log_tau[i])
            sub = self.subj(GRL.apply(h, lamb)) if lamb > 0 else None
            return out, sub, att

        def memory_params(self):
            lt = np.clip(self.log_tau.detach().numpy(), *np.log(TAU_RANGE))
            return [(m, *np.exp(lt[i]), *self.beta[i].detach().numpy()) for i, m in enumerate(self.sensors)] \
                if self.memory else []
    return ChannelFusion()


def build_early(d_x, d_c, cfg, use_phys):
    torch = AB._torch()
    nn = torch.nn
    sp = torch.nn.functional.softplus

    class Early(nn.Module):
        def __init__(self):
            super().__init__()
            self.ctx = nn.Linear(d_c, 2)
            h = cfg["hidden"]
            if use_phys:
                self.enc = nn.Sequential(nn.Linear(d_x, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(cfg["dropout"]))
                self.d_head, self.u_head = nn.Linear(h + d_c, 2), nn.Linear(h + d_c, 1)
                for m in (self.d_head, self.u_head):
                    nn.init.zeros_(m.weight)
                    nn.init.zeros_(m.bias)
            else:
                self.u_bias = nn.Parameter(torch.zeros(1))
            self.log_tau = nn.Parameter(torch.log(torch.full((2,), 30.0)))
            self.beta = nn.Parameter(torch.zeros(2))

        def forward(self, B, lamb=0.0):
            c = B["c"]
            out = self.ctx(c)
            if use_phys:
                e = torch.cat([self.enc(B["x"]), c], 1)
                out = out + self.d_head(e)
                u = sp(self.u_head(e)).squeeze(-1)
            else:
                u = sp(self.u_bias).expand(c.shape[0])
            return out + self.beta * _memory(torch, B["tmin"], B["same"], u, self.log_tau), None, {}

        def memory_params(self):
            lt = np.clip(self.log_tau.detach().numpy(), *np.log(TAU_RANGE))
            return [("joined" if use_phys else "time-on-task", *np.exp(lt), *self.beta.detach().numpy())]
    return Early()


# ================================================================== training
TOKEN_KEYS = ("EMG", "EEG", "EEG_r", "EMG_p", "EEG_p")


def make_batch(D, C, rows):
    torch = AB._torch()
    ss = D["s"][rows]
    f = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
    B = {k: f(D[k][rows]) for k in TOKEN_KEYS if k in D}
    B.update({"x": f(D["X"][rows]), "c": f(C[rows]), "tmin": f(D["tmin"][rows]),
              "same": torch.tensor(ss[:, None] == ss[None, :])})
    return B


def train_net(kind, C, D, Y, cfg):
    """kind: dict(sensors=, xmodal=, memory=) for the channel-fusion family, 'early' or 'ctx'."""
    torch = AB._torch()
    s, tr = D["s"], D["tr"]
    rng = np.random.default_rng(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    uniq = np.unique(s[tr])
    val_s = rng.choice(uniq, size=int(min(cfg["inner_val_subjects"], max(len(uniq) // 5, 1))), replace=False)
    fit, val = tr[~np.isin(s[tr], val_s)], tr[np.isin(s[tr], val_s)]
    Bf, Bv = make_batch(D, C, fit), make_batch(D, C, val)
    pf = [torch.tensor(AB._pairs_within(Y[k][fit], s[fit], None), dtype=torch.long) for k in range(2)]
    pv = [AB._pairs_within(Y[k][val], s[val], None) for k in range(2)]
    sub_ids = {q: i for i, q in enumerate(np.unique(s[fit]))}
    st = torch.tensor([sub_ids[q] for q in s[fit]], dtype=torch.long)
    if kind == "early":
        net = build_early(D["X"].shape[1], C.shape[1], cfg, True)
    elif kind == "ctx":
        net = build_early(D["X"].shape[1], C.shape[1], cfg, False)
    else:
        inputs = {m: kind.get("inputs", {}).get(m, m) for m in kind["sensors"]}
        dims = {m: D[inputs[m]].shape[1:] for m in kind["sensors"]}
        net = build_channel_fusion(dims, C.shape[1], len(sub_ids), cfg, kind["xmodal"], kind["memory"], inputs)
    W = np.linalg.lstsq(np.c_[C[fit], np.ones(len(fit))], np.c_[Y[0][fit], Y[1][fit]], rcond=None)[0]
    with torch.no_grad():
        net.ctx.weight.copy_(torch.tensor(W[:-1].T, dtype=torch.float32))
        net.ctx.bias.copy_(torch.tensor(W[-1], dtype=torch.float32))
    tau_p = [q for n, q in net.named_parameters() if n.endswith("log_tau")]
    rest = [q for n, q in net.named_parameters() if not n.endswith("log_tau")]
    opt = torch.optim.AdamW([{"params": rest}, {"params": tau_p, "lr": cfg["lr"] * TAU_LR_MULT, "weight_decay": 0.0}],
                            lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sp = torch.nn.functional.softplus
    ce = torch.nn.CrossEntropyLoss()
    E = cfg["epochs_accum"]
    adv = float(cfg.get("adv_weight", 0.0)) if isinstance(kind, dict) else 0.0

    def val_acc():
        net.eval()
        with torch.no_grad():
            sc = net(Bv)[0].numpy()
        acc = [np.mean((sc[p[:, 0], k] > sc[p[:, 1], k]) + 0.5 * (sc[p[:, 0], k] == sc[p[:, 1], k]))
               for k, p in enumerate(pv) if len(p)]
        return float(np.mean(acc)) if acc else -np.inf
    best, bad, moved = val_acc(), 0, False
    best_state = {k: v.clone() for k, v in net.state_dict().items()}
    for ep in range(1, E + 1):
        net.train()
        opt.zero_grad()
        lamb = adv * (2.0 / (1.0 + np.exp(-10.0 * ep / E)) - 1.0)
        sc, sub, _ = net(Bf, lamb)
        loss = sum(sp(-(sc[p[:, 0], k] - sc[p[:, 1], k])).mean() for k, p in enumerate(pf) if len(p))
        if sub is not None:
            loss = loss + ce(sub, st)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if ep % 5 == 0:
            a = val_acc()
            if a > best + 1e-5:
                best, bad, moved = a, 0, True
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= cfg["patience_accum"]:
                    break
    net.load_state_dict(best_state)
    net.eval()
    net.kept_training = moved           # False = inner validation kept the context start
    return net


def predict_net(net, D, C, rows):
    torch = AB._torch()
    with torch.no_grad():
        sc, _, att = net(make_batch(D, C, rows))
    return sc.numpy(), {k: v.numpy().mean(0) for k, v in att.items()}


# ================================================================== one fold
_W: Dict = {}


def _worker_init(D, threads):
    AB._torch().set_num_threads(max(int(threads), 1))
    _W.update(D)


def _fold(k: int, p: str):
    D = dict(_W)
    X, Y, s, act, exo01, tmin, order = D["X"], D["Y"], D["s"], D["act"], D["exo01"], D["tmin"], D["order"]
    tr, te = np.where(s != p)[0], np.where(s == p)[0]
    D["tr"] = tr
    res = {"participant": p, "scores": {}, "memory": [], "attention": [], "kept": []}
    n_act = int(act.max()) + 1
    rep_log, rep_auto = np.zeros(len(s)), np.zeros(len(s))
    for idx in order:
        rep_log[idx] = run_position(idx, act, exo01)
    C_log = context_matrix(np.eye(n_act)[act], exo01, rep_log, tmin, order)
    P_auto = infer_activity(D["XA"], act, s, tr, te, seed=k)
    lab = P_auto.argmax(1)
    for idx in order:
        rep_auto[idx] = run_position(idx, lab, exo01)
    C_auto = context_matrix(P_auto, exo01, rep_auto, tmin, order)
    res["activity_accuracy"] = float((lab[te] == act[te]).mean())
    for j, name in enumerate(OUT):
        res["scores"][("ctx_logged", name)] = linear_ctx(C_log, Y[j], tr, te)
        res["scores"][("ctx_auto", name)] = linear_ctx(C_auto, Y[j], tr, te)
        res["scores"][("ridge_ctx", name)] = ridge_ctx(C_log, X, Y[j], s, tr, te, seed=k)
    both = ["EMG", "EEG"]
    specs = [("fusion", C_log, dict(sensors=both, xmodal=True, memory=True)),
             ("fusion_noxm", C_log, dict(sensors=both, xmodal=False, memory=True)),
             ("fusion_nomem", C_log, dict(sensors=both, xmodal=True, memory=False)),
             ("fusion_auto", C_auto, dict(sensors=both, xmodal=True, memory=True)),
             ("eeg", C_log, dict(sensors=["EEG"], xmodal=False, memory=True)),
             ("emg", C_log, dict(sensors=["EMG"], xmodal=False, memory=True)),
             ("fusion_eegrel", C_log, dict(sensors=both, xmodal=True, memory=True, inputs={"EEG": "EEG_r"})),
             ("fusion_profile", C_log, dict(sensors=both, xmodal=True, memory=True,
                                            inputs={"EMG": "EMG_p", "EEG": "EEG_p"})),
             ("early", C_log, "early"),
             ("ctx_mem", C_log, "ctx")]
    for seed in D["seeds"]:
        cfg = dict(D["base"], seed=int(seed))
        for name_m, C, kind in specs:
            net = train_net(kind, C, D, Y, cfg)
            sc, att = predict_net(net, D, C, te)
            for j, name in enumerate(OUT):
                res["scores"].setdefault((name_m, name), []).append(sc[:, j])
            res["kept"].append({"model": name_m, "seed": seed, "trained_beyond_start": bool(net.kept_training)})
            for g, tv, tb, bv, bb in net.memory_params():
                res["memory"].append({"model": name_m, "seed": seed, "memory": g, "tau_VAS_min": float(tv),
                                      "tau_Borg_min": float(tb), "beta_VAS": float(bv), "beta_Borg": float(bb)})
            if name_m == PRIMARY:
                row = {"seed": seed, "trained_beyond_start": bool(net.kept_training)}
                for m, names in (("EMG", D["muscles"]), ("EEG", D["electrodes"]), ("sensor", ["EMG", "EEG"])):
                    if m in att:
                        row.update({f"{m}:{n}": float(a) for n, a in zip(names, att[m])})
                res["attention"].append(row)
        XC = np.c_[X, C_log]
        for j, name in enumerate(OUT):
            y = Y[j]
            m1 = RV.train_mlp(X[tr], y[tr], s[tr], cfg)
            if m1 is not None:
                res["scores"].setdefault(("mlp_sensor", name), []).append(RV.predict_mlp(m1, X[te]))
            m2 = RV.train_mlp(XC[tr], y[tr], s[tr], cfg)
            if m2 is not None:
                res["scores"].setdefault(("mlp_ctx", name), []).append(RV.predict_mlp(m2, XC[te]))
            if D["xgb"]:
                from .run_final_model import fit_xgb
                res["scores"].setdefault(("xgb_ctx", name), []).append(fit_xgb(XC[tr], y[tr], s[tr], seed)(XC[te]))
    for key, v in list(res["scores"].items()):
        if isinstance(v, list):
            res["scores"][key] = np.mean(v, axis=0)
    res["rows"] = te
    return res


# ================================================================== feature check (no model)
def feature_check(D, Y, C_full, out: Path):
    """Within-participant Spearman between each feature (averaged over channels) and what the logged-context
    model leaves unexplained (leave-one-participant-out). Shows whether a marker carries information beyond
    context, and whether its direction is consistent across people."""
    from scipy.stats import binomtest, spearmanr
    s = D["s"]
    rows = []
    for j, name in enumerate(OUT):
        y = Y[j]
        res = np.zeros(len(y))
        for p in np.unique(s):
            tr, te = np.where(s != p)[0], np.where(s == p)[0]
            res[te] = y[te] - linear_ctx(C_full, y, tr, te)
        for m, names, chans in (("EMG", D["emg_names"], D["muscles"]), ("EEG", D["eeg_names"], D["electrodes"])):
            T = D[m]
            for fi, fn in enumerate(names):
                for ci, cn in [(None, "mean over channels")] + list(enumerate(chans)):
                    v = T[:, :, fi].mean(1) if ci is None else T[:, ci, fi]
                    r = []
                    for p in np.unique(s):
                        i = s == p
                        if np.std(v[i]) > 0 and np.std(res[i]) > 0:
                            r.append(spearmanr(v[i], res[i])[0])
                    r = np.array(r)
                    npos = int((r > 0).sum())
                    rows.append({"rating": name, "sensor": m, "feature": fn, "channel": cn,
                                 "mean_r": float(np.mean(r)) if len(r) else np.nan, "positive": f"{npos}/{len(r)}",
                                 "sign_p": float(binomtest(npos, len(r)).pvalue) if len(r) else np.nan})
    F = pd.DataFrame(rows)
    F.to_csv(out / "feature_check.csv", index=False)
    return F


# ================================================================== report
def report(out: Path) -> None:
    f = out / "scores_channel.csv"
    if not f.exists():
        log.error("no %s", f)
        return
    d = pd.read_csv(f)
    s = d["participant"].astype(str).to_numpy()
    cell = (d["activity"].astype(str) + "|" + d["exo"].astype(str)).to_numpy()
    md = ["# Symmetric EEG-EMG channel fusion with fatigue memory", "",
          f"{len(d)} trials, {len(np.unique(s))} held-out participants. Labels: raw VAS and Borg, z-scored within "
          "participant (build-up kept). AUROC = Eq. (10), pairs >= 0.6 SD, participants with >= 3 pairs; "
          "Repetitions = pairs within the same activity and EXO (participants with >= 1 pair). Paired difference = "
          "proposed minus model, participant bootstrap CI; p = Wilcoxon (raw p in results_channel_main.csv), Holm within rating and within each question: alternatives (is the proposed model better than other models?), components (which parts matter?), checks. New features = "
          "per-muscle and per-electrode features computed from the trial windows; current features = the ones "
          "used so far. Logged activity schedule unless the name says otherwise.", "",
          "| Rating | Group | Model | AUROC [95% CI] | Repetitions | Proposed minus model [95% CI] | Proposed better | p (Holm) |",
          "|---|---|---|---|---|---|---|---|"]
    rows, extra = [], []
    for name in OUT:
        y = d[f"y_{name}"].to_numpy(float)
        models = [m for m in LABEL if f"score__{m}__{name}" in d and d[f"score__{m}__{name}"].notna().any()]
        per = {m: RV.per_subject(d[f"score__{m}__{name}"].to_numpy(float), y, s)[0] for m in models}
        rr, ps, idx = [], {}, {}
        for m in models:
            lo, hi = RV.boot_ci(per[m].values)
            rep = RV.per_subject(d[f"score__{m}__{name}"].to_numpy(float), y, s, min_pairs=1, cell=cell)[0].mean()
            r = {"rating": name, "group": GROUP[m], "model": LABEL[m], "key": m, "auroc": per[m].mean(), "lo": lo,
                 "hi": hi, "rep": rep}
            if m != PRIMARY and PRIMARY in per:
                dm, dlo, dhi, nb, nn, p = RV.compare(per[PRIMARY], per[m])
                r.update({"diff": dm, "dlo": dlo, "dhi": dhi, "better": f"{nb}/{nn}", "p": p})
                fam = FAMILY.get(m, "other")
                idx.setdefault(fam, []).append(len(rr))
                ps.setdefault(fam, []).append(p)
            rr.append(r)
        for fam in ps:
            for i, p in zip(idx[fam], RV.holm(ps[fam])):
                rr[i]["p_holm"] = p
        rows += rr
        if "fusion_auto" in per and "ctx_auto" in per:
            dm, dlo, dhi, nb, nn, p = RV.compare(per["fusion_auto"], per["ctx_auto"])
            extra.append(f"- {name}: fusion with recognized activity minus context with recognized activity = "
                         f"{dm:+.3f} [{dlo:+.3f}, {dhi:+.3f}], better for {nb}/{nn}, p = {RV.fp(p)}")
    T = pd.DataFrame(rows)
    T.round(4).to_csv(out / "results_channel_main.csv", index=False)
    for _, r in T.iterrows():
        prim = r.key == PRIMARY
        diff = "—" if prim else f"{r['diff']:+.3f} [{r.dlo:+.3f}, {r.dhi:+.3f}]"
        md.append(f"| {r.rating} | {r.group} | {'**' + r.model + '**' if prim else r.model} | {r.auroc:.3f} "
                  f"[{r.lo:.3f}, {r.hi:.3f}] | {r.rep:.3f} | {diff} | {'—' if prim else r.better} | "
                  f"{'—' if prim else RV.fp(r.get('p_holm', np.nan))} |")
    if extra:
        md += ["", "Deployment check (both without a logged schedule):", ""] + extra
    kf = out / "kept_channel.csv"
    if kf.exists() and len(pd.read_csv(kf)):
        k = pd.read_csv(kf).groupby("model").trained_beyond_start.mean()
        md += ["", "Share of folds x seeds where training improved inner-validation participants beyond the context "
                   "start (otherwise the network stays the context model): " +
               ", ".join(f"{LABEL.get(m, m)} {v:.0%}" for m, v in k.items())]
    mf = out / "memory_channel.csv"
    if mf.exists() and len(pd.read_csv(mf)):
        g = pd.read_csv(mf).groupby(["model", "memory"])[["tau_VAS_min", "tau_Borg_min", "beta_VAS", "beta_Borg"]].median()
        md += ["", "## Fatigue memory: learned recovery times and weights (median over folds and seeds)", "",
               "| Model | Memory | Recovery time, VAS (min) | Recovery time, Borg (min) | Weight, VAS | Weight, Borg |",
               "|---|---|---|---|---|---|"]
        md += [f"| {LABEL.get(m, m)} | {g_} | {r.tau_VAS_min:.1f} | {r.tau_Borg_min:.1f} | {r.beta_VAS:+.3f} | "
               f"{r.beta_Borg:+.3f} |" for (m, g_), r in g.iterrows()]
    af = out / "attention_channel.csv"
    if af.exists() and len(pd.read_csv(af)):
        a = pd.read_csv(af)
        a = a[a.trained_beyond_start] if a.trained_beyond_start.any() else a
        md += ["", f"## Attention of the proposed model (folds x seeds where it trained beyond the start: {len(a)})", ""]
        for m in ("sensor", "EMG", "EEG"):
            cols = [c for c in a.columns if c.startswith(m + ":")]
            if cols:
                v = a[cols].mean().sort_values(ascending=False)
                md.append(f"- {m}: " + ", ".join(f"{c.split(':', 1)[1]} {x:.2f}" for c, x in v.items()))
    ff = out / "feature_check.csv"
    if ff.exists():
        F = pd.read_csv(ff)
        md += ["", "## Feature check: does each marker follow what context leaves unexplained?", "",
               "Within-participant Spearman of the feature with the rating minus the context prediction; positive = "
               "how many participants have r > 0; sign test p (not corrected, exploratory). Top 8 per rating, first "
               "averaged over channels, then single channels.", "",
               "| Rating | Sensor | Feature | Channel | Mean r | Positive | Sign test p |", "|---|---|---|---|---|---|---|"]
        if "channel" not in F:
            F["channel"] = "mean over channels"
        F["abs_r"] = F.mean_r.abs()
        for avg in (True, False):
            for name in OUT:
                G = F[(F.rating == name) & ((F.channel == "mean over channels") == avg)]
                for _, r in G.sort_values(["sign_p", "abs_r"], ascending=[True, False]).head(8).iterrows():
                    md.append(f"| {name} | {r.sensor} | {r.feature} | {r.channel} | {r.mean_r:+.3f} | {r.positive} | "
                              f"{RV.fp(r.sign_p)} |")
    acc = out / "activity_accuracy.csv"
    if acc.exists():
        md += ["", f"Activity recognized from the new features: accuracy {pd.read_csv(acc).accuracy.mean():.3f} "
                   "on held-out participants."]
    text = "\n".join(md)
    (out / "results_channel.md").write_text(text, encoding="utf-8")
    print("\n" + text + f"\n\n-> {out / 'results_channel.md'}")


# ================================================================== driver
def main(argv=None) -> int:
    ap = argparse.ArgumentParser("run_channel_fusion")
    ap.add_argument("--order-csv", default="trial_times/trial_order.csv")
    ap.add_argument("--windows-root", default="cdfn_v9_data")
    ap.add_argument("--prev-dir", default="./fusion_accum")
    ap.add_argument("--out-dir", default="./channel_fusion")
    ap.add_argument("--seeds", default=",".join(str(1337 + i) for i in range(10)))
    ap.add_argument("--ratings", default=None)
    ap.add_argument("--mental-run", default="./span_mental")
    ap.add_argument("--mental-cache", default="./mental_features.pkl")
    ap.add_argument("--physical-run", default="./span_physical")
    ap.add_argument("--physical-cache", default="./physical_features.pkl")
    ap.add_argument("--jobs", type=int, default=0)
    ap.add_argument("--rerun", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, datefmt="%H:%M:%S", format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if args.report_only:
        report(out)
        return 0
    jobs = args.jobs if args.jobs > 0 else max((os.cpu_count() or 2) - 1, 1)
    df, Xe, views, vnames, Yp, keys, vas, borg = RV.load_data(args, V9.make_config())
    s = df["participant"].astype(str).to_numpy()
    act_names = sorted(df["posture"].astype(str).unique())
    act = np.array([act_names.index(a) for a in df["posture"].astype(str)], dtype=np.int64)
    exo = RV.condition_of(df, keys)
    exo01 = (exo == "with").astype(float)
    # trial times
    o = pd.read_csv(args.order_csv)
    name_of = lambda q: Path(str(q).replace("\\", "/")).name
    tmap = dict(zip(o["trial_key"].map(name_of), [scalar_time(v) for v in o["start_time"]]))
    tsec = np.array([np.nan if tmap.get(name_of(k)) is None else tmap[name_of(k)] for k in keys], float)
    if np.isnan(tsec).any():
        raise SystemExit(f"{int(np.isnan(tsec).sum())} trials have no start time in {args.order_csv}")
    tmin = (tsec - pd.Series(tsec).groupby(s).transform("min").to_numpy()) / 60.0
    span_h = pd.Series(tmin).groupby(s).max().median() / 60.0
    if span_h > 200:
        tmin, span_h = tmin / 1000.0, span_h / 1000.0
    order = [np.where(s == p)[0][np.argsort(tmin[s == p], kind="stable")] for p in np.unique(s)]
    # per-channel features
    emg_raw, eeg_raw, emg_names, eeg_names, electrodes = channel_features(
        df, keys, Path(args.windows_root), out / "channel_features.npz", jobs)
    EMG, EEG = z_tokens(emg_raw, s), z_tokens(eeg_raw, s)
    X = np.c_[EMG.reshape(len(s), -1), EEG.reshape(len(s), -1)]
    muscles = MUSCLES if EMG.shape[1] == len(MUSCLES) else [f"muscle{i + 1}" for i in range(EMG.shape[1])]
    rel_idx = [i for i, n in enumerate(eeg_names) if not str(n).startswith("log_")]
    keep = [i for i, n in enumerate(vnames) if "resid" not in str(n).lower()]
    if len(keep) == len(vnames) and len(vnames) >= 3:
        keep = [i for i in range(len(vnames)) if i != 2]
    XA = np.c_[X, np.hstack([np.nan_to_num(FX.zscore_within(views[i], s)) for i in keep])]   # activity recognition
    Y = [RV.z_within(vas, s), RV.z_within(borg, s)]
    base = AB.span_settings(Path(args.mental_run))
    base.update({"epochs_accum": 500, "patience_accum": 12})
    try:
        import xgboost  # noqa: F401
        has_xgb = True
    except Exception:
        has_xgb = False
        log.warning("xgboost not installed: xgb_ctx skipped")
    seeds = [int(x) for x in args.seeds.split(",")]
    D = {"X": X, "XA": XA, "EMG": EMG, "EEG": EEG, "EEG_r": np.ascontiguousarray(EEG[:, :, rel_idx]),
         "EMG_p": activity_profile(EMG, s, act, tmin), "EEG_p": activity_profile(EEG, s, act, tmin), "Y": Y, "s": s, "act": act, "exo01": exo01, "tmin": tmin, "order": order,
         "base": base, "seeds": seeds, "xgb": has_xgb, "muscles": muscles, "electrodes": electrodes,
         "emg_names": emg_names, "eeg_names": eeg_names}
    log.info("%d trials, %d participants; EMG %d muscles x %d features, EEG %d electrodes x %d features; "
             "session span %.2f h; seeds %s; jobs %d", len(s), len(np.unique(s)), EMG.shape[1], EMG.shape[2],
             EEG.shape[1], EEG.shape[2], span_h, seeds, jobs)
    n_act = int(act.max()) + 1
    rep_full = np.zeros(len(s))
    for idx in order:
        rep_full[idx] = run_position(idx, act, exo01)
    feature_check(D, Y, context_matrix(np.eye(n_act)[act], exo01, rep_full, tmin, order), out)
    tag = {"seeds": seeds, "n": len(s), "emg": list(EMG.shape[1:]), "eeg": list(EEG.shape[1:]), "version": 2}
    fdir = out / "folds"
    fdir.mkdir(exist_ok=True)
    subjects = list(np.unique(s))
    todo, done = [], []
    for k, p in enumerate(subjects):
        f = fdir / f"fold_{p}.pkl"
        if f.exists() and not args.rerun:
            r = pickle.loads(f.read_bytes())
            if r.get("tag") == tag:
                done.append(r)
                continue
        todo.append((k, p))
    log.info("%d folds saved, %d to run", len(done), len(todo))
    t0 = time.time()

    def keep_res(r):
        r["tag"] = tag
        (fdir / f"fold_{r['participant']}.pkl").write_bytes(pickle.dumps(r))
        done.append(r)
        n = len(done) - (len(subjects) - len(todo))
        el = time.time() - t0
        log.info("fold %d/%d (%s) | %.0f min elapsed, ~%.0f min left", n, len(todo), r["participant"], el / 60,
                 el / max(n, 1) * (len(todo) - n) / 60)

    if todo:
        if jobs <= 1:
            _worker_init(D, AB._torch().get_num_threads())
            for t_ in todo:
                keep_res(_fold(*t_))
        else:
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor, as_completed
            with ProcessPoolExecutor(max_workers=jobs, mp_context=mp.get_context("spawn"),
                                     initializer=_worker_init, initargs=(D, 1)) as ex:
                for fu in as_completed([ex.submit(_fold, *t_) for t_ in todo]):
                    keep_res(fu.result())
    sdf = pd.DataFrame({"participant": s, "trial_key": keys, "activity": df["posture"].astype(str).to_numpy(),
                        "exo": exo, "start_min": tmin, "y_VAS": Y[0], "y_Borg": Y[1]})
    for r in done:
        for (m, name), v in r["scores"].items():
            col = f"score__{m}__{name}"
            if col not in sdf:
                sdf[col] = np.nan
            sdf.loc[r["rows"], col] = v
    pf = Path(args.prev_dir) / "scores_fusion.csv"
    if pf.exists():
        prev = pd.read_csv(pf)
        if (prev["trial_key"].astype(str).to_numpy() == np.asarray(keys).astype(str)).all():
            for name in OUT:
                for src, dst in (("fusion", "prev_fusion"), ("span", "span"), ("xgb_ctx", "prev_xgb")):
                    c = f"score__{src}__{name}"
                    if c in prev:
                        sdf[f"score__{dst}__{name}"] = prev[c].to_numpy()
            log.info("added previous-run models from %s", pf)
        else:
            log.warning("%s has a different trial order: previous-run models not added", pf)
    else:
        log.info("no previous run at %s (models with current features not shown)", pf)
    sdf.to_csv(out / "scores_channel.csv", index=False)
    pd.DataFrame([dict(participant=r["participant"], **t) for r in done for t in r["memory"]]).to_csv(
        out / "memory_channel.csv", index=False)
    pd.DataFrame([dict(participant=r["participant"], **t) for r in done for t in r["attention"]]).to_csv(
        out / "attention_channel.csv", index=False)
    pd.DataFrame([dict(participant=r["participant"], **t) for r in done for t in r["kept"]]).to_csv(
        out / "kept_channel.csv", index=False)
    pd.DataFrame([{"participant": r["participant"], "accuracy": r["activity_accuracy"]} for r in done]).to_csv(
        out / "activity_accuracy.csv", index=False)
    (out / "run_config.json").write_text(json.dumps(tag, indent=2))
    report(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
