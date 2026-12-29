"""Implementations of the published EEG-EMG comparators and the basic baselines (used by stage 3).

All models use the targets, leave-one-participant-out folds, inner-validation split, pair rule and seeds of
TEEM, and are trained with the pairwise ranking loss.
  tryon_cnn   Tryon & Trejos (2021), Front. Neurorobot. 15:692183. Input-level fusion of stacked EEG and EMG
              spectrograms (STFT, Hann, 75% overlap; EEG 0.5-40 Hz, EMG 20-450 Hz; each channel resized to 32 x 32
              and min-max scaled per participant and signal type) -> three [3x3 conv, ReLU, 2x2 max-pool, dropout]
              blocks -> two fully connected layers -> score.
  frfnet      Cao et al. (2026), Front. Hum. Neurosci. 20:1885665. EEG: electrode attention + multi-scale dilated
              temporal convolutions with temporal attention pooling. EMG: fatigue-invariant and fatigue-sensitive
              paths with a degradation indicator. Co-attention between modalities and adaptive gating
              (lambda_f = 0.5, gate bounded to [0.1, 0.9]); confidence regulariser lambda_q = 0.01; AdamW, cosine
              schedule, random time masking; trained on 4-s crops, scored on full windows.
  mehmood_dt  Mehmood et al. (2023), Dev. Built Environ. 15: feature-level fusion with a decision tree; depth and leaf
              size chosen on inner validation.
  mlp_*       one-hidden-layer network (32 units, GELU, dropout 0.3); ridge_* ridge regression.
The published models predicted movement or fatigue classes; here each architecture is trained with the pairwise
ranking loss. Settings were fixed in advance, not tuned on held-out participants.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import pickle
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from . import config as V9
from . import ablate_span as AB
from . import run_fusion_x as FX

log = logging.getLogger("run_baselines_lit")
TT = ["mental", "physical"]
MARGIN_SD = 0.6
FEATURE_MODELS = ["ridge_eeg", "ridge_emg", "ridge_early", "mlp_eeg", "mlp_emg", "mlp_early",
                  "mehmood_dt", "mehmood_rf"]
RAW_MODELS = ["tryon_cnn", "frfnet"]
LATE = {"ridge_late": ("ridge_eeg", "ridge_emg"), "mlp_late": ("mlp_eeg", "mlp_emg")}
DETERMINISTIC = {"ridge_eeg", "ridge_emg", "ridge_early"}
LABEL = {
    "ridge_emg": "EMG only (ridge)", "ridge_eeg": "EEG only (ridge)",
    "ridge_early": "Early fusion (ridge, features concatenated)",
    "ridge_late": "Late fusion (ridge, mean of unimodal scores)",
    "mlp_emg": "EMG only (MLP)", "mlp_eeg": "EEG only (MLP)",
    "mlp_early": "Early fusion (MLP, features concatenated)",
    "mlp_late": "Late fusion (MLP, mean of unimodal scores)",
    "raw_emg": "EMG only (EEGNet-style CNN, raw signal)",
    "raw_eeg": "EEG only (EEGNet CNN, raw signal)",
    "raw_early": "Early fusion (CNN, raw signals stacked)",
    "raw_late_mean": "Late fusion (raw CNNs, mean)",
    "tryon_cnn": "Tryon & Trejos (2021) spectrogram CNN fusion",
    "frfnet": "FRFNet (Cao et al. 2026), adapted",
    "mehmood_dt": "Mehmood et al. (2023) feature fusion, decision tree",
    "mehmood_rf": "Mehmood et al. (2023) feature fusion, random forest",
    "span": "SPAN (proposed)",
}
FAMILY = {"ridge_emg": "basic", "ridge_eeg": "basic", "ridge_early": "basic", "ridge_late": "basic",
          "mlp_emg": "basic", "mlp_eeg": "basic", "mlp_early": "basic", "mlp_late": "basic",
          "raw_emg": "basic (raw)", "raw_eeg": "basic (raw)", "raw_early": "basic (raw)",
          "raw_late_mean": "basic (raw)", "tryon_cnn": "literature", "frfnet": "literature",
          "mehmood_dt": "literature", "mehmood_rf": "literature", "span": "proposed"}
ORDER = list(LABEL)
MLP_CFG = dict(hidden=32, dropout=0.3, lr=3e-3, weight_decay=1e-3, epochs=200, batch_pairs=256,
               patience=25, eval_every=2)
RAW_CFG = dict(tryon=dict(steps=400, lr=1e-3, size=32, dropout=0.25),
               frfnet=dict(steps=600, lr=1e-3, width=32, crop_sec=4.0, lam_f=0.5, lam_q=0.01,
                           lam_u=0.1),
               batch_pairs=48, eval_every=10, patience=8, val_windows=3, chunk=32,
               weight_decay=1e-3)


# ================================================================== shared pieces
def inner_split(s_tr, seed, n_inner=5):
    """Same rule and seeding as SPAN: five training participants for inner validation."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(s_tr)
    n_val = int(min(n_inner, max(len(uniq) // 5, 1)))
    val_s = set(rng.choice(uniq, size=n_val, replace=False).tolist())
    is_val = np.array([s in val_s for s in s_tr])
    return np.where(~is_val)[0], np.where(is_val)[0], rng


def pair_acc(sc, pv):
    if not len(pv):
        return np.nan
    a, b = sc[pv[:, 0]], sc[pv[:, 1]]
    return float((a > b).mean() + 0.5 * (a == b).mean())


def zw(v, subj):
    out = np.zeros(len(v))
    for s in np.unique(subj):
        m = subj == s
        out[m] = (v[m] - v[m].mean()) / (v[m].std() + 1e-9)
    return out


def load_target(t, args, cfg9):
    run_dir, cache = Path(getattr(args, f"{t}_run")), Path(getattr(args, f"{t}_cache"))
    df, Xe, frames, ts = AB.load_target(t, run_dir, cache)
    views, vnames = AB.view_list(Xe, frames, cfg9)
    subj = df["participant"].astype(str).to_numpy()
    y = ts["y_true"].to_numpy(float)
    V = [np.nan_to_num(FX.zscore_within(X, subj)).astype(np.float32) for X in views]
    return {"df": df, "subj": subj, "y": y, "V": V, "keys": FX.trial_keys(df),
            "post": df["posture"].astype(str).to_numpy()}


# ================================================================== feature models
def feature_matrix(V, which):
    if which == "emg":
        return V[0]
    if which == "eeg":
        return np.concatenate(V[1:], 1)
    return np.concatenate(V, 1)


def fit_ridge(X, y, tr, te):
    from sklearn.linear_model import RidgeCV
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
    m = RidgeCV(alphas=[1.0, 10.0, 100.0, 1000.0, 10000.0]).fit((X[tr] - mu) / sd, y[tr])
    return m.predict((X[te] - mu) / sd), float(m.alpha_)


def fit_mlp(X, y, subj, tr, te, seed):
    import torch
    nn = torch.nn
    c = MLP_CFG
    fit, val, rng = inner_split(subj[tr], seed)
    fit, val = tr[fit], tr[val]
    pf = AB._pairs_within(y[fit], subj[fit], None)
    pv = AB._pairs_within(y[val], subj[val], None)
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(X.shape[1], c["hidden"]), nn.GELU(), nn.Dropout(c["dropout"]),
                        nn.Linear(c["hidden"], 1))
    opt = torch.optim.AdamW(net.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    Xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
    best, state, bad = -np.inf, None, 0
    for ep in range(c["epochs"]):
        net.train()
        sel = rng.choice(len(pf), size=int(min(c["batch_pairs"], len(pf))), replace=False)
        a, b = fit[pf[sel, 0]], fit[pf[sel, 1]]
        opt.zero_grad()
        loss = torch.nn.functional.softplus(-(net(Xt[a]) - net(Xt[b]))).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if ep % c["eval_every"] == 0:
            net.eval()
            with torch.no_grad():
                acc = pair_acc(net(Xt[val]).squeeze(-1).numpy(), pv)
            if acc > best + 1e-5:
                best, bad = acc, 0
                state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= c["patience"]:
                    break
    if state is not None:
        net.load_state_dict(state)
    net.eval()
    with torch.no_grad():
        return net(Xt[te]).squeeze(-1).numpy(), best


def fit_tree(kind, X, y, subj, tr, te, seed):
    """Decision tree / random forest regression on the concatenated features; depth and leaf
    size chosen by inner-validation pair accuracy, then refitted on all training data."""
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.tree import DecisionTreeRegressor
    fit, val, _ = inner_split(subj[tr], seed)
    fit, val = tr[fit], tr[val]
    pv = AB._pairs_within(y[val], subj[val], None)
    if kind == "mehmood_dt":
        grid = [dict(max_depth=d, min_samples_leaf=l) for d in (3, 5, 8, 12) for l in (5, 20)]
        make = lambda g: DecisionTreeRegressor(random_state=seed, **g)
    else:
        grid = [dict(min_samples_leaf=l, max_depth=d) for l in (3, 10, 30) for d in (None, 8)]
        make = lambda g: RandomForestRegressor(n_estimators=300, max_features="sqrt", n_jobs=1,
                                               random_state=seed, **g)
    best, bg = -np.inf, grid[0]
    for g in grid:
        acc = pair_acc(make(g).fit(X[fit], y[fit]).predict(X[val]), pv)
        if acc > best + 1e-9:
            best, bg = acc, g
    return make(bg).fit(X[tr], y[tr]).predict(X[te]), best


_FW: Dict = {}


def _finit(blob, threads):
    import torch
    torch.set_num_threads(max(int(threads), 1))
    _FW.update(blob)


def _ftask(t, model, seed, s):
    d = _FW[t]
    subj, y = d["subj"], d["y"]
    te, tr = np.where(subj == s)[0], np.where(subj != s)[0]
    which = model.split("_")[1] if model.startswith(("ridge", "mlp")) else "early"
    X = feature_matrix(d["V"], which)
    if model.startswith("ridge"):
        sc, v = fit_ridge(X, y, tr, te)
    elif model.startswith("mlp"):
        sc, v = fit_mlp(X, y, subj, tr, te, int(seed))
    else:
        sc, v = fit_tree(model, X, y, subj, tr, te, int(seed))
    return pd.DataFrame({"target": t, "model": model, "seed": seed, "participant": s,
                         "row": te, "score": sc, "inner_val": v})


def run_feature_models(data, models, seeds, out, jobs):
    part = out / "partial_features.csv"
    done = pd.read_csv(part) if part.exists() else pd.DataFrame()
    have = set(zip(done["target"], done["model"], done["seed"], done["participant"].astype(str))) \
        if len(done) else set()
    todo = []
    for t, d in data.items():
        for m in models:
            for seed in (seeds[:1] if m in DETERMINISTIC else seeds):
                for s in np.unique(d["subj"]):
                    if (t, m, seed, str(s)) not in have:
                        todo.append((t, m, seed, str(s)))
    log.info("feature models %s: %d folds to run (%d done)", models, len(todo), len(have))
    if not todo:
        return
    t0, k = time.time(), 0

    def keep(r):
        nonlocal k
        r.to_csv(part, mode="a", header=not part.exists(), index=False)
        k += 1
        if k % 25 == 0 or k == len(todo):
            el = time.time() - t0
            log.info("feature folds %d/%d | %.1f min, ~%.1f min left", k, len(todo), el / 60,
                     el / k * (len(todo) - k) / 60)

    blob = {t: {"subj": d["subj"], "y": d["y"], "V": d["V"]} for t, d in data.items()}
    if jobs <= 1:
        _finit(blob, os.cpu_count() or 1)
        for x in todo:
            keep(_ftask(*x))
    else:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(max_workers=jobs, mp_context=mp.get_context("spawn"),
                                 initializer=_finit, initargs=(blob, 1)) as ex:
            for fu in as_completed([ex.submit(_ftask, *x) for x in todo]):
                keep(fu.result())


# ================================================================== raw-signal comparators
def spectrogram_cache(blob, keys, out, size, part_of):
    """Per window: stacked log-power spectrograms [C_eeg + C_emg, size, size], min-max scaled
    to [0, 1] per participant and signal type (as in Tryon & Trejos 2021). Label-free."""
    import torch
    from scipy.signal import stft
    f = out / f"spectrograms_{size}_dec{blob['emg_decim']}.pkl"
    if f.exists():
        c = pickle.load(f.open("rb"))
        if set(keys) <= set(c["data"]):
            return c
    fe, fm = blob["fs_e"], blob["fs_m"]
    ne = int(round(0.5 * fe))
    nm = int(round(0.3 * fm))
    band_e, band_m = (0.5, 40.0), (20.0, min(450.0, 0.95 * fm / 2))

    def spec(x, fs, nper, band):                      # x [W, T, C] -> [W, C, size, size]
        fr, _, Z = stft(np.swapaxes(x.astype(np.float32), 1, 2), fs=fs, nperseg=nper,
                        noverlap=int(nper * 0.75), window="hann", axis=-1)
        keep = (fr >= band[0]) & (fr <= band[1])
        P = np.log1p(np.abs(Z[:, :, keep, :]) ** 2)
        W, C, Fq, Tq = P.shape
        r = torch.nn.functional.interpolate(torch.from_numpy(P.reshape(W * C, 1, Fq, Tq)),
                                            size=(size, size), mode="bilinear",
                                            align_corners=False)
        return r.numpy().reshape(W, C, size, size)

    data = {}
    for k in keys:
        if k not in blob["data"]:
            continue
        e, m = blob["data"][k]
        data[k] = [spec(e, fe, ne, band_e), spec(m, fm, nm, band_m)]
    # min-max per participant and signal type
    part = {}
    for k in data:
        part.setdefault(part_of[k], []).append(k)
    for p, ks in part.items():
        for j in (0, 1):
            lo = min(float(data[k][j].min()) for k in ks)
            hi = max(float(data[k][j].max()) for k in ks)
            for k in ks:
                data[k][j] = (data[k][j] - lo) / (hi - lo + 1e-9)
    data = {k: np.concatenate(v, 1).astype(np.float16) for k, v in data.items()}
    c = {"data": data, "size": size}
    pickle.dump(c, f.open("wb"), protocol=4)
    log.info("spectrograms: %d trials -> %s", len(data), f)
    return c


def make_tryon(C, size, p):
    import torch
    nn = torch.nn

    class Tryon(nn.Module):
        def __init__(self):
            super().__init__()
            layers, ch = [], [C, 16, 32, 64]
            for a, b in zip(ch[:-1], ch[1:]):              # valid padding, as in the paper
                layers += [nn.Conv2d(a, b, 3), nn.ReLU(), nn.MaxPool2d(2), nn.Dropout(p)]
            self.body = nn.Sequential(*layers)
            with torch.no_grad():
                n = self.body(torch.zeros(1, C, size, size)).numel()
            self.fc = nn.Sequential(nn.Flatten(), nn.Linear(n, 64), nn.ReLU(), nn.Dropout(p),
                                    nn.Linear(64, 32), nn.ReLU(), nn.Dropout(p), nn.Linear(32, 1))

        def forward(self, x):
            return {"score": self.fc(self.body(x)).squeeze(-1)}
    return Tryon()


def make_frfnet(Ce, Cm, c):
    import torch
    nn, F = torch.nn, torch.nn.functional
    W = c["width"]

    class TBlock(nn.Module):
        """Dilated temporal convolution, BN, ELU, sample-specific channel scaling, residual."""
        def __init__(self, cin, cout, d, k=7):
            super().__init__()
            self.conv = nn.Conv1d(cin, cout, k, dilation=d, padding=d * (k - 1) // 2)
            self.bn = nn.BatchNorm1d(cout)
            r = max(cout // 4, 4)
            self.se = nn.Sequential(nn.Linear(cout, r), nn.ReLU(), nn.Linear(r, cout), nn.Sigmoid())
            self.res = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()

        def forward(self, x):
            h = F.elu(self.bn(self.conv(x)))
            return h * self.se(h.mean(-1)).unsqueeze(-1) + self.res(x)

    class TAPool(nn.Module):                               # temporal attention pooling
        def __init__(self, ch):
            super().__init__()
            self.a = nn.Conv1d(ch, 1, 1)

        def forward(self, h):
            w = torch.softmax(self.a(h), dim=-1)
            return (h * w).sum(-1)

    class FRF(nn.Module):
        def __init__(self):
            super().__init__()
            # EEG: electrode attention + three dilated branches (MS-ATCN)
            self.el = nn.Linear(Ce, Ce)
            self.pre_e = nn.AvgPool1d(2)
            self.br = nn.ModuleList([nn.Sequential(TBlock(Ce, W, d[0]), TBlock(W, W, d[1]),
                                                   TBlock(W, W, d[2]))
                                     for d in ((1, 2, 4), (2, 4, 8), (4, 8, 16))])
            self.tp = nn.ModuleList([TAPool(W) for _ in range(3)])
            self.bw = nn.Linear(3 * W, 3)
            # EMG: dual path (DP-FDE)
            self.pre_m = nn.AvgPool1d(4)
            self.inv = nn.Sequential(TBlock(Cm, W, 1), TBlock(W, W, 2), TBlock(W, W, 4))
            self.tp_m = TAPool(W)
            self.gamma = nn.Parameter(torch.full((W,), 3.0))
            self.sens = nn.Sequential(nn.Conv1d(Cm, 16, 1), nn.Conv1d(16, 16, 7, padding=3))
            self.register_buffer("e_ref", torch.tensor(0.0))
            self.register_buffer("e_seen", torch.tensor(0.0))
            # co-attention and adaptive gating (DW-AGF)
            self.lnE, self.lnM = nn.LayerNorm(2 * W), nn.LayerNorm(2 * W)
            self.gE, self.gM = nn.Linear(2 * W, W), nn.Linear(2 * W, W)
            self.cE = nn.Sequential(nn.Linear(W, 64), nn.ReLU(), nn.Linear(64, 1))
            self.cM = nn.Sequential(nn.Linear(W, 64), nn.ReLU(), nn.Linear(64, 1))
            self.g0 = nn.Linear(2 * W, 1)
            self.uE, self.uM = nn.Linear(W, 1), nn.Linear(W, 1)
            self.head = nn.Sequential(nn.Linear(W, 32), nn.GELU(), nn.Dropout(0.3), nn.Linear(32, 1))

        def forward(self, e, m):                         # e [N, Ce, Te], m [N, Cm, Tm]
            e = e * torch.sigmoid(self.el(e.std(-1))).unsqueeze(-1)
            e = self.pre_e(e)
            seqs = [b(e) for b in self.br]
            pooled = [p(s) for p, s in zip(self.tp, seqs)]
            w = torch.softmax(self.bw(torch.cat(pooled, 1)), 1)
            hE = sum(w[:, i:i + 1] * pooled[i] for i in range(3))
            sE = sum(w[:, i:i + 1, None] * seqs[i] for i in range(3))
            mi = (m - m.mean(-1, keepdim=True)) / (m.std(-1, keepdim=True) + 1e-5)
            sM = self.inv(self.pre_m(mi))
            hM = F.normalize(self.tp_m(sM), dim=-1) * self.gamma
            en = torch.log(self.sens(m - m.mean(-1, keepdim=True)).pow(2).mean(dim=(1, 2)) + 1e-6)
            if self.training:                            # reference energy of the training data
                with torch.no_grad():
                    bm = en.mean()
                    self.e_ref.copy_(bm if self.e_seen < 0.5 else 0.99 * self.e_ref + 0.01 * bm)
                    self.e_seen.fill_(1.0)
            d = F.relu(1.0 - torch.exp(en - self.e_ref))  # 0 at/above reference, -> 1 as energy falls
            stE = self.lnE(torch.cat([sE.amax(-1), sE.std(-1)], 1))
            stM = self.lnM(torch.cat([sM.amax(-1), sM.std(-1)], 1))
            hE2 = hE + hE * torch.sigmoid(self.gM(stM))  # EMG statistics modulate EEG features
            hM2 = hM + hM * torch.sigmoid(self.gE(stE))  # EEG statistics modulate EMG features
            cE, cM = torch.sigmoid(self.cE(hE2)), torch.sigmoid(self.cM(hM2))
            g = torch.sigmoid(self.g0(torch.cat([hE2, hM2], 1)))
            gE = g * cE / (g * cE + (1 - g) * cM + 1e-6)
            gE = torch.clamp(gE + c["lam_f"] * d.unsqueeze(-1), 0.1, 0.9)
            fused = gE * hE2 + (1 - gE) * hM2
            return {"score": self.head(fused).squeeze(-1), "cE": cE.squeeze(-1),
                    "cM": cM.squeeze(-1), "uE": self.uE(hE2).squeeze(-1),
                    "uM": self.uM(hM2).squeeze(-1), "wE": gE.squeeze(-1)}
    return FRF()


def time_mask(x, rng, frac=0.1, p=0.5):
    x = x.copy()
    L = x.shape[1]
    w = max(int(L * frac), 1)
    for i in range(len(x)):
        if rng.random() < p:
            a = int(rng.integers(0, max(L - w, 1)))
            x[i, a:a + w] = 0
    return x


def train_raw_model(kind, D, S, tr, te, y, subj, seed, device):
    """Pairwise ranking on trials; a trial is represented by one random window (Tryon) or a
    random 4-s crop of a random window (FRFNet) per step; trial score at test = mean of the
    window scores over all its windows. Early stopping on inner-validation pair accuracy."""
    import torch
    Fn = torch.nn.functional
    rc = RAW_CFG
    c = rc["tryon" if kind == "tryon_cnn" else "frfnet"]
    fit, val, rng = inner_split(subj[tr], seed)
    fit, val = tr[fit], tr[val]
    pf = AB._pairs_within(y[fit], subj[fit], None)
    pv = AB._pairs_within(y[val], subj[val], None)
    torch.manual_seed(seed)
    if kind == "tryon_cnn":
        net = make_tryon(S[0].shape[1], c["size"], c["dropout"]).to(device)
    else:
        net = make_frfnet(D.Ce, D.Cm, c).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=c["lr"], weight_decay=rc["weight_decay"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=c["steps"]) \
        if kind == "frfnet" else None
    t2 = lambda x: torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(device)

    def batch(trials, train):
        if kind == "tryon_cnn":
            return (t2(np.stack([S[t][int(rng.integers(0, len(S[t])))] for t in trials])),)
        E, M = D.crops(trials, rng, c["crop_sec"])
        if train:
            E, M = time_mask(E, rng), time_mask(M, rng)
        return t2(np.swapaxes(E, 1, 2)), t2(np.swapaxes(M, 1, 2))

    def scores(trials, max_w=None):
        net.eval()
        items = []
        for i, t in enumerate(trials):
            nw = len(S[t]) if kind == "tryon_cnn" else len(D.E[t])
            ws = range(nw) if not max_w or nw <= max_w else \
                np.unique(np.linspace(0, nw - 1, max_w).round().astype(int))
            items += [(i, w) for w in ws]
        tot, cnt = np.zeros(len(trials)), np.zeros(len(trials))
        with torch.no_grad():
            for a in range(0, len(items), rc["chunk"]):
                part = items[a:a + rc["chunk"]]
                if kind == "tryon_cnn":
                    o = net(t2(np.stack([S[trials[i]][w] for i, w in part])))
                else:
                    o = net(t2(np.swapaxes(np.stack([D.E[trials[i]][w] for i, w in part]), 1, 2)),
                            t2(np.swapaxes(np.stack([D.M[trials[i]][w] for i, w in part]), 1, 2)))
                for (i, _), v in zip(part, o["score"].cpu().numpy()):
                    tot[i] += v
                    cnt[i] += 1
        return tot / np.maximum(cnt, 1)

    if len(pf) < 20:
        return np.zeros(len(te)), np.nan
    best, state, bad = -np.inf, None, 0
    for step in range(c["steps"]):
        net.train()
        sel = rng.choice(len(pf), size=int(min(rc["batch_pairs"], len(pf))), replace=False)
        rows = np.unique(np.concatenate([pf[sel, 0], pf[sel, 1]]))
        pos = {int(r): k for k, r in enumerate(rows)}
        ii = torch.tensor([pos[int(a)] for a in pf[sel, 0]], device=device)
        jj = torch.tensor([pos[int(b)] for b in pf[sel, 1]], device=device)
        opt.zero_grad()
        o = net(*batch(fit[rows], True))
        loss = Fn.softplus(-(o["score"][ii] - o["score"][jj])).mean()
        if kind == "frfnet":
            for u, cf in (("uE", "cE"), ("uM", "cM")):
                du = o[u][ii] - o[u][jj]
                loss = loss + c["lam_u"] * Fn.softplus(-du).mean()
                ok = (du.detach() > 0).float()
                conf = 0.5 * (o[cf][ii] + o[cf][jj]).clamp(1e-4, 1 - 1e-4)
                loss = loss + c["lam_q"] * Fn.binary_cross_entropy(conf, ok)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if sch is not None:
            sch.step()
        if (step + 1) % rc["eval_every"] == 0 and len(pv) >= 10:
            acc = pair_acc(scores(val, rc["val_windows"]), pv)
            if acc > best + 1e-5:
                best, bad = acc, 0
                state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= rc["patience"]:
                    break
    if state is not None:
        net.load_state_dict(state)
    return scores(te), float(best)


_RW: Dict = {}


def _rinit(raw_file, spec_file, keys, y, subj, threads):
    import torch
    torch.set_num_threads(max(int(threads), 1))
    blob = pickle.load(open(raw_file, "rb"))
    _RW.update(D=FX.RawData(blob, keys), y=y, subj=subj, S=None)
    if spec_file:
        sc = pickle.load(open(spec_file, "rb"))
        _RW["S"] = [sc["data"][k].astype(np.float32) for k in keys]
    del blob


def _rtask(t, m, seed, s, idx, device):
    subj, y = _RW["subj"], _RW["y"]
    te, tr = np.where(subj == s)[0], np.where(subj != s)[0]
    t1 = time.time()
    scv, bv = train_raw_model(m, _RW["D"], _RW["S"], tr, te, y, subj, int(seed), device)
    return pd.DataFrame({"target": t, "model": m, "seed": seed, "participant": str(s),
                         "row": idx[te], "score": scv, "inner_val": bv}), time.time() - t1


def run_raw_models(t, d, models, seeds, args, cfg9, out, device):
    import torch
    raw_dir = Path(args.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    blob = FX.build_raw(list(d["keys"]), argparse.Namespace(
        manifest=args.manifest, emg_decim=args.emg_decim, no_cache=False), cfg9, raw_dir)
    raw_file = raw_dir / f"raw_signals_emgdec{blob['emg_decim']}.pkl"
    have = np.array([k in blob["data"] for k in d["keys"]])
    if not have.all():
        log.warning("[%s] %d trials have no raw signal; they get a neutral score",
                    t, int((~have).sum()))
    idx = np.where(have)[0]
    keys = d["keys"][have]
    spec_file = ""
    if "tryon_cnn" in models:
        spectrogram_cache(blob, list(keys), out, RAW_CFG["tryon"]["size"],
                          dict(zip(keys, d["subj"][have])))
        spec_file = str(out / f"spectrograms_{RAW_CFG['tryon']['size']}_dec{blob['emg_decim']}.pkl")
    y, subj = d["y"][have], d["subj"][have]
    del blob
    part = out / "partial_raw.csv"
    done = pd.read_csv(part) if part.exists() else pd.DataFrame()
    dk = set(zip(done["target"], done["model"], done["seed"], done["participant"].astype(str))) \
        if len(done) else set()
    dk = {x for x in dk if x[0] == t and x[1] in models}
    todo = [(t, m, seed, str(s)) for m in models for seed in seeds for s in np.unique(subj)
            if (t, m, seed, str(s)) not in dk]
    log.info("[%s] raw-signal models %s: %d folds to run (%d done) | %d process(es)", t, models,
             len(todo), len(dk), max(args.raw_jobs, 1))
    t0, k = time.time(), 0

    def keep(res):
        nonlocal k
        r, sec = res
        r.to_csv(part, mode="a", header=not part.exists(), index=False)
        k += 1
        log.info("[%s] %-9s seed %s %s: inner-val %.3f (%.0f s) | %d/%d, %.0f min total", t,
                 r["model"].iloc[0], r["seed"].iloc[0], r["participant"].iloc[0],
                 r["inner_val"].iloc[0], sec, k, len(todo), (time.time() - t0) / 60)

    if not todo:
        return
    if args.raw_jobs <= 1:
        _rinit(raw_file, spec_file, keys, y, subj, args.threads or (os.cpu_count() or 1))
        for x in todo:
            keep(_rtask(*x, idx, device))
    else:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor, as_completed
        thr = args.threads or max((os.cpu_count() or 2) // args.raw_jobs, 1)
        with ProcessPoolExecutor(max_workers=args.raw_jobs, mp_context=mp.get_context("spawn"),
                                 initializer=_rinit,
                                 initargs=(raw_file, spec_file, keys, y, subj, thr)) as ex:
            for fu in as_completed([ex.submit(_rtask, *x, idx, device) for x in todo]):
                keep(fu.result())


# ================================================================== assembly and report
def assemble(data, out):
    parts = [pd.read_csv(f) for f in (out / "partial_features.csv", out / "partial_raw.csv")
             if f.exists()]
    if not parts:
        return {}
    P = pd.concat(parts)
    S = {}
    for t, d in data.items():
        n, subj = len(d["y"]), d["subj"]
        sc = {}
        for m, g in P[P["target"] == t].groupby("model"):
            v = np.full(n, np.nan)
            mean = g.groupby("row")["score"].mean()
            v[mean.index.to_numpy(int)] = mean.to_numpy()
            for s in np.unique(subj):                    # missing trials: neutral within person
                mk = (subj == s) & ~np.isfinite(v)
                if mk.any():
                    v[mk] = np.nanmedian(v[subj == s]) if np.isfinite(v[subj == s]).any() else 0.0
            sc[m] = v
        for late, (a, b) in LATE.items():
            if a in sc and b in sc:
                sc[late] = 0.5 * (zw(sc[a], subj) + zw(sc[b], subj))
        S[t] = sc
        td = out / t
        td.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"participant": subj, "trial_key": d["keys"], "posture": d["post"],
                      "trial_index": d["df"]["trial_index"].to_numpy(float), "y_true": d["y"],
                      **{f"score__{m}": v for m, v in sc.items()}}).to_csv(
            td / "scores_baselines.csv", index=False)
    return S


def per_participant(y, s, subj, k=MARGIN_SD):
    thr = k * float(np.std(y))
    out = {}
    for p in np.unique(subj):
        i = np.where(subj == p)[0]
        a, b = np.nonzero(y[i][:, None] - y[i][None, :] >= thr)
        if len(a) >= 3:
            out[p] = float(np.mean((s[i][a] > s[i][b]) + 0.5 * (s[i][a] == s[i][b])))
    return out


def boot(v, n=10000, seed=0):
    v = np.asarray(v, float)
    b = v[np.random.default_rng(seed).integers(0, len(v), (n, len(v)))].mean(1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def holm(p):
    p = np.asarray(p, float)
    o, adj, run = np.argsort(p), np.empty(len(p)), 0.0
    for k, i in enumerate(o):
        run = max(run, (len(p) - k) * p[i])
        adj[i] = min(run, 1.0)
    return adj


def report(data, S, args, out):
    from scipy.stats import spearmanr, wilcoxon
    rows = []
    for t, d in data.items():
        y, subj, keys = d["y"], d["subj"], d["keys"]
        sc = dict(S.get(t, {}))
        if args.raw_scores_dir:                          # EEGNet baselines from run_fusion_x
            f = Path(args.raw_scores_dir) / t / "scores_raw.csv"
            if f.exists():
                R = pd.read_csv(f)
                if len(R) == len(y) and np.allclose(R["y_true"].to_numpy(float), y):
                    for m in ("raw_eeg", "raw_emg", "raw_early", "raw_late_mean"):
                        if f"score__{m}" in R:
                            sc[m] = R[f"score__{m}"].to_numpy(float)
                else:
                    log.warning("[%s] %s does not match these trials; skipped", t, f)
        if args.span_scores:
            J = pd.read_csv(args.span_scores)
            col = f"score__{args.span_column}__{t}"
            if col in J and "trial_key" in J:
                pos = dict(zip(J["trial_key"].astype(str), J[col]))
                v = np.array([pos.get(str(k), np.nan) for k in keys], float)
                if np.isfinite(v).mean() > 0.95:
                    sc["span"] = np.where(np.isfinite(v), v, np.nanmedian(v))
            else:
                log.warning("SPAN column %s (with trial_key) not found in %s", col, args.span_scores)
        ref = per_participant(y, sc["span"], subj) if "span" in sc else None
        zy = zw(y, subj)
        trow = []
        for m in [x for x in ORDER if x in sc]:
            s = sc[m]
            pp = per_participant(y, s, subj)
            v = np.array(list(pp.values()))
            lo, hi = boot(v)
            zs = zw(s, subj)
            rec = {"target": t, "model": m, "label": LABEL[m], "family": FAMILY[m],
                   "auroc": v.mean(), "ci_lo": lo, "ci_hi": hi, "median": float(np.median(v)),
                   "min": v.min(), "max": v.max(), "n_above_0.5": int((v > 0.5).sum()),
                   "n_at_least_0.8": int((v >= 0.8).sum()), "n_participants": len(v),
                   "spearman": float(np.nanmean([spearmanr(s[subj == p], y[subj == p])[0]
                                                 for p in np.unique(subj)])),
                   "rmse_z": float(np.sqrt(np.mean((zs - zy) ** 2))),
                   "auroc_gap_1.5sd": float(np.mean(list(per_participant(y, s, subj, 1.5).values())))}
            if ref is not None and m != "span":
                ks = sorted(set(pp) & set(ref))
                dd = np.array([pp[k] - ref[k] for k in ks])
                dl, dh = boot(dd)
                rec.update(diff_vs_span=dd.mean(), diff_lo=dl, diff_hi=dh,
                           p=float(wilcoxon(dd).pvalue) if np.any(dd != 0) else 1.0,
                           n_better=int((dd > 0).sum()), n_worse=int((dd < 0).sum()))
            trow.append(rec)
        ps = [i for i, r in enumerate(trow) if "p" in r]
        if ps:
            for i, a in zip(ps, holm([trow[i]["p"] for i in ps])):
                trow[i]["p_holm"] = float(a)
        rows += trow
    M = pd.DataFrame(rows)
    M.to_csv(out / "baselines_metrics.csv", index=False)
    f3 = lambda x: "—" if x is None or not np.isfinite(x) else f"{x:.3f}"
    L = ["# Baselines and literature comparators", "",
         "Same folds, inner validation, pairs (>= 0.6 SD) and seeds as SPAN. Δ = model − SPAN "
         "(participant-paired; bootstrap 95% CI; Wilcoxon p, Holm-adjusted within target).", ""]
    for t in TT:
        g = M[M["target"] == t]
        if not len(g):
            continue
        L += [f"## {t.capitalize()} fatigue", "",
              "| Model | family | AUROC [95% CI] | Δ vs SPAN [95% CI] | p (Holm) | better/worse | "
              "median (range) | > 0.5 / ≥ 0.8 | ρ̄ | RMSE (z) | AUROC gap ≥ 1.5 SD |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in g.iterrows():
            dv = r.get("diff_vs_span", np.nan)
            ds = "—" if not np.isfinite(dv) else f"{dv:+.3f} [{r['diff_lo']:+.3f}, {r['diff_hi']:+.3f}]"
            bw = "—" if not np.isfinite(dv) else f"{int(r['n_better'])}/{int(r['n_worse'])}"
            L.append(f"| {r['label']} | {r['family']} | {f3(r['auroc'])} [{f3(r['ci_lo'])}, "
                     f"{f3(r['ci_hi'])}] | {ds} | {f3(r.get('p_holm', np.nan))} | {bw} | "
                     f"{f3(r['median'])} ({f3(r['min'])}–{f3(r['max'])}) | "
                     f"{int(r['n_above_0.5'])} / {int(r['n_at_least_0.8'])} | {f3(r['spearman'])} | "
                     f"{f3(r['rmse_z'])} | {f3(r['auroc_gap_1.5sd'])} |")
        L.append("")
    (out / "baselines_results.md").write_text("\n".join(L), encoding="utf-8")
    log.info("report -> %s", out / "baselines_results.md")


# ================================================================== driver
def main(argv=None) -> int:
    ap = argparse.ArgumentParser("run_baselines_lit")
    ap.add_argument("--models", default=",".join(FEATURE_MODELS + RAW_MODELS))
    ap.add_argument("--targets", default="mental,physical")
    ap.add_argument("--seeds", default="1337,1338,1339")
    ap.add_argument("--out-dir", default="./baselines_lit")
    ap.add_argument("--mental-run", default="./span_mental")
    ap.add_argument("--mental-cache", default="./mental_features.pkl")
    ap.add_argument("--physical-run", default="./span_physical")
    ap.add_argument("--physical-cache", default="./physical_features.pkl")
    ap.add_argument("--raw-dir", default="./fusion_x",
                    help="folder with run_fusion_x's raw_signals_emgdec<q>.pkl")
    ap.add_argument("--manifest", default="", help="only needed if the raw cache must be built")
    ap.add_argument("--emg-decim", type=int, default=3)
    ap.add_argument("--span-scores", default="",
                    help="scores file of the proposed SPAN with trial_key, e.g. scores_joint.csv")
    ap.add_argument("--span-column", default="joint",
                    help="model name in --span-scores columns score__<name>__<target>")
    ap.add_argument("--raw-scores-dir", default="",
                    help="run_fusion_x output folder, to add its EEGNet baselines to the report")
    ap.add_argument("--jobs", type=int, default=0, help="parallel processes for feature models")
    ap.add_argument("--threads", type=int, default=0, help="torch threads per raw-model process")
    ap.add_argument("--raw-jobs", type=int, default=1,
                    help="parallel processes for tryon_cnn / frfnet (each loads the raw-signal "
                         "cache, ~0.5 GB); e.g. 6 on a 24-core machine")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda")
    ap.add_argument("--raw-steps", type=int, default=0,
                    help="override the training steps of tryon_cnn and frfnet (0 = defaults)")
    ap.add_argument("--rerun", action="store_true", help="discard partial results and start over")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, datefmt="%H:%M:%S",
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if args.rerun:
        for f in out.glob("partial_*.csv"):
            f.unlink()
    if args.raw_steps > 0:
        RAW_CFG["tryon"]["steps"] = RAW_CFG["frfnet"]["steps"] = args.raw_steps
    cfg9 = V9.make_config()
    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    bad = [m for m in models if m not in FEATURE_MODELS + RAW_MODELS]
    if bad:
        log.error("unknown model(s) %s; choose from %s", bad, FEATURE_MODELS + RAW_MODELS)
        return 2
    data = {t: load_target(t, args, cfg9) for t in targets}
    for t, d in data.items():
        log.info("[%s] %d trials, %d participants, views %s", t, len(d["y"]),
                 len(np.unique(d["subj"])), [v.shape[1] for v in d["V"]])
    json.dump({"models": models, "seeds": seeds, "mlp": MLP_CFG, "raw": RAW_CFG,
               "margin_sd": MARGIN_SD, "emg_decim": args.emg_decim},
              open(out / "run_config.json", "w"), indent=2)
    if not args.report_only:
        fm = [m for m in models if m in FEATURE_MODELS]
        if fm:
            jobs = args.jobs if args.jobs > 0 else max((os.cpu_count() or 2) - 1, 1)
            run_feature_models(data, fm, seeds, out, jobs)
        rm = [m for m in models if m in RAW_MODELS]
        if rm:
            import torch
            device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" \
                else args.device
            log.info("raw-signal models %s on %s", rm, device)
            for t, d in data.items():
                run_raw_models(t, d, rm, seeds, args, cfg9, out, device)
    S = assemble(data, out)
    report(data, S, args, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
