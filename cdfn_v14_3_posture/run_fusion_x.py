"""Earlier fusion experiments: raw-signal baselines at each fusion level and SPAN-X (not a pipeline
stage).

Stage 3 uses build_raw and RawData: the conditioned raw-signal cache of the raw-signal baselines
(fusion_x/raw_signals_emgdec3.pkl; EMG decimated by 3). Other modules use its shared helpers (zscore_within, _grl
gradient reversal, trial_keys, muscle tokens).
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import pickle
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from . import config as V9
from . import ablate_span as AB
from . import run_span_v2 as R2

log = logging.getLogger("cdfn_v9.run_fusion_x")

TARGETS = ["mental", "physical"]
SPANX_VARIANTS = ["span", "span_cont", "spanx", "spanx_xattn", "spanx_bilinear",
                  "spanx_scratch", "eeg_only", "emg_only"]
RAW_VARIANTS = ["raw_eeg", "raw_emg", "raw_early", "raw_mid"]
LATE_KINDS = ["mean", "weighted", "select"]
STAGE2_OFFSET = 7919
INTERACTION_MODELS = ["span", "span_cont", "spanx", "spanx_xattn", "spanx_bilinear",
                      "spanx_scratch"]

RAW_DEFAULTS = dict(
    F1=8, D=2, F2=16,          # EEGNet filter counts
    k_eeg=32,                  # temporal kernel, EEG branch (0.25 s at 128 Hz)
    k_emg=32,                  # temporal kernel, EMG branch (~76 ms at 420 Hz)
    k_early=64,                # temporal kernel, stacked input (~150 ms at 420 Hz)
    dropout=0.25, hidden=32,
    lr=1e-3, weight_decay=1e-3,
    steps=300, batch_pairs=48, crop_sec=4.0,
    eval_every=10, patience=6, val_windows=3, chunk=64,
)

LABEL = {
    "EMG_only": "EMG only (ridge, features)",
    "Head_direct": "EEG only (ridge, features)",
    "eeg_only": "EEG only (SPAN network, features)",
    "emg_only": "EMG only (SPAN network, features)",
    "raw_eeg": "EEG only (CNN, raw signal)",
    "raw_emg": "EMG only (CNN, raw signal)",
    "raw_early": "Data-level fusion (CNN, raw signals stacked)",
    "raw_mid": "Feature-level fusion (CNN, two branches)",
    "EarlyFusion": "Feature-level fusion (ridge, features concatenated)",
    "Fusion_intermediate": "Feature-level fusion (ridge + EMG x theta terms)",
    "LateFusion": "Decision-level fusion (ridge, mean)",
    "raw_late_mean": "Decision-level fusion (raw CNNs, mean)",
    "raw_late_weighted": "Decision-level fusion (raw CNNs, validation-weighted)",
    "raw_late_select": "Decision-level fusion (raw CNNs, pick better modality)",
    "span_late_mean": "Decision-level fusion (SPAN networks, mean)",
    "span_late_weighted": "Decision-level fusion (SPAN networks, validation-weighted)",
    "span_late_select": "Decision-level fusion (SPAN networks, pick better modality)",
    "cond_only": "Condition only (no physiology)",
    "span": "SPAN",
    "span_cont": "SPAN, continued training (control)",
    "spanx": "SPAN-X (cross-modal attention + bilinear interaction)",
    "spanx_xattn": "SPAN-X, cross-modal attention only",
    "spanx_bilinear": "SPAN-X, bilinear interaction only",
    "spanx_scratch": "SPAN-X, one-stage training from scratch",
}
LEVEL = {
    "EMG_only": ("unimodal", "features"), "Head_direct": ("unimodal", "features"),
    "eeg_only": ("unimodal", "features"), "emg_only": ("unimodal", "features"),
    "raw_eeg": ("unimodal", "raw signal"), "raw_emg": ("unimodal", "raw signal"),
    "raw_early": ("data-level (early)", "raw signal"),
    "raw_mid": ("feature-level", "raw signal"),
    "EarlyFusion": ("feature-level", "features"),
    "Fusion_intermediate": ("feature-level", "features"),
    "LateFusion": ("decision-level (late)", "features"),
    "raw_late_mean": ("decision-level (late)", "raw signal"),
    "raw_late_weighted": ("decision-level (late)", "raw signal"),
    "raw_late_select": ("decision-level (late)", "raw signal"),
    "span_late_mean": ("decision-level (late)", "features"),
    "span_late_weighted": ("decision-level (late)", "features"),
    "span_late_select": ("decision-level (late)", "features"),
    "cond_only": ("none", "posture + exo labels"),
    "span": ("feature-level, view attention", "features"),
    "span_cont": ("feature-level, view attention", "features"),
    "spanx": ("feature-level, cross-modal interaction", "features"),
    "spanx_xattn": ("feature-level, cross-modal attention", "features"),
    "spanx_bilinear": ("feature-level, bilinear interaction", "features"),
    "spanx_scratch": ("feature-level, cross-modal interaction", "features"),
}
ORDER = ["cond_only", "EMG_only", "Head_direct", "emg_only", "eeg_only", "raw_emg", "raw_eeg",
         "raw_early", "raw_mid", "EarlyFusion", "Fusion_intermediate",
         "LateFusion", "span_late_mean", "span_late_weighted", "span_late_select",
         "raw_late_mean", "raw_late_weighted", "raw_late_select",
         "span", "span_cont", "spanx", "spanx_xattn", "spanx_bilinear", "spanx_scratch"]
V2_BASELINES = ["EMG_only", "Head_direct", "EarlyFusion", "LateFusion",
                "Fusion_intermediate", "cond_only"]


# ================================================================== small helpers
def zscore_within(X: np.ndarray, subj: np.ndarray) -> np.ndarray:
    """Per-participant, label-free standardisation (as span_run)."""
    Z = np.nan_to_num(np.asarray(X, float)).copy()
    for s in np.unique(subj):
        m = subj == s
        Z[m] = (Z[m] - Z[m].mean(0)) / (Z[m].std(0) + 1e-8)
    return np.nan_to_num(Z)


def trial_keys(df: pd.DataFrame) -> np.ndarray:
    """npz file name (participant, posture, condition, trial); row label for synthetic."""
    if "npz_file" in df.columns and df["npz_file"].notna().all():
        return np.array([Path(str(f)).name for f in df["npz_file"]])
    if "_row" in df.columns:
        return df["_row"].astype(str).to_numpy()
    return np.array([str(i) for i in df.index])


def muscle_index(cols) -> Tuple[np.ndarray, List[str], List[Tuple[str, str]]]:
    """EMG columns are '<descriptor>_c<k>__<summary>'; map them to [channel, feature]."""
    pat = re.compile(r"^(.*)_c(\d+)__(.*)$")
    by, keys, chans = {}, set(), set()
    for j, c in enumerate(cols):
        m = pat.match(str(c))
        if m:
            k, ch = (m.group(1), m.group(3)), int(m.group(2))
            by[(ch, k)] = j
            keys.add(k)
            chans.add(ch)
    chans, keys = sorted(chans), sorted(keys)
    if len(chans) < 2:
        raise SystemExit("could not find per-channel EMG columns ('..._c<k>__...'); "
                         "SPAN-X needs them to build muscle tokens")
    idx = np.full((len(chans), len(keys)), -1, dtype=int)
    for a, ch in enumerate(chans):
        for b, k in enumerate(keys):
            idx[a, b] = by.get((ch, k), -1)
    return idx, [f"c{ch}" for ch in chans], keys


def muscle_tokens(V0: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Normalised EMG view [n, F] -> [n, channels, features]; absent columns = 0 (= mean)."""
    M = V0[:, np.maximum(idx, 0)]
    return np.where(idx[None] >= 0, M, 0.0).astype(np.float32)


def within_z(v: np.ndarray) -> np.ndarray:
    return (v - v.mean()) / (v.std() + 1e-9)


def late_fuse(sa, sb, va: Dict[str, float], vb: Dict[str, float], subj, kind) -> np.ndarray:
    """Decision-level fusion of two separately trained models. va/vb: inner-validation
    AUROC of each model in the fold where that participant was held out."""
    out = np.zeros(len(sa))
    for s in np.unique(subj):
        m = subj == s
        za, zb = within_z(sa[m]), within_z(sb[m])
        a, b = va.get(str(s), 0.5), vb.get(str(s), 0.5)
        if kind == "mean":
            out[m] = 0.5 * (za + zb)
        elif kind == "weighted":
            wa, wb = max(a - 0.5, 0.0), max(b - 0.5, 0.0)
            if wa + wb <= 0:
                wa = wb = 1.0
            out[m] = (wa * za + wb * zb) / (wa + wb)
        else:
            out[m] = za if a >= b else zb
    return out


# ================================================================== torch pieces
_GRL = None


def _grl():
    global _GRL
    if _GRL is None:
        torch = AB._torch()

        class GradReverse(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, lamb):
                ctx.lamb = lamb
                return x.view_as(x)

            @staticmethod
            def backward(ctx, g):
                return -ctx.lamb * g, None
        _GRL = GradReverse
    return _GRL


def make_spanx(base, mode: str, n_mus: int, f_mus: int, cfg: Dict):
    """Wrap a trained (or fresh) SPAN network. mode: 'cont' (no interaction), 'xattn'
    (bidirectional cross-modal attention), 'bilinear'. Every new output projection starts
    at zero, so at creation the wrapper computes exactly what `base` computes."""
    torch = AB._torch()
    nn = torch.nn
    GRL = _grl()
    d = cfg["embed_dim"]

    class XAttn(nn.Module):
        """Queries from one modality's tokens, keys/values from the other's."""
        def __init__(self):
            super().__init__()
            self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))
            nn.init.zeros_(self.o.weight)
            nn.init.zeros_(self.o.bias)

        def forward(self, A, B):
            att = torch.softmax(self.q(A) @ self.k(B).transpose(1, 2) / d ** 0.5, dim=-1)
            return self.o(att @ self.v(B)), att

    class SpanX(nn.Module):
        def __init__(self):
            super().__init__()
            self.base = base
            self.mode = mode
            if mode in ("xattn", "full"):
                self.mus_enc = nn.Linear(f_mus, d)
                self.mus_pos = nn.Parameter(torch.randn(n_mus, d) * 0.1)
                self.mus_norm = nn.LayerNorm(d)
                self.e_from_m = XAttn()          # EEG views read the muscles
                self.m_from_e = XAttn()          # muscles read the EEG views
            if mode in ("bilinear", "full"):
                self.bu, self.bv, self.bo = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
                nn.init.zeros_(self.bo.weight)
                nn.init.zeros_(self.bo.bias)

        def forward(self, views, mus=None, lamb=0.0, maps=False):
            b = self.base
            Z = torch.stack([nm(en(v)) for en, nm, v in zip(b.enc, b.norm, views)], dim=1)
            mp = None
            if self.mode in ("xattn", "full"):
                m = self.mus_norm(self.mus_enc(mus) + self.mus_pos)        # [B, C, d]
                E = Z[:, 1:]                                                 # [B, 4, d]
                dE, a_em = self.e_from_m(E, m)                               # [B,4,d] [B,4,C]
                dM, a_me = self.m_from_e(m, E)                               # [B,C,d] [B,C,4]
                Z = torch.cat([Z[:, :1] + dM.mean(1, keepdim=True), E + dE], dim=1)
                mp = (a_em, a_me)
            a = torch.softmax((b.att_k(Z) @ b.att_q) / (Z.shape[-1] ** 0.5), dim=1)
            h = b.drop((Z * a.unsqueeze(-1)).sum(1))
            if self.mode in ("bilinear", "full"):
                h = h + self.bo(self.bu(Z[:, 0]) * self.bv(Z[:, 1:].mean(1)))
            score = b.head(h).squeeze(-1)
            sub = b.subj(GRL.apply(h, lamb)) if lamb > 0 else None
            return score, sub, a, mp

    return SpanX()


def _state(net) -> Dict:
    return {k: v.detach().clone() for k, v in net.state_dict().items()}


def _pair_rows(torch, fit_idx, pf, sel):
    pi = torch.tensor(fit_idx[pf[sel, 0]], dtype=torch.long)
    pj = torch.tensor(fit_idx[pf[sel, 1]], dtype=torch.long)
    rows = torch.unique(torch.cat([pi, pj]))
    pos = {int(r): k for k, r in enumerate(rows.tolist())}
    ii = torch.tensor([pos[int(x)] for x in pi], dtype=torch.long)
    jj = torch.tensor([pos[int(x)] for x in pj], dtype=torch.long)
    return rows, ii, jj


def _val_acc(net, fwd_all, F) -> float:
    torch = AB._torch()
    net.eval()
    with torch.no_grad():
        sc = fwd_all(net).numpy()
    a, b = sc[F["val_idx"][F["pv"][:, 0]]], sc[F["val_idx"][F["pv"][:, 1]]]
    return float((a > b).mean() + 0.5 * (a == b).mean())


def _loop(net, fwd, fwd_all, F, cfg, rng, lamb_fn, start_best=-np.inf, start_state=None,
          lr=None) -> float:
    """run_span_v2._fit_one's optimisation loop (pairwise loss), step for step."""
    torch = AB._torch()
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"] if lr is None else lr,
                            weight_decay=cfg["weight_decay"])
    ce = torch.nn.CrossEntropyLoss()
    pf, pv, fit_idx = F["pf"], F["pv"], F["fit_idx"]
    best, best_state, bad = start_best, start_state, 0
    for ep in range(cfg["epochs"]):
        net.train()
        lamb = lamb_fn(ep)
        sel = rng.choice(len(pf), size=int(min(cfg["batch_pairs"], len(pf))), replace=False)
        rows, ii, jj = _pair_rows(torch, fit_idx, pf, sel)
        opt.zero_grad()
        score, sub = fwd(net, rows, lamb)
        loss = torch.nn.functional.softplus(-(score[ii] - score[jj])).mean()
        if sub is not None:
            loss = loss + ce(sub, F["st"][rows])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if ep % 2 == 0 and len(pv) >= 10:
            acc = _val_acc(net, fwd_all, F)
            if acc > best + 1e-5:
                best, bad = acc, 0
                best_state = _state(net)
            else:
                bad += 1
                if bad >= cfg["patience"]:
                    break
    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    return best


def train_span(V_tr, y_tr, s_tr, cfg, M_tr=None, mode=None):
    """Stage 1. With mode=None this is run_span_v2._fit_one (time-symmetric pairs, no
    condition input) with identical random streams, so it returns the same model.
    With mode='xattn' it trains SPAN-X from scratch under the same protocol."""
    torch = AB._torch()
    rng = np.random.default_rng(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    uniq = np.unique(s_tr)
    n_val = int(min(cfg["inner_val_subjects"], max(len(uniq) // 5, 1)))
    val_s = set(rng.choice(uniq, size=n_val, replace=False).tolist())
    is_val = np.array([s in val_s for s in s_tr])
    fit_idx, val_idx = np.where(~is_val)[0], np.where(is_val)[0]
    sub_ids = {s: k for k, s in enumerate(np.unique(s_tr[fit_idx]))}
    y_sub = np.array([sub_ids.get(s, 0) for s in s_tr], dtype=np.int64)
    F = {"fit_idx": fit_idx, "val_idx": val_idx,
         "Vt": [torch.tensor(v, dtype=torch.float32) for v in V_tr],
         "Mt": torch.tensor(M_tr, dtype=torch.float32) if M_tr is not None else None,
         "st": torch.tensor(y_sub, dtype=torch.long),
         "pf": AB._pairs_within(y_tr[fit_idx], s_tr[fit_idx], None),
         "pv": AB._pairs_within(y_tr[val_idx], s_tr[val_idx], None),
         "best_val": np.nan}
    if len(F["pf"]) < 20:
        return None, F
    net = R2._build([v.shape[1] for v in V_tr], len(sub_ids), 0, cfg)
    if mode is not None:
        net = make_spanx(net, mode, M_tr.shape[1], M_tr.shape[2], cfg)
    Vt, Mt = F["Vt"], F["Mt"]
    fwd = lambda n, rows, lamb: n([v[rows] for v in Vt],
                                  Mt[rows] if Mt is not None else None, lamb=lamb)[:2]
    fwd_all = lambda n: n([v for v in Vt], Mt, lamb=0.0)[0]
    lamb_fn = lambda ep: cfg["adv_weight"] * (2.0 / (1.0 + np.exp(-10 * ep / cfg["epochs"]))
                                              - 1.0)
    F["best_val"] = _loop(net, fwd, fwd_all, F, cfg, rng, lamb_fn)
    return net, F


def train_stage2(base, mode, F, M_tr, cfg):
    """Stage 2 from a trained SPAN. Same seed offset for every mode, so span_cont, spanx and
    spanx_bilinear see identical pair batches. Only checkpoints that beat the trained SPAN
    on inner validation are kept."""
    torch = AB._torch()
    s2 = int(cfg["seed"]) + STAGE2_OFFSET
    torch.manual_seed(s2)
    rng = np.random.default_rng(s2)
    net = make_spanx(copy.deepcopy(base), mode,
                     M_tr.shape[1] if M_tr is not None else 1,
                     M_tr.shape[2] if M_tr is not None else 1, cfg)
    Vt = F["Vt"]
    Mt = torch.tensor(M_tr, dtype=torch.float32) if mode in ("xattn", "full") else None
    fwd = lambda n, rows, lamb: n([v[rows] for v in Vt],
                                  Mt[rows] if Mt is not None else None, lamb=lamb)[:2]
    fwd_all = lambda n: n([v for v in Vt], Mt, lamb=0.0)[0]
    start = _val_acc(net, fwd_all, F)
    lam = cfg["adv_weight"] * (2.0 / (1.0 + np.exp(-10.0)) - 1.0)     # end of the ramp
    best = _loop(net, fwd, fwd_all, F, cfg, rng, lambda ep: lam, start_best=start,
                 start_state=_state(net), lr=cfg["lr"] * cfg.get("stage2_lr_mult", 1.0))
    return net, {"start_val": start, "best_val": best, "accepted": bool(best > start + 1e-5)}


def predict(net, V_te, M_te, with_maps=False):
    torch = AB._torch()
    net.eval()
    with torch.no_grad():
        Ve = [torch.tensor(v, dtype=torch.float32) for v in V_te]
        Me = torch.tensor(M_te, dtype=torch.float32) if M_te is not None else None
        r = net(Ve, Me, lamb=0.0)
    mp = None
    if with_maps and len(r) > 3 and r[3] is not None:
        mp = (r[3][0].numpy(), r[3][1].numpy())
    return r[0].numpy(), mp


def swap_matrix(net, V_te, M_te) -> np.ndarray:
    """F[i, j] = score of EEG views from trial i with the EMG of trial j (same person)."""
    torch = AB._torch()
    net.eval()
    n = len(V_te[0])
    out = np.zeros((n, n))
    with torch.no_grad():
        Ve = [torch.tensor(v, dtype=torch.float32) for v in V_te]
        Me = torch.tensor(M_te, dtype=torch.float32) if M_te is not None else None
        jj = torch.arange(n)
        for i in range(n):
            ii = torch.full((n,), i, dtype=torch.long)
            views = [Ve[0][jj]] + [v[ii] for v in Ve[1:]]
            out[i] = net(views, Me[jj] if Me is not None else None, lamb=0.0)[0].numpy()
    return out


def interaction_stats(Fs: Dict[str, np.ndarray]) -> Tuple[pd.DataFrame, Dict]:
    """Per participant: Friedman H2 and main-effect shares from the swap matrix."""
    rows, parts = [], {}
    for s, F in Fs.items():
        f = np.diag(F)
        fbar, pdE, pdM = F.mean(), F.mean(1), F.mean(0)
        add = pdE + pdM - fbar
        res = f - add
        den = float(((f - fbar) ** 2).sum())
        ok = den > 1e-12
        rows.append({"participant": s,
                     "H2_interaction": float((res ** 2).sum() / den) if ok else np.nan,
                     "share_EEG": float(((pdE - fbar) ** 2).sum() / den) if ok else np.nan,
                     "share_EMG": float(((pdM - fbar) ** 2).sum() / den) if ok else np.nan})
        parts[s] = (add, res)
    return pd.DataFrame(rows), parts


# ================================================================== PART 2: SPAN-X
def run_spanx_target(t, args, cfg9, seeds, variants, out: Path) -> None:
    run_dir, cache = Path(getattr(args, f"{t}_run")), Path(getattr(args, f"{t}_cache"))
    df, Xe, frames, ts = AB.load_target(t, run_dir, cache)
    views, vnames = AB.view_list(Xe, frames, cfg9)
    base = AB.span_settings(run_dir)
    base["stage2_lr_mult"] = args.stage2_lr_mult
    subj = df["participant"].astype(str).to_numpy()
    y = ts["y_true"].to_numpy(float)
    V = [zscore_within(X, subj) for X in views]
    midx, mnames, mkeys = muscle_index(Xe.columns)
    if args.emg_names:
        nm = [x.strip() for x in args.emg_names.split(",")]
        if len(nm) == len(mnames):
            mnames = nm
        else:
            log.warning("--emg-names has %d names for %d channels; using c<k>", len(nm),
                        len(mnames))
    M = muscle_tokens(V[0], midx)
    eeg_names = vnames[1:]
    td = out / t
    td.mkdir(parents=True, exist_ok=True)
    log.info("[%s] %d trials, %d participants | views %s | %d muscle tokens x %d features",
             t, len(y), len(np.unique(subj)), vnames, M.shape[1], M.shape[2])

    need = set(variants)
    stage1_needed = bool(need & {"span", "span_cont", "spanx", "spanx_xattn", "spanx_bilinear"})
    acc_scores = {v: np.zeros(len(y)) for v in variants}
    n_seen = {v: np.zeros(len(y)) for v in variants}
    swaps: Dict[str, Dict[str, np.ndarray]] = {v: {} for v in INTERACTION_MODELS if v in need}
    val_rows, s2_rows, map_acc = [], [], {}
    subjects = np.unique(subj)
    t0 = time.time()
    for seed in seeds:
        cfg = dict(base, seed=int(seed))
        for k, s in enumerate(subjects):
            te, tr = subj == s, subj != s
            if tr.sum() < 20 or np.nanstd(y[tr]) < 1e-9:
                continue
            V_tr, V_te = [v[tr] for v in V], [v[te] for v in V]
            M_tr, M_te = M[tr], M[te]
            results = {}
            if stage1_needed:
                net1, F1 = train_span(V_tr, y[tr], subj[tr], cfg)
                if net1 is not None:
                    results["span"] = (net1, F1["best_val"], None)
                    for mode, var in (("cont", "span_cont"), ("full", "spanx"),
                                      ("xattn", "spanx_xattn"), ("bilinear", "spanx_bilinear")):
                        if var in need:
                            net2, info = train_stage2(net1, mode, F1, M_tr, cfg)
                            results[var] = (net2, info["best_val"], mode)
                            s2_rows.append({"target": t, "variant": var, "seed": seed,
                                            "participant": s, **info})
            if "spanx_scratch" in need:
                net, F = train_span(V_tr, y[tr], subj[tr], cfg, M_tr=M_tr, mode="full")
                if net is not None:
                    results["spanx_scratch"] = (net, F["best_val"], "full")
            if "eeg_only" in need:
                net, F = train_span(V_tr[1:], y[tr], subj[tr], cfg)
                if net is not None:
                    results["eeg_only"] = (net, F["best_val"], "eeg")
            if "emg_only" in need:
                net, F = train_span(V_tr[:1], y[tr], subj[tr], cfg)
                if net is not None:
                    results["emg_only"] = (net, F["best_val"], "emg")
            for var, (net, bv, mode) in results.items():
                if var not in need:
                    continue
                vt = V_te[1:] if mode == "eeg" else (V_te[:1] if mode == "emg" else V_te)
                mt = M_te if mode in ("xattn", "full") else None
                sc, mp = predict(net, vt, mt, with_maps=(var == "spanx"))
                acc_scores[var][te] += sc
                n_seen[var][te] += 1
                val_rows.append({"target": t, "variant": var, "seed": seed,
                                 "participant": s, "inner_val_auroc": bv})
                if var in swaps:
                    Fm = swap_matrix(net, V_te, mt)
                    swaps[var][s] = swaps[var].get(s, 0) + Fm
                if mp is not None:
                    a_em, a_me = mp
                    post = df["posture"].astype(str).to_numpy()[te]
                    for p in ["all"] + sorted(set(post)):
                        sel = np.ones(len(post), bool) if p == "all" else post == p
                        e = map_acc.setdefault(p, [np.zeros(a_em.shape[1:]),
                                                   np.zeros(a_me.shape[1:]), 0])
                        e[0] += a_em[sel].sum(0)
                        e[1] += a_me[sel].sum(0)
                        e[2] += int(sel.sum())
                    for nm_, lin in (("EEG<-EMG", net.e_from_m.o), ("EMG<-EEG", net.m_from_e.o)):
                        s2_rows.append({"target": t, "variant": "spanx_gate", "seed": seed,
                                        "participant": s, "direction": nm_,
                                        "output_norm": float(lin.weight.detach().norm())})
            log.info("[%s] seed %s | %2d/%d participants | %.0f s", t, seed, k + 1,
                     len(subjects), time.time() - t0)

    scores = {v: np.where(n_seen[v] > 0, acc_scores[v] / np.maximum(n_seen[v], 1), 0.0)
              for v in variants}
    vdf = pd.DataFrame(val_rows)
    vdf.to_csv(td / "valscores_spanx.csv", index=False)
    if {"eeg_only", "emg_only"} <= need:
        vm = vdf.groupby(["variant", "participant"])["inner_val_auroc"].mean()
        va = {str(p): float(v) for p, v in vm["eeg_only"].items()}
        vb = {str(p): float(v) for p, v in vm["emg_only"].items()}
        for kind in LATE_KINDS:
            scores[f"span_late_{kind}"] = late_fuse(scores["eeg_only"], scores["emg_only"],
                                                    va, vb, subj, kind)
    # interaction analysis on seed-averaged swap matrices
    irows = []
    for var, Fs in swaps.items():
        Fs = {s: F / max(len(seeds), 1) for s, F in Fs.items()}
        st, parts = interaction_stats(Fs)
        st.insert(0, "variant", var)
        add = np.zeros(len(y))
        res = np.zeros(len(y))
        for s, (a, r) in parts.items():
            add[subj == s], res[subj == s] = a, r
        scores[f"{var}__additive"] = add
        scores[f"{var}__interaction"] = res
        irows.append(st)
    if irows:
        pd.concat(irows).to_csv(td / "interaction_per_subject.csv", index=False)
    sdf = pd.DataFrame({"participant": subj, "trial_index": df["trial_index"].to_numpy(float),
                        "posture": df["posture"].astype(str).to_numpy(),
                        "y_true": y, **{f"score__{k}": v for k, v in scores.items()}})
    sdf.to_csv(td / "scores_spanx.csv", index=False)
    if s2_rows:
        pd.DataFrame(s2_rows).to_csv(td / "xattn_stage2.csv", index=False)
    mrows = []
    for p, (aem, ame, n) in map_acc.items():
        for i, ev in enumerate(eeg_names):
            for j, mu in enumerate(mnames):
                mrows.append({"target": t, "posture": p, "direction": "EEG view reads muscle",
                              "eeg_view": ev, "muscle": mu, "weight": aem[i, j] / max(n, 1),
                              "uniform": 1.0 / len(mnames)})
                mrows.append({"target": t, "posture": p, "direction": "muscle reads EEG view",
                              "eeg_view": ev, "muscle": mu, "weight": ame[j, i] / max(n, 1),
                              "uniform": 1.0 / len(eeg_names)})
    if mrows:
        pd.DataFrame(mrows).to_csv(td / "xattn_maps.csv", index=False)
    # sanity: 'span' here must equal run_span_v2's corrected SPAN
    v2 = Path(args.v2_dir) / t / "scores_v2.csv"
    if "span" in scores and v2.exists():
        ref = pd.read_csv(v2)
        if len(ref) == len(y) and "score__span" in ref.columns:
            r = float(np.corrcoef(ref["score__span"], scores["span"])[0, 1])
            (log.info if r > 0.999 else log.warning)(
                "[%s] 'span' vs run_span_v2 corrected SPAN: r = %.4f (should be 1.000)", t, r)
    log.info("[%s] SPAN-X part done in %.0f s -> %s", t, time.time() - t0, td)


# ================================================================== PART 1: raw signals
def _synthetic_trials(cfg9):
    from . import data as D
    return D.make_synthetic(n_subjects=12, trials_per=24, fs=float(cfg9["fs"]),
                            seed=int(cfg9["seed"]))


def build_raw(keys_needed: List[str], args, cfg9, out: Path) -> Dict:
    """Conditioned raw signals per trial, standardised per participant and channel (label
    free), stored as float16. EEG [W, Te, Ce] at its own rate; EMG [W, Tm, Cm] decimated."""
    from scipy.signal import decimate, resample
    from . import preprocess as PP
    q = int(args.emg_decim)
    f = out / f"raw_signals_emgdec{q}.pkl"
    if f.exists() and not args.no_cache:
        blob = pickle.load(f.open("rb"))
        if set(keys_needed) <= set(blob["data"]):
            log.info("raw signals <- %s (%d trials)", f, len(blob["data"]))
            return blob
        log.info("raw cache %s lacks some trials — rebuilding", f)
    if args.manifest:
        from . import data as D
        df0, provider, _ = D.load_trials(args.manifest, float(cfg9["fs"]))
    else:
        log.warning("no --manifest — synthetic development data")
        df0, provider, _ = _synthetic_trials(cfg9)
    k0 = trial_keys(df0)
    pos0 = {k: i for i, k in enumerate(k0)}
    want = [k for k in keys_needed if k in pos0]
    if len(want) < len(keys_needed):
        log.warning("%d trials of the feature cache are not in the manifest",
                    len(keys_needed) - len(want))
    by_p: Dict[str, List[str]] = {}
    for k in want:
        by_p.setdefault(str(df0.iloc[pos0[k]]["participant"]), []).append(k)
    data, ref, fs_e_all, fs_m_all, n_res, n_bad = {}, {}, [], [], 0, 0
    t0 = time.time()
    for p, ks in by_p.items():
        part = {}
        for k in ks:
            r = provider(df0.iloc[pos0[k]])
            if r is None:
                n_bad += 1
                continue
            eeg, emg, _names, fs_e, fs_m = r
            E, _ = PP.condition_head(np.asarray(eeg, float), float(fs_e), cfg9)
            Mg, _ = PP.condition_emg(np.asarray(emg, float), float(fs_m), cfg9)
            W = min(len(E), len(Mg))
            E, Mg = E[:W], Mg[:W]
            if q > 1:
                Tm = Mg.shape[1] // q
                c = decimate(Mg.reshape(-1, Mg.shape[2]), q, axis=0, ftype="fir",
                             zero_phase=True)
                Mg = c[:W * Tm].reshape(W, Tm, -1)
            if not ref:
                ref = {"Te": E.shape[1], "Tm": Mg.shape[1], "Ce": E.shape[2],
                       "Cm": Mg.shape[2]}
            if E.shape[2] != ref["Ce"] or Mg.shape[2] != ref["Cm"]:
                n_bad += 1
                continue
            if E.shape[1] != ref["Te"]:
                E, n_res = resample(E, ref["Te"], axis=1), n_res + 1
            if Mg.shape[1] != ref["Tm"]:
                Mg, n_res = resample(Mg, ref["Tm"], axis=1), n_res + 1
            part[k] = (E.astype(np.float32), Mg.astype(np.float32))
            fs_e_all.append(float(fs_e))
            fs_m_all.append(float(fs_m) / q)
        if not part:
            continue
        # per-participant, per-channel standardisation over all of that person's samples
        for j in (0, 1):
            allx = np.concatenate([v[j].reshape(-1, v[j].shape[2]) for v in part.values()])
            mu = allx.mean(0, dtype=np.float64).astype(np.float32)
            sd = (allx.std(0, dtype=np.float64) + 1e-8).astype(np.float32)
            del allx
            for k in part:
                e, m = part[k]
                part[k] = ((e - mu) / sd, m) if j == 0 else (e, (m - mu) / sd)
        for k, (e, m) in part.items():
            data[k] = (np.nan_to_num(e).astype(np.float16), np.nan_to_num(m).astype(np.float16))
        log.info("raw signals: participant %s, %d trials (%.0f s)", p, len(part), time.time() - t0)
    if not data:
        raise SystemExit("no raw signals could be read — check --manifest")
    blob = {"data": data, "fs_e": float(np.median(fs_e_all)), "fs_m": float(np.median(fs_m_all)),
            "emg_decim": q, **ref, "n_unreadable": n_bad, "n_resampled": n_res}
    if not args.no_cache:
        pickle.dump(blob, f.open("wb"), protocol=4)
    log.info("raw signals: %d trials | EEG %d ch @ %.1f Hz | EMG %d ch @ %.1f Hz (decim %d) | "
             "%d unreadable, %d resampled", len(data), ref["Ce"], blob["fs_e"], ref["Cm"],
             blob["fs_m"], q, n_bad, n_res)
    return blob


def make_rawnet(kind: str, Ce: int, Cm: int, rc: Dict):
    """EEGNet-style branches (Lawhern et al., 2018) with global average pooling over time,
    a mean over a trial's windows, and SPAN's ranking head size."""
    torch = AB._torch()
    nn = torch.nn
    Fn = torch.nn.functional

    class Branch(nn.Module):
        def __init__(self, n_ch, K):
            super().__init__()
            F1, D, F2, p = rc["F1"], rc["D"], rc["F2"], rc["dropout"]
            self.c1 = nn.Conv2d(1, F1, (1, K), padding=(0, K // 2), bias=False)
            self.b1 = nn.BatchNorm2d(F1)
            self.dw = nn.Conv2d(F1, F1 * D, (n_ch, 1), groups=F1, bias=False)   # channel mixing
            self.b2 = nn.BatchNorm2d(F1 * D)
            self.p1, self.d1 = nn.AvgPool2d((1, 4)), nn.Dropout(p)
            self.sd = nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False)
            self.sp = nn.Conv2d(F1 * D, F2, 1, bias=False)
            self.b3 = nn.BatchNorm2d(F2)
            self.p2, self.d2 = nn.AvgPool2d((1, 8)), nn.Dropout(p)

        def forward(self, x):                       # x [N, C, T]
            x = self.b1(self.c1(x.unsqueeze(1)))
            x = self.d1(self.p1(Fn.elu(self.b2(self.dw(x)))))
            x = self.d2(self.p2(Fn.elu(self.b3(self.sp(self.sd(x))))))
            return x.mean(dim=(2, 3))               # [N, F2]

    class RawNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.kind = kind
            if kind == "raw_eeg":
                self.br = nn.ModuleList([Branch(Ce, rc["k_eeg"])])
            elif kind == "raw_emg":
                self.br = nn.ModuleList([Branch(Cm, rc["k_emg"])])
            elif kind == "raw_early":
                self.br = nn.ModuleList([Branch(Ce + Cm, rc["k_early"])])
            else:
                self.br = nn.ModuleList([Branch(Ce, rc["k_eeg"]), Branch(Cm, rc["k_emg"])])
            emb = rc["F2"] * len(self.br)
            self.head = nn.Sequential(nn.Linear(emb, rc["hidden"]), nn.GELU(),
                                      nn.Dropout(0.3), nn.Linear(rc["hidden"], 1))

        def embed(self, e, m):                      # windows: e [N, Ce, Te], m [N, Cm, Tm]
            if self.kind == "raw_eeg":
                return self.br[0](e)
            if self.kind == "raw_emg":
                return self.br[0](m)
            if self.kind == "raw_early":
                eu = Fn.interpolate(e, size=m.shape[-1], mode="linear", align_corners=False)
                return self.br[0](torch.cat([eu, m], dim=1))
            return torch.cat([self.br[0](e), self.br[1](m)], dim=1)

    return RawNet()


class RawData:
    """Window access for one target: trials in cache order, windows as float16 arrays."""

    def __init__(self, blob: Dict, keys: np.ndarray):
        self.E = [blob["data"][k][0] for k in keys]
        self.M = [blob["data"][k][1] for k in keys]
        self.fs_e, self.fs_m = blob["fs_e"], blob["fs_m"]
        self.Te, self.Tm, self.Ce, self.Cm = blob["Te"], blob["Tm"], blob["Ce"], blob["Cm"]

    def crops(self, trials, rng, crop_sec):
        le = min(self.Te, int(round(crop_sec * self.fs_e)))
        lm = min(self.Tm, int(round(crop_sec * self.fs_m)))
        span = max(0.0, min(self.Te / self.fs_e, self.Tm / self.fs_m) - crop_sec)
        E, M = [], []
        for t in trials:
            w = int(rng.integers(0, len(self.E[t])))
            t0 = float(rng.uniform(0, span)) if span > 0 else 0.0
            a, b = int(round(t0 * self.fs_e)), int(round(t0 * self.fs_m))
            E.append(self.E[t][w, a:a + le])
            M.append(self.M[t][w, b:b + lm])
        return np.stack(E), np.stack(M)


def _np2t(torch, x, device):
    return torch.from_numpy(np.ascontiguousarray(np.swapaxes(x, 1, 2), dtype=np.float32)).to(device)


def raw_scores(net, D: RawData, trials, rc, device, max_windows=None) -> np.ndarray:
    """Trial score = head(mean embedding over the trial's windows), full-length windows."""
    torch = AB._torch()
    net.eval()
    items = []
    for i, t in enumerate(trials):
        W = len(D.E[t])
        ws = range(W) if not max_windows or W <= max_windows else \
            np.unique(np.linspace(0, W - 1, max_windows).round().astype(int))
        items += [(i, w) for w in ws]
    emb, cnt = None, np.zeros(len(trials))
    with torch.no_grad():
        for c in range(0, len(items), rc["chunk"]):
            part = items[c:c + rc["chunk"]]
            e = _np2t(torch, np.stack([D.E[trials[i]][w] for i, w in part]), device)
            m = _np2t(torch, np.stack([D.M[trials[i]][w] for i, w in part]), device)
            z = net.embed(e, m).cpu().numpy()
            if emb is None:
                emb = np.zeros((len(trials), z.shape[1]))
            for (i, _), row in zip(part, z):
                emb[i] += row
                cnt[i] += 1
        h = torch.tensor(emb / np.maximum(cnt, 1)[:, None], dtype=torch.float32, device=device)
        return net.head(h).squeeze(-1).cpu().numpy()


def train_raw(kind, D: RawData, tr, te, y, subj, rc, seed, device) -> Tuple[np.ndarray, float]:
    torch = AB._torch()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    s_tr = subj[tr]
    uniq = np.unique(s_tr)
    n_val = int(min(5, max(len(uniq) // 5, 1)))
    val_s = set(rng.choice(uniq, size=n_val, replace=False).tolist())
    is_val = np.array([s in val_s for s in s_tr])
    fit, val = tr[~is_val], tr[is_val]
    pf = AB._pairs_within(y[fit], subj[fit], None)
    pv = AB._pairs_within(y[val], subj[val], None)
    if len(pf) < 20:
        return np.zeros(len(te)), np.nan
    net = make_rawnet(kind, D.Ce, D.Cm, rc).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=rc["lr"], weight_decay=rc["weight_decay"])
    best, best_state, bad = -np.inf, None, 0
    for step in range(rc["steps"]):
        net.train()
        sel = rng.choice(len(pf), size=int(min(rc["batch_pairs"], len(pf))), replace=False)
        rows = np.unique(np.concatenate([pf[sel, 0], pf[sel, 1]]))
        pos = {int(r): k for k, r in enumerate(rows)}
        ii = torch.tensor([pos[int(a)] for a in pf[sel, 0]], dtype=torch.long, device=device)
        jj = torch.tensor([pos[int(b)] for b in pf[sel, 1]], dtype=torch.long, device=device)
        E, M = D.crops(fit[rows], rng, rc["crop_sec"])
        opt.zero_grad()
        sc = net.head(net.embed(_np2t(torch, E, device), _np2t(torch, M, device))).squeeze(-1)
        loss = torch.nn.functional.softplus(-(sc[ii] - sc[jj])).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if (step + 1) % rc["eval_every"] == 0 and len(pv) >= 10:
            v = raw_scores(net, D, val, rc, device, max_windows=rc["val_windows"])
            a, b = v[pv[:, 0]], v[pv[:, 1]]
            acc = float((a > b).mean() + 0.5 * (a == b).mean())
            if acc > best + 1e-5:
                best, bad, best_state = acc, 0, _state(net)
            else:
                bad += 1
                if bad >= rc["patience"]:
                    break
    if best_state is not None:
        net.load_state_dict(best_state)
    return raw_scores(net, D, te, rc, device), float(best)


def run_raw_target(t, args, cfg9, seeds, kinds, blob, out: Path, device) -> None:
    run_dir, cache = Path(getattr(args, f"{t}_run")), Path(getattr(args, f"{t}_cache"))
    df, _Xe, _fr, ts = AB.load_target(t, run_dir, cache)
    subj = df["participant"].astype(str).to_numpy()
    y = ts["y_true"].to_numpy(float)
    keys = trial_keys(df)
    have = np.array([k in blob["data"] for k in keys])
    if not have.all():
        log.warning("[%s] %d trials have no raw signal; they get their participant's median "
                    "score (neutral) for the raw models", t, int((~have).sum()))
    idx_have = np.where(have)[0]
    D = RawData(blob, keys[have])
    rc = dict(RAW_DEFAULTS)
    for k in ("steps", "batch_pairs", "crop_sec", "eval_every", "patience"):
        v = getattr(args, f"raw_{k}", None)
        if v is not None:
            rc[k] = type(rc[k])(v)
    td = out / t
    td.mkdir(parents=True, exist_ok=True)
    part_f = td / "raw_partial.csv"
    done = pd.read_csv(part_f) if part_f.exists() and not args.no_resume else pd.DataFrame()
    done_keys = set(zip(done["kind"], done["seed"], done["participant"].astype(str))) \
        if len(done) else set()
    ys, ss = y[have], subj[have]
    log.info("[%s] raw models %s | %d trials | settings %s", t, kinds, len(ys),
             {k: rc[k] for k in ("steps", "batch_pairs", "crop_sec", "k_eeg", "k_emg",
                                 "k_early")})
    t0 = time.time()
    for kind in kinds:
        for seed in seeds:
            for s in np.unique(ss):
                if (kind, seed, str(s)) in done_keys:
                    continue
                te, tr = np.where(ss == s)[0], np.where(ss != s)[0]
                t1 = time.time()
                sc, bv = train_raw(kind, D, tr, te, ys, ss, rc, int(seed), device)
                rec = pd.DataFrame({"kind": kind, "seed": seed, "participant": str(s),
                                    "row": idx_have[te], "score": sc, "inner_val_auroc": bv})
                rec.to_csv(part_f, mode="a", header=not part_f.exists(), index=False)
                log.info("[%s] %-9s seed %s participant %s: inner-val %.3f (%.0f s, total "
                         "%.0f min)", t, kind, seed, s, bv, time.time() - t1,
                         (time.time() - t0) / 60)
    # assemble seed-averaged scores and late fusion
    allp = pd.read_csv(part_f)
    allp = allp[allp["kind"].isin(kinds) & allp["seed"].isin(seeds)]
    scores, vals = {}, {}
    for kind in kinds:
        d = allp[allp["kind"] == kind]
        if not len(d):
            continue
        g = d.groupby("row")["score"].mean()
        sc = np.full(len(y), np.nan)
        sc[g.index.to_numpy(int)] = g.to_numpy()
        for s in np.unique(subj):                        # neutral fill for missing trials
            m = (subj == s) & ~np.isfinite(sc)
            if m.any():
                sc[m] = np.nanmedian(sc[subj == s]) if np.isfinite(sc[subj == s]).any() else 0
        scores[kind] = sc
        vals[kind] = {str(p): float(v) for p, v in
                      d.groupby("participant")["inner_val_auroc"].mean().items()}
    if "raw_eeg" in scores and "raw_emg" in scores:
        for kind in LATE_KINDS:
            scores[f"raw_late_{kind}"] = late_fuse(scores["raw_eeg"], scores["raw_emg"],
                                                   vals["raw_eeg"], vals["raw_emg"], subj, kind)
    pd.DataFrame([{"target": t, "variant": k, "participant": p, "inner_val_auroc": v}
                  for k, d in vals.items() for p, v in d.items()]).to_csv(
        td / "valscores_raw.csv", index=False)
    pd.DataFrame({"participant": subj, "trial_index": df["trial_index"].to_numpy(float),
                  "y_true": y, **{f"score__{k}": v for k, v in scores.items()}}).to_csv(
        td / "scores_raw.csv", index=False)
    json.dump({"raw_settings": rc, "fs_eeg": blob["fs_e"], "fs_emg_after_decimation":
               blob["fs_m"], "emg_decim": blob["emg_decim"], "seeds": seeds},
              open(td / "raw_config.json", "w"), indent=2)
    log.info("[%s] raw part done -> %s", t, td / "scores_raw.csv")


# ================================================================== report
def report(targets, args, out: Path) -> None:
    cfg9 = V9.make_config()
    T, C, I = [], [], []
    for t in targets:
        run_dir, cache = Path(getattr(args, f"{t}_run")), Path(getattr(args, f"{t}_cache"))
        df, _Xe, _fr, ts = AB.load_target(t, run_dir, cache)
        subj = df["participant"].astype(str).to_numpy()
        ti = df["trial_index"].to_numpy(float)
        post = df["posture"].astype(str).to_numpy()
        exo = df["exo"].to_numpy() if "exo" in df.columns else np.zeros(len(df))
        y = ts["y_true"].to_numpy(float)
        PR = R2.pair_sets(y, subj, ti, post, exo)
        scores: Dict[str, np.ndarray] = {}

        def take(f: Path, names=None, rename=None):
            if not f.exists():
                return
            d = pd.read_csv(f)
            if len(d) != len(y) or not np.array_equal(d["participant"].astype(str).to_numpy(),
                                                      subj):
                log.warning("[%s] %s does not line up with the feature cache — skipped", t, f)
                return
            for c in d.columns:
                if c.startswith("score__"):
                    m = c[len("score__"):]
                    if names is None or m in names:
                        scores[(rename or {}).get(m, m)] = d[c].to_numpy(float)
        v2 = Path(args.v2_dir) / t / "scores_v2.csv"
        take(v2, names=V2_BASELINES + ["span"], rename={"span": "span_v2"})
        mr = Path(getattr(args, f"{t}_run")) / "results" / "trial_scores_all.csv"
        if mr.exists():
            d = pd.read_csv(mr)
            for m in V2_BASELINES:
                if m not in scores and f"score__{m}" in d.columns and len(d) == len(y):
                    scores[m] = d[f"score__{m}"].to_numpy(float)
        take(out / t / "scores_spanx.csv")
        take(out / t / "scores_raw.csv")
        if "span" not in scores and "span_v2" in scores:
            scores["span"] = scores["span_v2"]
        scores.pop("span_v2", None)
        extra = {k: scores.pop(k) for k in list(scores) if "__" in k}
        if not scores:
            log.warning("[%s] nothing to report yet", t)
            continue
        per = {k: {m: R2.per_subject(sc, PR[k]) for m, sc in scores.items()} for k in PR}
        rows = []
        for m in [m for m in ORDER if m in scores] + [m for m in scores if m not in ORDER]:
            v = np.array(list(per["all"][m].values()))
            lo, hi = R2.boot_mean_ci(v)
            lv, inp = LEVEL.get(m, ("", ""))
            rows.append({"target": t, "model": m, "label": LABEL.get(m, m), "fusion_level": lv,
                         "input": inp, "wp_auroc": v.mean(), "ci_lo": lo, "ci_hi": hi,
                         "median_subject": float(np.median(v)),
                         "n_subjects_above_0.5": int((v > .5).sum()),
                         "same_rep_auroc": np.mean(list(per["same_rep"][m].values())),
                         "within_cond_auroc": np.mean(list(per["within_cond"][m].values())),
                         "rho_bar": R2.rho_bar(scores[m], y, subj),
                         "repetition_trend": R2.rep_trend(scores[m], subj, ti)})
        T.append(pd.DataFrame(rows))

        def family(pairs, name):
            r = []
            for a, b in pairs:
                if a in scores and b in scores:
                    for k in ("all", "within_cond"):
                        r.append({"target": t, "family": name, "metric": k,
                                  "comparison": f"{LABEL.get(a, a)} - {LABEL.get(b, b)}",
                                  **R2.paired(per[k][a], per[k][b])})
            f = pd.DataFrame(r)
            if len(f):
                for k in f.metric.unique():
                    mk = f.metric == k
                    f.loc[mk, "p_holm"] = AB.holm(f.loc[mk, "p_wilcoxon"].tolist())
            return f
        fus = ["raw_early", "raw_mid", "EarlyFusion", "Fusion_intermediate", "LateFusion",
               "span_late_mean", "span_late_weighted", "span_late_select",
               "raw_late_mean", "raw_late_weighted", "raw_late_select"]
        best = "spanx" if "spanx" in scores else "span"
        C.append(pd.concat([
            family([("span", b) for b in fus], "SPAN vs fusion baselines"),
            family([("spanx", "span"), ("spanx", "span_cont"), ("span_cont", "span"),
                    ("spanx", "spanx_xattn"), ("spanx", "spanx_bilinear"),
                    ("spanx", "spanx_scratch")], "interaction"),
            family([(best, b) for b in fus + ["cond_only"]] if best == "spanx" else [],
                   "SPAN-X vs fusion baselines")], ignore_index=True))
        # interaction summary
        ip = out / t / "interaction_per_subject.csv"
        if ip.exists():
            idf = pd.read_csv(ip)
            for var, g in idf.groupby("variant"):
                if var not in scores or f"{var}__additive" not in extra:
                    continue
                pa = R2.per_subject(extra[f"{var}__additive"], PR["all"])
                pr = R2.per_subject(extra[f"{var}__interaction"], PR["all"])
                cmp = R2.paired(per["all"][var], pa)
                I.append({"target": t, "model": var, "label": LABEL.get(var, var),
                          "H2_interaction_mean": g["H2_interaction"].mean(),
                          "H2_interaction_median": g["H2_interaction"].median(),
                          "share_EEG_mean": g["share_EEG"].mean(),
                          "share_EMG_mean": g["share_EMG"].mean(),
                          "wp_auroc_full": np.mean(list(per["all"][var].values())),
                          "wp_auroc_additive_part": np.mean(list(pa.values())),
                          "wp_auroc_interaction_part": np.mean(list(pr.values())),
                          "gain_from_interaction": cmp["delta"],
                          "gain_ci_lo": cmp["ci_lo"], "gain_ci_hi": cmp["ci_hi"],
                          "gain_p_wilcoxon": cmp["p_wilcoxon"]})
    if not T:
        return
    tab = pd.concat(T).round(4)
    tab.to_csv(out / "fusion_table.csv", index=False)
    comp = pd.concat(C).round(4) if C else pd.DataFrame()
    comp.to_csv(out / "comparisons.csv", index=False)
    isum = pd.DataFrame(I).round(4)
    isum.to_csv(out / "interaction_summary.csv", index=False)
    maps = [pd.read_csv(out / t / "xattn_maps.csv") for t in targets
            if (out / t / "xattn_maps.csv").exists()]
    if maps:
        pd.concat(maps).round(4).to_csv(out / "xattn_maps.csv", index=False)
    s2 = [pd.read_csv(out / t / "xattn_stage2.csv") for t in targets
          if (out / t / "xattn_stage2.csv").exists()]
    if s2:
        s2 = pd.concat(s2)
        s2.round(4).to_csv(out / "xattn_stage2.csv", index=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 60)
    print("\n" + "=" * 120)
    print("FUSION LEVELS AND SPAN-X — wp-AUROC (order-free, within participant), 95% CI")
    print("=" * 120)
    print(tab[["target", "label", "fusion_level", "input", "wp_auroc", "ci_lo", "ci_hi",
               "same_rep_auroc", "within_cond_auroc", "repetition_trend"]].to_string(index=False))
    if len(comp):
        print("\nPaired comparisons (all pairs), Holm within family:")
        c = comp[comp.metric == "all"]
        print(c[["target", "family", "comparison", "delta", "ci_lo", "ci_hi", "n_better",
                 "n_subjects", "p_holm"]].to_string(index=False))
    if len(isum):
        print("\nInteraction analysis (H2 = share of within-person score variance that is "
              "EEG x EMG interaction; 0 = purely additive):")
        print(isum[["target", "label", "H2_interaction_median", "share_EEG_mean",
                    "share_EMG_mean", "wp_auroc_full", "wp_auroc_additive_part",
                    "gain_from_interaction", "gain_ci_lo", "gain_ci_hi"]].to_string(index=False))
    if isinstance(s2, pd.DataFrame) and len(s2) and "accepted" in s2.columns:
        a = s2[s2["variant"].isin(["span_cont", "spanx", "spanx_xattn", "spanx_bilinear"])]
        if len(a):
            print("\nStage 2: share of folds where the added part beat the trained SPAN on "
                  "inner validation:")
            acc = a["accepted"].astype(str).str.lower().eq("true")
            print(acc.groupby([a["target"], a["variant"]]).mean().round(3).to_string())
    print(f"\n-> {out}")
    print("=" * 120)


# ================================================================== driver
def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser("cdfn_v9.run_fusion_x")
    ap.add_argument("--part", default="spanx", choices=["spanx", "raw", "report", "all"])
    ap.add_argument("--targets", default="mental,physical")
    ap.add_argument("--variants", default=",".join(SPANX_VARIANTS),
                    help="SPAN-X part: " + ",".join(SPANX_VARIANTS))
    ap.add_argument("--raw-models", default=",".join(RAW_VARIANTS),
                    help="raw part: " + ",".join(RAW_VARIANTS))
    ap.add_argument("--seeds", default="1337,1338,1339")
    ap.add_argument("--out-dir", default="./fusion_x")
    ap.add_argument("--v2-dir", default="./span_v2")
    ap.add_argument("--mental-run", default="./span_mental")
    ap.add_argument("--mental-cache", default="./mental_features.pkl")
    ap.add_argument("--physical-run", default="./span_physical")
    ap.add_argument("--physical-cache", default="./physical_features.pkl")
    ap.add_argument("--manifest", default="", help="raw part: v9 manifest with npz paths")
    ap.add_argument("--emg-decim", type=int, default=3,
                    help="raw part: EMG decimation factor (1259 Hz / 3 = 420 Hz)")
    ap.add_argument("--emg-names", default="", help="comma-separated muscle names for c0,c1,...")
    ap.add_argument("--stage2-lr-mult", type=float, default=1.0)
    ap.add_argument("--raw-extract-only", action="store_true",
                    help="raw part: build the raw-signal cache for both targets and stop")
    ap.add_argument("--raw-steps", type=int, default=None)
    ap.add_argument("--raw-batch-pairs", type=int, default=None)
    ap.add_argument("--raw-crop-sec", type=float, default=None)
    ap.add_argument("--raw-eval-every", type=int, default=None)
    ap.add_argument("--raw-patience", type=int, default=None)
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--no-resume", action="store_true",
                    help="raw part: ignore finished folds in raw_partial.csv")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    targets = [x.strip() for x in args.targets.split(",") if x.strip()]
    variants = [x.strip() for x in args.variants.split(",") if x.strip()]
    kinds = [x.strip() for x in args.raw_models.split(",") if x.strip()]
    bad = ([x for x in targets if x not in TARGETS] + [x for x in variants if x not in SPANX_VARIANTS]
           + [x for x in kinds if x not in RAW_VARIANTS])
    if bad:
        log.error("unknown target/variant/model: %s", bad)
        return 2
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    torch = AB._torch()
    if args.threads:
        torch.set_num_threads(args.threads)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" \
        else args.device
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg9 = V9.make_config()

    if args.part in ("spanx", "all"):
        for t in targets:
            run_spanx_target(t, args, cfg9, seeds, variants, out)
    if args.part in ("raw", "all"):
        if args.part == "all" and not args.manifest:
            log.warning("no --manifest: skipping the raw part")
        else:
            keys = []
            for t in (TARGETS if args.raw_extract_only else targets):
                f = Path(getattr(args, f"{t}_cache"))
                if f.exists():
                    keys += list(trial_keys(pickle.load(f.open("rb"))["df"]))
            blob = build_raw(sorted(set(keys)), args, cfg9, out)
            if args.raw_extract_only:
                log.info("raw-signal cache ready")
                return 0
            log.info("raw models on %s", device)
            for t in targets:
                run_raw_target(t, args, cfg9, seeds, kinds, blob, out, device)
    report(targets, args, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
