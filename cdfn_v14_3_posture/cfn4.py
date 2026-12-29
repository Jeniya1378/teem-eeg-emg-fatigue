"""Network of an earlier fusion model (context-residual coding, temporal encoder over task-progress
parts, two-way cross-modal attention, fatigue memory). Imported by run_pipeline_v7 and run_fusion_v4-v6; not
trained by the pipeline."""
from __future__ import annotations

import numpy as np

from . import ablate_span as AB
from . import run_fusion_x as FX
from . import run_channel_fusion as RCF


def build(dims, d_c, n_sub, cfg, temporal=True, memory=True):
    """dims: {sensor: (windows, channels, features)}."""
    torch = AB._torch()
    nn = torch.nn
    sp = torch.nn.functional.softplus
    GRL = FX._grl()
    d = int(cfg["embed_dim"])
    sensors = [m for m in ("EMG", "EEG") if m in dims]
    both = len(sensors) == 2

    def zero_linear(a, b):
        m = nn.Linear(a, b)
        nn.init.zeros_(m.weight)
        nn.init.zeros_(m.bias)
        return m

    class XAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))
            nn.init.zeros_(self.o.weight)
            nn.init.zeros_(self.o.bias)

        def forward(self, A, B, mask=None):
            att = self.q(A) @ self.k(B).transpose(1, 2) / d ** 0.5
            if mask is not None:
                att = att.masked_fill(~mask[:, None, :], -1e9)
            return self.o(torch.softmax(att, dim=-1) @ self.v(B))

    class SensorEncoder(nn.Module):
        def __init__(self, n_w, n_ch, n_f):
            super().__init__()
            self.proj = nn.Linear(n_f, d)
            self.chan = nn.Parameter(torch.randn(n_ch, d) * 0.1)
            self.wpos = nn.Parameter(torch.randn(n_w, d) * 0.1)
            self.tnorm = nn.LayerNorm(d)
            self.temporal_att = XAttn()
            self.tk = nn.Linear(d, d)
            self.tq = nn.Parameter(torch.randn(d) * 0.1)
            self.norm = nn.LayerNorm(d)
            self.within = XAttn()
            self.pk = nn.Linear(d, d)
            self.pq = nn.Parameter(torch.randn(d) * 0.1)
            self.drop = nn.Dropout(cfg["dropout"])

        def tokens(self, x, wmask):
            # x [N, W, C, F], wmask [N, W] (True = window present)
            N, W, Cc, F = x.shape
            if temporal:
                h = self.proj(x) + self.wpos[None, :W, None, :] + self.chan[None, None]          # [N, W, C, d]
                h = self.tnorm(h).permute(0, 2, 1, 3).reshape(N * Cc, W, d)                     # per channel
                m = wmask[:, None, :].expand(N, Cc, W).reshape(N * Cc, W)
                h = h + self.temporal_att(h, h, m)                                              # windows attend
                a = (self.tk(h) @ self.tq) / d ** 0.5
                a = torch.softmax(a.masked_fill(~m, -1e9), dim=1)
                T = (h * a[..., None]).sum(1).view(N, Cc, d)                                    # channel token
            else:
                w = wmask.float()[..., None, None]
                xm = (x * w).sum(1) / w.sum(1).clamp(min=1)                                     # mean over windows
                T = self.proj(xm) + self.chan
            T = self.norm(T)
            return T + self.within(T, T)

        def pool(self, T):
            a = torch.softmax((self.pk(T) @ self.pq) / d ** 0.5, dim=1)
            return self.drop((T * a.unsqueeze(-1)).sum(1)), a

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = nn.ModuleDict({m: SensorEncoder(*dims[m]) for m in sensors})
            if both:
                self.emg_from_eeg, self.eeg_from_emg = XAttn(), XAttn()
                self.sk = nn.Linear(d, d)
                self.sq = nn.Parameter(torch.randn(d) * 0.1)
                self.bu, self.bv, self.bo = nn.Linear(d, d), nn.Linear(d, d), zero_linear(d, d)
            self.ctx = nn.Linear(d_c, 2)
            self.d_head = zero_linear(d + d_c, 2)
            self.u_head = nn.ModuleDict({m: zero_linear(d + d_c, 1) for m in sensors})
            self.log_tau = nn.Parameter(torch.log(torch.full((len(sensors), 2), 30.0)))
            self.beta = nn.Parameter(torch.zeros(len(sensors), 2))
            self.subj = nn.Linear(d, max(n_sub, 1))
            self.memory, self.sensors = memory, sensors

        def forward(self, B, lamb=0.0):
            T = {m: self.enc[m].tokens(B[m], B["wmask"]) for m in self.sensors}
            if both:
                T = {"EMG": T["EMG"] + self.emg_from_eeg(T["EMG"], T["EEG"]),
                     "EEG": T["EEG"] + self.eeg_from_emg(T["EEG"], T["EMG"])}
            z, att = {}, {}
            for m in self.sensors:
                z[m], att[m] = self.enc[m].pool(T[m])
            if both:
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
                    out = out + self.beta[i] * RCF._memory(torch, B["tmin"], B["same"], u, self.log_tau[i])
            sub = self.subj(GRL.apply(h, lamb)) if lamb > 0 else None
            return out, sub, att
    return Net()


def residualize(D, rows_ref):
    """Context-residual coding: subtract, per activity x EXO condition, the mean of each window feature over the
    reference (training) trials and their windows. Label-free."""
    cell = D["act"] * 2 + D["exo01"].astype(int)
    out = {}
    for m in ("EMG", "EEG"):
        X = D[m + "w"]
        w = D["wmask"].astype(float)[..., None, None]
        R = X.copy()
        for c in np.unique(cell):
            ref = rows_ref[cell[rows_ref] == c]
            if not len(ref):
                continue
            mu = (X[ref] * w[ref]).sum((0, 1)) / max(w[ref].sum(), 1.0)                        # [C, F]
            R[cell == c] = X[cell == c] - mu
        out[m] = (R * w).astype(np.float32)
    return out


def make_batch(D, Xs, C, rows):
    torch = AB._torch()
    ss = D["s"][rows]
    f = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
    return {"EMG": f(Xs["EMG"][rows]), "EEG": f(Xs["EEG"][rows]), "wmask": torch.tensor(D["wmask"][rows]),
            "c": f(C[rows]), "tmin": f(D["tmin"][rows]), "same": torch.tensor(ss[:, None] == ss[None, :])}


def train(D, C, Y, cfg, opts):
    """opts: sensors, temporal, residual, memory, ema."""
    torch = AB._torch()
    s, tr = D["s"], D["tr"]
    rng = np.random.default_rng(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    uniq = np.unique(s[tr])
    val_s = rng.choice(uniq, size=int(min(cfg["inner_val_subjects"], max(len(uniq) // 5, 1))), replace=False)
    fit, val = tr[~np.isin(s[tr], val_s)], tr[np.isin(s[tr], val_s)]
    if opts.get("residual", True):
        Xs = residualize(D, fit)
    else:
        Xs = {m: (D[m + "w"] * D["wmask"].astype(float)[..., None, None]).astype(np.float32) for m in ("EMG", "EEG")}
    Bf, Bv = make_batch(D, Xs, C, fit), make_batch(D, Xs, C, val)
    pf = [torch.tensor(AB._pairs_within(Y[k][fit], s[fit], None), dtype=torch.long) for k in range(2)]
    pv = [AB._pairs_within(Y[k][val], s[val], None) for k in range(2)]
    sub_ids = {q: i for i, q in enumerate(np.unique(s[fit]))}
    st = torch.tensor([sub_ids[q] for q in s[fit]], dtype=torch.long)
    sensors = opts.get("sensors", ["EMG", "EEG"])
    dims = {m: D[m + "w"].shape[1:] for m in sensors}
    net = build(dims, C.shape[1], len(sub_ids), cfg, opts.get("temporal", True), opts.get("memory", True))
    W = np.linalg.lstsq(np.c_[C[fit], np.ones(len(fit))], np.c_[Y[0][fit], Y[1][fit]], rcond=None)[0]
    with torch.no_grad():
        net.ctx.weight.copy_(torch.tensor(W[:-1].T, dtype=torch.float32))
        net.ctx.bias.copy_(torch.tensor(W[-1], dtype=torch.float32))
    tau_p = [q for n, q in net.named_parameters() if n.endswith("log_tau")]
    rest = [q for n, q in net.named_parameters() if not n.endswith("log_tau")]
    opt = torch.optim.AdamW([{"params": rest}, {"params": tau_p, "lr": cfg["lr"] * RCF.TAU_LR_MULT, "weight_decay": 0.0}],
                            lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sp = torch.nn.functional.softplus
    ce = torch.nn.CrossEntropyLoss()
    E = cfg["epochs_accum"]
    adv = float(cfg.get("adv_weight", 0.0))
    ema_decay = float(opts.get("ema", 0.9))
    ema = {k: v.detach().clone() for k, v in net.state_dict().items()} if ema_decay > 0 else None

    def val_acc():
        cur = None
        if ema is not None:
            cur = {k: v.clone() for k, v in net.state_dict().items()}
            net.load_state_dict(ema)
        net.eval()
        with torch.no_grad():
            sc = net(Bv)[0].numpy()
        if cur is not None:
            net.load_state_dict(cur)
        acc = [np.mean((sc[p[:, 0], k] > sc[p[:, 1], k]) + 0.5 * (sc[p[:, 0], k] == sc[p[:, 1], k]))
               for k, p in enumerate(pv) if len(p)]
        return float(np.mean(acc)) if acc else -np.inf
    best, bad = val_acc(), 0
    best_state = {k: v.clone() for k, v in (ema if ema is not None else net.state_dict()).items()}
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
        if ema is not None:
            with torch.no_grad():
                for k, v in net.state_dict().items():
                    if v.dtype.is_floating_point:
                        ema[k].mul_(ema_decay).add_(v, alpha=1 - ema_decay)
                    else:
                        ema[k].copy_(v)
        if ep % 5 == 0:
            a = val_acc()
            if a > best + 1e-5:
                best, bad = a, 0
                best_state = {k: v.clone() for k, v in (ema if ema is not None else net.state_dict()).items()}
            else:
                bad += 1
                if bad >= cfg["patience_accum"]:
                    break
    net.load_state_dict(best_state)
    net.eval()
    net.Xs = Xs
    return net


def predict(net, D, C, rows):
    torch = AB._torch()
    with torch.no_grad():
        sc, _, _ = net(make_batch(D, net.Xs, C, rows))
    return sc.numpy()
