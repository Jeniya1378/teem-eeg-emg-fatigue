"""Network of an earlier channel-fusion model (task-conditioned channel fusion, participant-balanced
ranking loss, weight averaging). Imported by run_channel_fusion_v2; not used by TEEM."""
from __future__ import annotations

import numpy as np

from . import ablate_span as AB
from . import run_fusion_x as FX
from . import run_channel_fusion as RCF


def build(dims, d_c, n_sub, n_cell, cfg, xmodal=True, memory=True, task=True, aux=False):
    torch = AB._torch()
    nn = torch.nn
    sp = torch.nn.functional.softplus
    GRL = FX._grl()
    d = int(cfg["embed_dim"])
    sensors = [m for m in ("EMG", "EEG") if m in dims]
    both = len(sensors) == 2

    class XAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))
            nn.init.zeros_(self.o.weight)
            nn.init.zeros_(self.o.bias)

        def forward(self, A, B):
            att = torch.softmax(self.q(A) @ self.k(B).transpose(1, 2) / d ** 0.5, dim=-1)
            return self.o(att @ self.v(B))

    def zero_linear(a, b):
        m = nn.Linear(a, b)
        nn.init.zeros_(m.weight)
        nn.init.zeros_(m.bias)
        return m

    class SensorEncoder(nn.Module):
        def __init__(self, n_ch, n_f):
            super().__init__()
            self.proj = nn.Linear(n_f, d)
            self.chan = nn.Parameter(torch.randn(n_ch, d) * 0.1)
            self.norm = nn.LayerNorm(d)
            self.within = XAttn()
            self.pk = nn.Linear(d, d)
            self.pq = nn.Parameter(torch.randn(d) * 0.1)
            self.drop = nn.Dropout(cfg["dropout"])
            if task:
                self.film_g, self.film_b = zero_linear(d, d), zero_linear(d, d)      # FiLM from the task embedding
                self.task_q = zero_linear(d, d)                                       # task-specific pooling query
                self.task_bias = nn.Parameter(torch.zeros(n_cell, n_ch))             # task x channel importance

        def tokens(self, x, e):
            T = self.norm(self.proj(x) + self.chan)
            if task:
                T = T * (1 + self.film_g(e)[:, None, :]) + self.film_b(e)[:, None, :]
            return T + self.within(T, T)

        def pool(self, T, e, cell):
            q = self.pq + (self.task_q(e) if task else 0.0)
            logit = (self.pk(T) * (q[:, None, :] if task else q)).sum(-1) / d ** 0.5
            if task:
                logit = logit + self.task_bias[cell]
            a = torch.softmax(logit, dim=1)
            return self.drop((T * a.unsqueeze(-1)).sum(1)), a

    class ChannelFusion2(nn.Module):
        def __init__(self):
            super().__init__()
            self.cell_emb = nn.Embedding(n_cell, d)
            self.enc = nn.ModuleDict({m: SensorEncoder(*dims[m]) for m in sensors})
            self.xmodal = xmodal and both
            if self.xmodal:
                self.emg_from_eeg, self.eeg_from_emg = XAttn(), XAttn()
            if both:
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
            if aux and both:                                  # unimodal auxiliary heads (modality balance)
                self.aux = nn.ModuleDict({m: zero_linear(d + d_c, 2) for m in sensors})
            self._z = None

        def forward(self, B, lamb=0.0):
            e, cell = self.cell_emb(B["cell"]), B["cell"]
            T = {m: self.enc[m].tokens(B[m], e) for m in self.sensors}
            if self.xmodal:
                T = {"EMG": T["EMG"] + self.emg_from_eeg(T["EMG"], T["EEG"]),
                     "EEG": T["EEG"] + self.eeg_from_emg(T["EEG"], T["EMG"])}
            z, att = {}, {}
            for m in self.sensors:
                z[m], att[m] = self.enc[m].pool(T[m], e, cell)
            if len(self.sensors) == 2:
                Zs = torch.stack([z["EMG"], z["EEG"]], 1)
                w = torch.softmax((self.sk(Zs) @ self.sq) / d ** 0.5, dim=1)
                h = (Zs * w.unsqueeze(-1)).sum(1) + self.bo(self.bu(z["EMG"]) * self.bv(z["EEG"]))
                att["sensor"] = w
            else:
                h = z[self.sensors[0]]
            c = B["c"]
            self._z = z
            out = self.ctx(c) + self.d_head(torch.cat([h, c], 1))
            if self.memory:
                for i, m in enumerate(self.sensors):
                    u = sp(self.u_head[m](torch.cat([z[m], c], 1))).squeeze(-1)
                    out = out + self.beta[i] * RCF._memory(torch, B["tmin"], B["same"], u, self.log_tau[i])
            sub = self.subj(GRL.apply(h, lamb)) if lamb > 0 else None
            return out, sub, att
    return ChannelFusion2()


def make_batch(D, C, rows):
    torch = AB._torch()
    B = RCF.make_batch(D, C, rows)
    B["cell"] = torch.tensor(D["act"][rows] * 2 + D["exo01"][rows].astype(int), dtype=torch.long)
    return B


def train(D, C, Y, cfg, opts):
    """opts: sensors, xmodal, memory, task, balanced, ema (decay or 0), aux (weight), moddrop (probability)."""
    torch = AB._torch()
    s, tr = D["s"], D["tr"]
    rng = np.random.default_rng(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    uniq = np.unique(s[tr])
    val_s = rng.choice(uniq, size=int(min(cfg["inner_val_subjects"], max(len(uniq) // 5, 1))), replace=False)
    fit, val = tr[~np.isin(s[tr], val_s)], tr[np.isin(s[tr], val_s)]
    Bf, Bv = make_batch(D, C, fit), make_batch(D, C, val)
    pf = [AB._pairs_within(Y[k][fit], s[fit], None) for k in range(2)]
    pv = [AB._pairs_within(Y[k][val], s[val], None) for k in range(2)]
    wts = []
    for p in pf:
        if opts.get("balanced"):
            owner = s[fit][p[:, 0]]
            cnt = {o: c for o, c in zip(*np.unique(owner, return_counts=True))}
            w = np.array([1.0 / cnt[o] for o in owner])
            w = w / w.mean()
        else:
            w = np.ones(len(p))
        wts.append(torch.tensor(w, dtype=torch.float32))
    pft = [torch.tensor(p, dtype=torch.long) for p in pf]
    sub_ids = {q: i for i, q in enumerate(np.unique(s[fit]))}
    st = torch.tensor([sub_ids[q] for q in s[fit]], dtype=torch.long)
    sensors = opts.get("sensors", ["EMG", "EEG"])
    dims = {m: D[m].shape[1:] for m in sensors}
    n_cell = int(D["act"].max() + 1) * 2
    net = build(dims, C.shape[1], len(sub_ids), n_cell, cfg, opts.get("xmodal", True), opts.get("memory", True),
                opts.get("task", True), opts.get("aux", 0) > 0)
    moddrop, aux_w = float(opts.get("moddrop", 0.0)), float(opts.get("aux", 0.0))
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
    ema_decay = float(opts.get("ema", 0.0))
    ema = {k: v.detach().clone() for k, v in net.state_dict().items()} if ema_decay > 0 else None

    def eval_state():
        return ema if ema is not None else net.state_dict()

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
    best, bad, moved = val_acc(), 0, False
    best_state = {k: v.clone() for k, v in eval_state().items()}
    for ep in range(1, E + 1):
        net.train()
        opt.zero_grad()
        lamb = adv * (2.0 / (1.0 + np.exp(-10.0 * ep / E)) - 1.0)
        Bt = Bf
        if moddrop > 0 and len(sensors) == 2:          # modality dropout: some trials see only one sensor
            r = torch.rand(len(fit))
            Bt = dict(Bf)
            Bt["EMG"] = Bf["EMG"] * (r >= moddrop).float()[:, None, None]
            Bt["EEG"] = Bf["EEG"] * ((r < moddrop) | (r >= 2 * moddrop)).float()[:, None, None]
        sc, sub, _ = net(Bt, lamb)
        loss = sum((wts[k] * sp(-(sc[p[:, 0], k] - sc[p[:, 1], k]))).mean() for k, p in enumerate(pft) if len(p))
        if aux_w > 0 and hasattr(net, "aux"):
            cc = net.ctx(Bt["c"])
            for m in net.sensors:
                sa = cc + net.aux[m](torch.cat([net._z[m], Bt["c"]], 1))
                loss = loss + aux_w * sum((wts[k] * sp(-(sa[p[:, 0], k] - sa[p[:, 1], k]))).mean()
                                          for k, p in enumerate(pft) if len(p))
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
                best, bad, moved = a, 0, True
                best_state = {k: v.clone() for k, v in eval_state().items()}
            else:
                bad += 1
                if bad >= cfg["patience_accum"]:
                    break
    net.load_state_dict(best_state)
    net.eval()
    net.kept_training = moved
    return net


def predict(net, D, C, rows):
    torch = AB._torch()
    with torch.no_grad():
        sc, _, att = net(make_batch(D, C, rows))
    return sc.numpy(), {k: v.numpy() for k, v in att.items()}
