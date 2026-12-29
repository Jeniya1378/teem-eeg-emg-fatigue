"""SPAN (Subject-invariant Pairwise Attention Network), the earlier model trained in stages 0b-0c.

Feature-view encoders, attention over views, pairwise ranking loss and a subject adversary.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

log = logging.getLogger("cdfn_v9.span")

DEFAULTS = dict(
    embed_dim=16,          # per-view projection width
    hidden=32,             # fusion head width
    dropout=0.3,
    weight_decay=1e-3,
    lr=3e-3,
    epochs=200,
    patience=25,           # on held-out TRAINING subjects
    batch_pairs=256,       # pairs sampled per step
    adv_weight=0.3,        # gradient-reversal strength
    inner_val_subjects=5,  # training subjects reserved for early stopping
    seed=0,
)


# ------------------------------------------------------------------ torch pieces
def _torch():
    try:
        import torch
        return torch
    except ImportError as e:
        raise ImportError(
            "SPAN needs PyTorch. Install with:  pip install torch --index-url "
            "https://download.pytorch.org/whl/cpu") from e


def _build(n_feats: List[int], n_subjects: int, cfg: Dict):
    """Per-view linear encoders, attention over views, ranking head, subject head."""
    torch = _torch()
    nn = torch.nn

    class GradReverse(torch.autograd.Function):
        """Identity forward, sign-flipped gradient backward.

        This is what makes the representation subject-INVARIANT rather than merely
        subject-aware: the discriminator descends toward predicting the participant while
        the encoder, receiving the negated gradient, ascends away from letting it.
        """
        @staticmethod
        def forward(ctx, x, lamb):
            ctx.lamb = lamb
            return x.view_as(x)

        @staticmethod
        def backward(ctx, g):
            return -ctx.lamb * g, None

    class SPAN(nn.Module):
        def __init__(self):
            super().__init__()
            d = cfg["embed_dim"]
            # one linear projection per view. Deliberately NOT a hidden stack: at 26
            # effective samples the encoder capacity is the first thing to overfit.
            self.enc = nn.ModuleList([nn.Linear(n, d) for n in n_feats])
            self.norm = nn.ModuleList([nn.LayerNorm(d) for _ in n_feats])
            # attention over views: a learned query scores each view per trial
            self.att_q = nn.Parameter(torch.randn(d) * 0.1)
            self.att_k = nn.Linear(d, d)
            self.drop = nn.Dropout(cfg["dropout"])
            self.head = nn.Sequential(
                nn.Linear(d, cfg["hidden"]), nn.GELU(),
                nn.Dropout(cfg["dropout"]), nn.Linear(cfg["hidden"], 1))
            self.subj = nn.Sequential(
                nn.Linear(d, cfg["hidden"]), nn.GELU(),
                nn.Linear(cfg["hidden"], n_subjects))

        def embed(self, views):
            z = [nm(en(v)) for en, nm, v in zip(self.enc, self.norm, views)]
            Z = torch.stack(z, dim=1)                      # [B, V, d]
            k = self.att_k(Z)                              # [B, V, d]
            a = torch.softmax((k @ self.att_q) / (Z.shape[-1] ** 0.5), dim=1)
            return self.drop((Z * a.unsqueeze(-1)).sum(1)), a

        def forward(self, views, lamb=0.0):
            h, a = self.embed(views)
            score = self.head(h).squeeze(-1)
            sub = self.subj(GradReverse.apply(h, lamb)) if lamb > 0 else None
            return score, sub, a

    return SPAN()


def _pairs_within(y: np.ndarray, subj: np.ndarray, ti: Optional[np.ndarray],
                  margin_sd: float = 0.6) -> np.ndarray:
    """Counter-temporal pairs, as the metric defines them. Returns [[i, j], ...]."""
    thr = margin_sd * float(np.nanstd(y))
    out = []
    for s in np.unique(subj):
        m = np.where(subj == s)[0]
        for a in m:
            for b in m:
                if y[a] - y[b] < thr:
                    continue
                if ti is not None and not (ti[a] < ti[b]):
                    continue
                out.append((a, b))
    return np.array(out, dtype=np.int64) if out else np.zeros((0, 2), np.int64)


def _fit_one(views_tr, y_tr, subj_tr, ti_tr, views_te, cfg) -> np.ndarray:
    """Fit on one outer fold, return predictions for the held-out rows."""
    torch = _torch()
    rng = np.random.default_rng(cfg["seed"])
    torch.manual_seed(cfg["seed"])

    # reserve training subjects for early stopping — never the test subject
    uniq = np.unique(subj_tr)
    n_val = int(min(cfg["inner_val_subjects"], max(len(uniq) // 5, 1)))
    val_s = set(rng.choice(uniq, size=n_val, replace=False).tolist())
    is_val = np.array([s in val_s for s in subj_tr])
    fit_idx, val_idx = np.where(~is_val)[0], np.where(is_val)[0]

    sub_ids = {s: k for k, s in enumerate(np.unique(subj_tr[fit_idx]))}
    y_sub = np.array([sub_ids.get(s, 0) for s in subj_tr], dtype=np.int64)

    Vt = [torch.tensor(v, dtype=torch.float32) for v in views_tr]
    Ve = [torch.tensor(v, dtype=torch.float32) for v in views_te]
    yt = torch.tensor(y_tr, dtype=torch.float32)
    st = torch.tensor(y_sub, dtype=torch.long)

    pairs_fit = _pairs_within(y_tr[fit_idx], subj_tr[fit_idx],
                              ti_tr[fit_idx] if ti_tr is not None else None)
    pairs_val = _pairs_within(y_tr[val_idx], subj_tr[val_idx],
                              ti_tr[val_idx] if ti_tr is not None else None)
    if len(pairs_fit) < 20:
        log.warning("only %d training pairs — SPAN needs more; returning zeros",
                    len(pairs_fit))
        return np.zeros(len(views_te[0]))

    model = _build([v.shape[1] for v in views_tr], len(sub_ids), cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                            weight_decay=cfg["weight_decay"])
    ce = torch.nn.CrossEntropyLoss()
    best, best_state, bad = -np.inf, None, 0

    for ep in range(cfg["epochs"]):
        model.train()
        # adversarial strength ramps in: a discriminator fought from step 0 destabilises
        # the encoder before it has learned anything worth making invariant
        lamb = cfg["adv_weight"] * (2.0 / (1.0 + np.exp(-10 * ep / cfg["epochs"])) - 1.0)
        sel = rng.choice(len(pairs_fit),
                         size=int(min(cfg["batch_pairs"], len(pairs_fit))), replace=False)
        pi = torch.tensor(fit_idx[pairs_fit[sel, 0]], dtype=torch.long)
        pj = torch.tensor(fit_idx[pairs_fit[sel, 1]], dtype=torch.long)
        rows = torch.unique(torch.cat([pi, pj]))

        opt.zero_grad()
        score, sub, _ = model([v[rows] for v in Vt], lamb=lamb)
        pos = {int(r): k for k, r in enumerate(rows.tolist())}
        si = score[torch.tensor([pos[int(x)] for x in pi], dtype=torch.long)]
        sj = score[torch.tensor([pos[int(x)] for x in pj], dtype=torch.long)]
        # pairwise logistic: the model need only order the pair correctly, which is
        # exactly what the reported metric counts
        loss = torch.nn.functional.softplus(-(si - sj)).mean()
        if sub is not None:
            loss = loss + ce(sub, st[rows])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if ep % 2 == 0 and len(pairs_val) >= 10:
            model.eval()
            with torch.no_grad():
                sc, _, _ = model([v for v in Vt], lamb=0.0)
            sc = sc.numpy()
            a = sc[val_idx[pairs_val[:, 0]]]
            b = sc[val_idx[pairs_val[:, 1]]]
            acc = float((a > b).mean() + 0.5 * (a == b).mean())
            if acc > best + 1e-5:
                best, bad = acc, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= cfg["patience"]:
                    break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        out, _, _ = model(Ve, lamb=0.0)
    return out.numpy()


# ------------------------------------------------------------------ public API
def run(views: List[np.ndarray], y: np.ndarray, subj: np.ndarray,
        ti: Optional[np.ndarray] = None, cfg: Optional[Dict] = None
        ) -> Tuple[np.ndarray, Dict]:
    """LOSO predictions from SPAN.

    `views` is a list of per-trial matrices — one per head view plus the EMG block. Each is
    standardised per subject before entering, which is label-free and therefore legal on a
    held-out participant.
    """
    c = dict(DEFAULTS, **(cfg or {}))
    V = []
    for X in views:
        Z = np.nan_to_num(np.asarray(X, float)).copy()
        for s in np.unique(subj):                 # per-subject z, label-free
            m = subj == s
            Z[m] = (Z[m] - Z[m].mean(0)) / (Z[m].std(0) + 1e-8)
        V.append(np.nan_to_num(Z))

    out = np.zeros(len(y))
    n_fit = 0
    for s in np.unique(subj):
        te, tr = subj == s, subj != s
        if tr.sum() < 20 or np.nanstd(y[tr]) < 1e-9:
            continue
        try:
            out[te] = _fit_one([v[tr] for v in V], y[tr], subj[tr],
                               ti[tr] if ti is not None else None,
                               [v[te] for v in V], c)
            n_fit += 1
        except Exception as e:
            log.warning("SPAN fold %s failed (%s) — that subject keeps a zero score "
                        "and is visible as such", s, type(e).__name__)
    return out, {"status": "ok" if n_fit else "no_folds_fit", "n_folds_fit": n_fit,
                 "n_views": len(V), "config": c}


# ------------------------------------------------------------------ self test
def self_test() -> int:
    """Synthetic data with known structure. Verifies the machinery, not the science."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    rng = np.random.default_rng(0)
    n_sub, per = 12, 30
    subj = np.repeat([f"P{i:02d}" for i in range(n_sub)], per)
    n = len(subj)
    ti = np.tile([1., 2., 3.], n // 3 + 1)[:n]
    sig = rng.normal(size=n)
    views = [np.column_stack([sig * w + rng.normal(0, 1.2, n) for w in (1.0, .7, .4)]
                             + [rng.normal(size=(n, 12))])
             for _ in range(4)]
    # a subject-specific offset the adversarial branch should learn to ignore
    off = {s: rng.normal(0, 2) for s in np.unique(subj)}
    views[0] = views[0] + np.array([off[s] for s in subj])[:, None]
    y = sig + 0.25 * ti / 3 + rng.normal(0, .5, n)
    for s in np.unique(subj):
        m = subj == s
        y[m] = (y[m] - y[m].mean()) / (y[m].std() + 1e-9)

    sc, dg = run(views, y, subj, ti, cfg=dict(epochs=60, patience=10, seed=0))
    pr = _pairs_within(y, subj, ti)
    a, b = sc[pr[:, 0]], sc[pr[:, 1]]
    auc = float((a > b).mean() + 0.5 * (a == b).mean())
    print(f"\nSPAN self-test: {dg['n_folds_fit']} folds | {len(pr)} counter-temporal "
          f"pairs | pairwise accuracy {auc:.4f}")
    print("expect clearly above 0.5 on this fixture; the number itself is meaningless")
    return 0 if auc > 0.5 else 1


if __name__ == "__main__":
    import sys
    if "--self-test" in sys.argv:
        raise SystemExit(self_test())
    print(__doc__)
