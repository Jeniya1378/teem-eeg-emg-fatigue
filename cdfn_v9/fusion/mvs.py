"""Multi-view stacked fusion (MVS), an earlier comparison model of stages 0b-0c."""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .intermediate import _standardise, find_modulators

log = logging.getLogger("cdfn_v9.fusion.mvs")

BASE_INHERITED = "inherited_intermediate"


# ------------------------------------------------------------------ level 0
def oof_column(Xtr: np.ndarray, ytr: np.ndarray, subj_tr: np.ndarray, Xte: np.ndarray,
               alphas: List[float], n_inner: int = 4, seed: int = 0
               ) -> Tuple[np.ndarray, np.ndarray]:
    """One base learner -> (out-of-fold train column, test column).

    Train rows are predicted by models that never saw them, grouped by subject. Test rows
    are predicted by one model fitted on all training rows.
    """
    from sklearn.linear_model import Ridge, RidgeCV
    from sklearn.model_selection import GroupKFold

    tr_col = np.zeros(len(Xtr))
    if Xtr.shape[1] == 0:
        return tr_col, np.zeros(len(Xte))
    groups = np.unique(subj_tr)
    if len(groups) >= 2:
        gkf = GroupKFold(n_splits=int(min(n_inner, len(groups))))
        for a, b in gkf.split(Xtr, ytr, groups=subj_tr):
            if np.std(ytr[a]) < 1e-12:
                continue
            A, Bx = _standardise(Xtr[a], Xtr[b])
            try:
                tr_col[b] = RidgeCV(alphas=alphas).fit(A, ytr[a]).predict(Bx)
            except Exception:
                try:
                    tr_col[b] = Ridge(alpha=alphas[-1]).fit(A, ytr[a]).predict(Bx)
                except Exception:
                    pass
    A, Bx = _standardise(Xtr, Xte)
    try:
        te_col = RidgeCV(alphas=alphas).fit(A, ytr).predict(Bx)
    except Exception:
        te_col = np.zeros(len(Xte))
    return tr_col, te_col


def shared_view_code(views: List[Tuple[str, np.ndarray]], train_mask: np.ndarray,
                     n_comp: int, seed: int) -> np.ndarray:
    """Unsupervised shared latent across all views — a linear autoencoder bottleneck.

    Eight views of the same EEG are highly redundant; the shared component is what they
    agree on and the residuals are what each view uniquely adds. A truncated PCA on the
    CONCATENATED views is exactly the bottleneck of a linear autoencoder, and it is fitted
    WITHOUT LABELS, so it can use every training trial without any risk of target leakage.
    That is the property that makes an encoder safe at n=26 subjects: the supervised part
    is what overfits, not the representation learning.
    """
    from sklearn.decomposition import PCA
    if len(views) < 2:
        return np.zeros((train_mask.shape[0], 0))
    X = np.column_stack([v for _, v in views])
    k = int(min(n_comp, X.shape[1], max(int(train_mask.sum()) - 1, 1)))
    if k < 2:
        return np.zeros((len(X), 0))
    try:
        pc = PCA(n_components=k, random_state=seed).fit(np.nan_to_num(X[train_mask]))
        return pc.transform(np.nan_to_num(X))
    except Exception:
        return np.zeros((len(X), 0))


def kernel_map(X: np.ndarray, train_mask: np.ndarray, n_components: int,
               gamma_mult: float, seed: int) -> np.ndarray:
    """Nystroem RBF map of an arbitrary matrix, landmarks from TRAINING rows only.

    Separated from `kernel_block` so a SINGLE VIEW can be mapped, not just the concatenated
    blocks. The fold weights showed `view:raw:detrended` carrying the largest mean weight
    (0.147, used in 26/26 folds) and the two kernel columns together carrying 0.196 — the
    two strongest mechanisms in the stack. Applying the kernel to that view combines them
    instead of making them compete for meta weight.
    """
    from sklearn.kernel_approximation import Nystroem
    if X.shape[1] == 0 or train_mask.sum() < 8:
        return np.zeros((len(X), 0))
    rng = np.random.default_rng(seed)
    T = np.nan_to_num(X[train_mask])
    idx = rng.choice(len(T), size=int(min(300, len(T))), replace=False)
    S = T[idx]
    d2 = np.sum((S[:, None, :] - S[None, :, :]) ** 2, axis=-1)
    med = float(np.median(d2[d2 > 0])) if (d2 > 0).any() else 1.0
    k = int(min(n_components, train_mask.sum() - 1))
    if k < 2:
        return np.zeros((len(X), 0))
    try:
        ny = Nystroem(kernel="rbf", gamma=gamma_mult / max(med, 1e-9),
                      n_components=k, random_state=seed)
        ny.fit(T)
        return ny.transform(np.nan_to_num(X))
    except Exception:
        return np.zeros((len(X), 0))


def kernel_block(Xe: np.ndarray, Xh: np.ndarray, train_mask: np.ndarray,
                 n_components: int, gamma_mult: float, seed: int) -> np.ndarray:
    """Nystroem RBF map of the concatenated blocks, fitted on TRAINING rows only.

    XKF lost overall on `y_composite` (-0.0077) yet still improved 10 of 26 subjects. That
    is precisely the profile a stacker can exploit and a single model cannot: a
    non-negative meta-weight can pick the kernel column up on the folds where it helps and
    leave it at zero elsewhere. Offering nonlinearity as ONE BASE LEARNER rather than as the
    whole model turns a per-fold liability into an option.

    Bandwidth uses the median heuristic so `gamma_mult` is scale-free.
    """
    X = np.column_stack([b for b in (Xe, Xh) if b.shape[1]]) \
        if (Xe.shape[1] or Xh.shape[1]) else np.zeros((len(Xe), 0))
    return kernel_map(X, train_mask, n_components, gamma_mult, seed)


def inherited_design(Xe: np.ndarray, Xh: np.ndarray, Mod: np.ndarray,
                     top_k: int, train_mask: np.ndarray) -> np.ndarray:
    """`[X_emg | X_head | X_emg_topk (x) modulator]` — the inherited intermediate design.

    Top-k is ranked on TRAINING variance only, so the column selection never sees the
    held-out subject.
    """
    blocks = [b for b in (Xe, Xh) if b.shape[1]]
    if Mod.shape[1] and Xe.shape[1] and top_k:
        k = min(top_k, Xe.shape[1])
        top = np.argsort(-np.nanvar(Xe[train_mask], 0))[:k]
        blocks.append(np.column_stack([Xe[:, top] * Mod[:, [j]]
                                       for j in range(Mod.shape[1])]))
    return np.column_stack(blocks) if blocks else np.zeros((len(Xe), 0))


# ------------------------------------------------------------------ level 1
def nnls_ridge(Z: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    """Non-negative ridge: minimise ||y - Zw||^2 + lam||w||^2 subject to w >= 0.

    Solved as a non-negative least squares on the Tikhonov-augmented system, which is exact
    rather than an approximation — appending sqrt(lam)*I to Z and zeros to y adds precisely
    lam||w||^2 to the objective, and `nnls` then enforces the constraint.
    """
    from scipy.optimize import nnls
    k = Z.shape[1]
    Za = np.vstack([Z, np.sqrt(max(lam, 0.0)) * np.eye(k)])
    ya = np.concatenate([y, np.zeros(k)])
    try:
        w, _ = nnls(Za, ya)
    except Exception:
        w = np.zeros(k)
        w[0] = 1.0
    return w


def ct_auroc(pred: np.ndarray, y: np.ndarray, subj: np.ndarray,
             ti: Optional[np.ndarray], margin_sd: float = 0.6) -> float:
    """Within-subject counter-temporal pairwise AUROC — the metric actually reported."""
    sd = float(np.nanstd(y))
    if len(y) < 4 or sd < 1e-12:
        return -np.inf
    thr, accs = margin_sd * sd, []
    for s in np.unique(subj):
        m = np.where(subj == s)[0]
        hits = []
        for a in m:
            for b in m:
                if y[a] - y[b] < thr:
                    continue
                if ti is not None and not (ti[a] < ti[b]):
                    continue
                hits.append(1.0 if pred[a] > pred[b]
                            else (0.5 if pred[a] == pred[b] else 0.0))
        if len(hits) >= 3:
            accs.append(float(np.mean(hits)))
    return float(np.mean(accs)) if accs else -np.inf


# ------------------------------------------------------------------ context-conditioned attention
def context_matrix(df: pd.DataFrame, metadata: Optional[pd.DataFrame],
                   subj: np.ndarray, train_mask: np.ndarray,
                   target: str = "") -> Tuple[np.ndarray, List[str]]:
    """Per-trial context used to condition the meta-weights. Label-free by construction.

    Every column here is either experimental metadata or a signal-quality statistic, so none
    of it touches the target and all of it is legal on a held-out subject. That is the whole
    reason this can be a per-TRIAL gate when the five per-SUBJECT gates failed: those used
    statistical reliability proxies that had to be estimated from the model's own behaviour,
    whereas these are measured independently of it.

    Standardised on TRAINING rows only.
    """
    cols, names = [], []
    # CIRCULARITY GUARD, exo. `exo` is ordinary metadata on the fatigue and posture targets,
    # but on `y_exo` it IS the label — an attention gate handed the exo column could route
    # weight using the answer. Same reasoning as the posture guard below.
    exo_ok = str(target) != "y_exo"
    if not exo_ok and "exo" in df.columns:
        log.info("MVS attention: exo excluded from the context vector for target %r "
                 "(it is the label)", target)
    if exo_ok and "exo" in df.columns:
        cols.append(df["exo"].to_numpy(float)); names.append("exo")
    # CIRCULARITY GUARD. The posture one-hot is ordinary metadata on a fatigue target, but
    # on a `y_post_*` target it IS the label: an attention gate handed C(posture) could
    # route weight using the answer, and the resulting AUROC would measure the context
    # vector rather than the physiology. Everything else here — exo, motion band energy,
    # impedance, line noise, signal variance, theta/beta — is measured independently of
    # both targets and stays.
    posture_ok = not str(target).startswith("y_post_")
    if not posture_ok and "posture" in df.columns:
        log.info("MVS attention: posture excluded from the context vector for target %r "
                 "(it is the label)", target)
    if posture_ok and "posture" in df.columns:
        # posture one-hot, minus one level to avoid collinearity with the bias term
        lv = sorted(set(df.loc[train_mask, "posture"].astype(str)))
        p_all = df["posture"].astype(str).to_numpy()
        for level in lv[:-1]:
            cols.append((p_all == level).astype(float)); names.append(f"post_{level}")
    if metadata is not None and len(metadata):
        for nm in ("motion_band_energy", "impedance_proxy", "line_noise_ratio",
                   "signal_variance", "theta_beta_ratio"):
            if nm in metadata.columns:
                cols.append(np.nan_to_num(metadata[nm].to_numpy(float))); names.append(nm)
    if not cols:
        return np.ones((len(df), 1)), ["bias_only"]
    C = np.column_stack(cols)
    mu, sd = C[train_mask].mean(0), C[train_mask].std(0) + 1e-8
    C = np.nan_to_num((C - mu) / sd)
    return np.column_stack([C, np.ones(len(C))]), names + ["bias"]


def fit_attention(Z: np.ndarray, C: np.ndarray, y: np.ndarray, w0: np.ndarray,
                  lam: float, steps: int, lr: float, seed: int) -> np.ndarray:
    """Learn G in  w(x) = softmax(C(x) @ G),  yhat = sum_i w_i(x) * Z_i(x).

    ATTENTION OVER BASE LEARNERS. The meta-weights stop being one constant vector per fold
    and become a function of the trial's physical context. The fold diagnostics motivate
    this directly: different RBF bandwidths win on different folds (kernel g=0.1 in 21/26,
    kview g=2.0 in 25/26), which is fold-level evidence of the same heterogeneity this
    models at trial level.

    NESTING. G is initialised so that softmax(C @ G) reproduces `w0`, the fixed non-negative
    weights, through the bias row alone with all context rows at zero. Step 0 is therefore
    EXACTLY the existing meta-learner, and gradient descent can only move away from it if
    the training objective improves. With `steps=0` the two are identical.

    Parameter count is deliberately small: (n_context + 1) x n_base, roughly 250 for a
    typical fold against ~950 training trials — the same order as the ridge already being
    fitted, and far below what a transformer or a learned Q/K/V projection would need at
    n=26 subjects.
    """
    n_ctx, k = C.shape[1], Z.shape[1]
    G = np.zeros((n_ctx, k))
    # bias row reproduces w0 through the softmax; context rows start at zero
    p = np.clip(w0, 1e-6, None)
    p = p / p.sum()
    G[-1, :] = np.log(p)
    if steps <= 0:
        return G

    yc = y - y.mean()
    best_G, best_loss = G.copy(), np.inf
    for _ in range(int(steps)):
        S = C @ G
        S -= S.max(1, keepdims=True)
        E = np.exp(S)
        W = E / (E.sum(1, keepdims=True) + 1e-12)          # [n, k]
        pred = np.sum(W * Z, 1)
        r = pred - yc
        loss = float(np.mean(r ** 2) + lam * np.mean(G[:-1] ** 2))
        if loss < best_loss:
            best_loss, best_G = loss, G.copy()
        # dL/dS for a softmax-weighted sum
        base = (Z - pred[:, None])
        dS = (2.0 / len(yc)) * r[:, None] * W * base
        grad = C.T @ dS
        grad[:-1] += 2.0 * lam * G[:-1] / max(G[:-1].size, 1)
        G -= lr * grad
        if not np.isfinite(G).all():
            return best_G
    return best_G


def attention_predict(Z: np.ndarray, C: np.ndarray, G: np.ndarray) -> np.ndarray:
    S = C @ G
    S -= S.max(1, keepdims=True)
    E = np.exp(S)
    W = E / (E.sum(1, keepdims=True) + 1e-12)
    return np.sum(W * Z, 1)


# ------------------------------------------------------------------ driver
def run(emg_feats: pd.DataFrame, head_feats: pd.DataFrame, y: np.ndarray,
        df: pd.DataFrame, cfg: Dict, seed: int = 0,
        emg_quality: Optional[Dict[str, float]] = None,
        metadata: Optional[pd.DataFrame] = None,
        blocks: Optional[Dict[str, bool]] = None,
        target: str = "",
        fold_ids: Optional[np.ndarray] = None,
        head_frames: Optional[Dict[str, Dict[str, pd.DataFrame]]] = None
        ) -> Tuple[np.ndarray, Dict]:
    """LOSO multi-view stacked fusion.

    `head_frames` is the {scheme: {view: DataFrame}} structure `features/views.py` returns.
    Without it MVS has only the default head view and degenerates to a two-learner stack,
    which is reported rather than silently accepted.
    """
    from ..arms.emg_arm import per_subject_z

    V = cfg["v9"]
    B = {"views": True, "emg_base": True, "kernel_base": True, **(blocks or {})}
    subj = df["participant"].to_numpy()
    ti = df["trial_index"].to_numpy(float) if "trial_index" in df.columns else None
    alphas = list(V.get("intermediate_alphas", [1.0, 10.0, 100.0, 1000.0]))
    top_k = int(V.get("interaction_top_k_emg", 24))
    lam = float(V.get("mvs_meta_lambda", 1.0))
    margin = float(V.get("mvs_guard_margin", 0.0))
    max_views = int(V.get("mvs_max_views", 8))
    k_comp = int(V.get("mvs_kernel_components", 96))
    k_mults = list(V.get("mvs_kernel_gamma_mults", [0.25, 1.0]))
    # views that earned < 0.005 mean weight across 26 folds are excluded by name rather
    # than by a weight threshold: a base learner that is never selected still costs an
    # inner-CV fit per fold and adds a collinear column the meta-ridge must penalise.
    drop = set(V.get("mvs_drop_views", []))
    kernel_views = list(V.get("mvs_kernel_views", []))
    kv_mults = list(V.get("mvs_kernel_view_gamma_mults", [0.5, 1.0]))
    meta_mode = str(V.get("mvs_meta", "nnls"))
    att_steps = int(V.get("mvs_attention_steps", 300))
    att_lr = float(V.get("mvs_attention_lr", 0.05))
    att_lam = float(V.get("mvs_attention_l2", 1.0))
    enc_comp = int(V.get("mvs_encoder_components", 0))

    Xe_raw = emg_feats.to_numpy(float) if len(emg_feats.columns) else np.zeros((len(df), 0))
    Xh_raw = head_feats.to_numpy(float) if len(head_feats.columns) else np.zeros((len(df), 0))
    if Xe_raw.shape[1] == 0 and Xh_raw.shape[1] == 0:
        return np.zeros(len(df)), {"status": "no_features"}

    Xe = per_subject_z(Xe_raw, subj) if Xe_raw.shape[1] else Xe_raw
    Xh = per_subject_z(Xh_raw, subj) if Xh_raw.shape[1] else Xh_raw
    mod_cols = find_modulators(head_feats, cfg)
    Mod = (per_subject_z(head_feats[mod_cols].to_numpy(float), subj) if mod_cols
           else np.zeros((len(df), 0)))

    # the extra head views — the information this model exists to use
    views: List[Tuple[str, np.ndarray]] = []
    drop = set(V.get("mvs_drop_views", []))
    if B["views"] and head_frames:
        for scheme, vd in head_frames.items():
            for vname, fr in vd.items():
                name = f"{scheme}:{vname}"
                if len(views) >= max_views or not len(fr.columns) or name in drop:
                    continue
                if f"{scheme}:{vname}" in drop:
                    continue
                try:
                    views.append((name, per_subject_z(fr.to_numpy(float), subj)))
                except Exception:
                    continue
    if not views:
        log.warning("MVS: no head views supplied (pass head_frames=...) — the stack "
                    "degenerates to the inherited design plus an EMG base learner")

    # OUTER SPLIT. Defaults to participant, which is leave-one-subject-out. Passing an
    # explicit `fold_ids` array substitutes any other partition — the point of the
    # protocol comparison is that ONLY this changes, so any difference in score is
    # attributable to the split and not to a second altered variable.
    outer = np.asarray(fold_ids) if fold_ids is not None else subj

    out = np.zeros(len(df))
    picks, n_fit, n_fallback, n_attention = [], 0, 0, 0

    for s in np.unique(outer):
        te, tr = outer == s, outer != s
        if tr.sum() < 8 or np.nanstd(y[tr]) < 1e-9:
            continue
        try:
            names, Ztr, Zte = [], [], []

            D = inherited_design(Xe, Xh, Mod, top_k, tr)
            a, b = oof_column(D[tr], y[tr], subj[tr], D[te], alphas, seed=seed)
            names.append(BASE_INHERITED)
            Ztr.append(a)
            Zte.append(b)

            for vname, Xv in views:
                a, b = oof_column(Xv[tr], y[tr], subj[tr], Xv[te], alphas, seed=seed)
                names.append(f"view:{vname}")
                Ztr.append(a)
                Zte.append(b)

            if B["kernel_base"]:
                for gm in k_mults:
                    K = kernel_block(Xe, Xh, tr, k_comp, float(gm), seed)
                    if K.shape[1]:
                        a, b = oof_column(K[tr], y[tr], subj[tr], K[te], alphas, seed=seed)
                        names.append(f"kernel:g{gm}")
                        Ztr.append(a)
                        Zte.append(b)

            # per-view kernels: RBF on the single strongest view, not just the
            # concatenated blocks
            if B["kernel_base"] and kernel_views:
                for vname, Xv in views:
                    if vname not in kernel_views:
                        continue
                    for gm in kv_mults:
                        Kv = kernel_map(Xv, tr, k_comp, float(gm), seed)
                        if Kv.shape[1]:
                            a, b = oof_column(Kv[tr], y[tr], subj[tr], Kv[te],
                                              alphas, seed=seed)
                            names.append(f"kview:{vname}:g{gm}")
                            Ztr.append(a)
                            Zte.append(b)

            if enc_comp and B.get("encoder_base", True) and len(views) >= 2:
                Enc = shared_view_code(views, tr, enc_comp, seed)
                if Enc.shape[1]:
                    a, b = oof_column(Enc[tr], y[tr], subj[tr], Enc[te], alphas, seed=seed)
                    names.append("shared_view_code")
                    Ztr.append(a)
                    Zte.append(b)

            if B["emg_base"] and Xe.shape[1]:
                a, b = oof_column(Xe[tr], y[tr], subj[tr], Xe[te], alphas, seed=seed)
                names.append("emg_only")
                Ztr.append(a)
                Zte.append(b)

            Ztr = np.column_stack(Ztr)
            Zte = np.column_stack(Zte)
            mu, sd = Ztr.mean(0), Ztr.std(0) + 1e-9
            Ztr_s, Zte_s = (Ztr - mu) / sd, (Zte - mu) / sd
            yc = y[tr] - y[tr].mean()

            # SELECT THE META PENALTY IN-FOLD, not from config.
            # The level-1 columns are already out-of-fold, so scoring the stack on the
            # training rows is an honest estimate and never touches the held-out subject.
            # Hardcoding lambda is the defect that cost PC-VCF its margin, and the
            # diagnostics said the same thing here: inner-CV gain +0.0269 against a
            # realised +0.0051 is meta-learner overfitting, which is exactly what this
            # penalty controls.
            lam_grid = [float(x) for x in V.get("mvs_meta_lambda_grid", [])] or [lam]
            best_w, best_lam, best_sc = None, lam, -np.inf
            for lg in lam_grid:
                w_try = nnls_ridge(Ztr_s, yc, lg)
                sc_try = ct_auroc(Ztr_s @ w_try, y[tr], subj[tr],
                                  ti[tr] if ti is not None else None,
                                  float(V.get("margin_sd", 0.6)))
                if np.isfinite(sc_try) and sc_try > best_sc:
                    best_w, best_lam, best_sc = w_try, lg, sc_try
            w = best_w if best_w is not None else nnls_ridge(Ztr_s, yc, lam)
            stack_pred_tr = Ztr_s @ w
            base_pred_tr = Ztr_s[:, 0]
            s_stack = ct_auroc(stack_pred_tr, y[tr], subj[tr],
                               ti[tr] if ti is not None else None,
                               float(V.get("margin_sd", 0.6)))
            s_base = ct_auroc(base_pred_tr, y[tr], subj[tr],
                              ti[tr] if ti is not None else None,
                              float(V.get("margin_sd", 0.6)))

            att_G, used_attention = None, False
            if meta_mode == "attention":
                Ctx_all, ctx_names = context_matrix(df, metadata, subj, tr, target)
                att_G = fit_attention(Ztr_s, Ctx_all[tr], yc, w, att_lam, att_steps,
                                      att_lr, seed)
                att_pred_tr = attention_predict(Ztr_s, Ctx_all[tr], att_G)
                s_att = ct_auroc(att_pred_tr, y[tr], subj[tr],
                                 ti[tr] if ti is not None else None,
                                 float(V.get("margin_sd", 0.6)))
                # the attention gate must beat the FIXED weights on training subjects.
                # It is initialised to reproduce them exactly, so this compares a strict
                # generalisation of the meta-learner against its own starting point.
                if np.isfinite(s_att) and s_att >= s_stack + margin:
                    used_attention, stack_pred_tr, s_stack = True, att_pred_tr, s_att
                else:
                    att_G = None

            # guard: the stack must beat the inherited base learner on TRAINING subjects
            if not (np.isfinite(s_stack) and np.isfinite(s_base)
                    and s_stack >= s_base + margin):
                w = np.zeros(len(names))
                w[0] = 1.0
                att_G, used_attention = None, False
                n_fallback += 1

            if used_attention and att_G is not None:
                out[te] = attention_predict(Zte_s, Ctx_all[te], att_G)
                n_attention += 1
            else:
                out[te] = Zte_s @ w
            n_fit += 1
            nz = {n: round(float(v), 4) for n, v in zip(names, w) if v > 1e-8}
            picks.append({"held_out_subject": str(s), "n_base": len(names),
                          "n_nonzero_weights": len(nz),
                          "weight_inherited": round(float(w[0]), 4),
                          "meta_lambda": best_lam,
                          "meta_mode": "attention" if used_attention else "nnls",
                          "stack_cv_ct": round(s_stack, 4) if np.isfinite(s_stack) else np.nan,
                          "base_cv_ct": round(s_base, 4) if np.isfinite(s_base) else np.nan,
                          "weights": nz})
        except Exception as e:
            log.warning("MVS fold %s failed (%s) — that subject keeps a zero score and is "
                        "visible as such", s, type(e).__name__)

    pk = pd.DataFrame(picks)
    diag = {"status": "ok" if n_fit else "no_folds_fit", "n_folds_fit": n_fit,
            "n_folds_fell_back": n_fallback, "n_views": len(views),
            "outer_split": "custom" if fold_ids is not None else "loso",
            "meta_mode": meta_mode, "n_folds_attention": n_attention,
            "encoder_components": enc_comp,
            "view_names": [v for v, _ in views], "blocks": B,
            "median_meta_lambda": (float(pk.meta_lambda.median())
                                   if len(pk) and "meta_lambda" in pk else None),
            "median_weight_inherited": (float(pk.weight_inherited.median())
                                        if len(pk) else None),
            "median_nonzero_weights": (float(pk.n_nonzero_weights.median())
                                       if len(pk) else None),
            "selection": pk.to_dict("records") if len(pk) else []}
    log.info("MVS: %d folds | %d base learners (%d views) | %d/%d fell back to the "
             "inherited design | median weight on inherited %s | median non-zero weights %s",
             n_fit, len(views) + 1 + int(B["emg_base"] and Xe.shape[1] > 0), len(views),
             n_fallback, n_fit, diag["median_weight_inherited"],
             diag["median_nonzero_weights"])
    return out, diag
