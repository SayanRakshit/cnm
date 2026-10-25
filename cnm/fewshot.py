"""Few-shot inference: closed-form task metrics from shots, prototypes / exemplar aggregation.

For a task the encoder never saw, the task metric W_t is *estimated in closed form* from
K shots per class (no gradient steps, milliseconds on a phone):

  identity    : u = z                                   (AnySimLite-style raw prototype voting)
  whiten      : u = Σ̂^{-1/2}(z - m)                     (Mahalanobis / Simple-CNAPS-style, rank d)
  lda         : u = P_lda^T Σ̂^{-1/2}(z - m), rank <= C-1  (Fisher discriminant directions)
  whiten_pca  : u = P_r^T Σ̂^{-1/2}(z - m), rank r      (top-r PCs of the whitened support; stores d x r)

Σ̂ is the Ledoit-Wolf-shrunk within-class covariance — mandatory, because with d=64 and
20 shots/class a binary task has n=40 < d and the plain estimate is singular.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.covariance import ledoit_wolf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score

from .config import FewShotConfig
from .utils import log


@dataclass
class Projector:
    mean: np.ndarray  # [d]
    W: np.ndarray  # [d, r]
    method: str = "trained"

    def apply(self, z: np.ndarray) -> np.ndarray:
        u = (z - self.mean) @ self.W
        return u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-8)

    @property
    def rank(self) -> int:
        return self.W.shape[1]

    @property
    def n_params(self) -> int:
        return int(self.W.size + (self.mean != 0).any() * self.mean.size)


def trained_projector(W: np.ndarray) -> Projector:
    return Projector(np.zeros(W.shape[0], dtype=np.float32), W.astype(np.float32), "trained")


def _inv_sqrt(S: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    lam, V = np.linalg.eigh(S)
    lam = np.clip(lam, eps, None)
    return (V * lam ** -0.5) @ V.T


def shrunk_within_cov(z: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    res = z.copy()
    for c in np.unique(y):
        m = y == c
        res[m] -= z[m].mean(0)
    S, shrink = ledoit_wolf(res, assume_centered=True)
    return S, float(shrink)


def fit_closed_form(z_s: np.ndarray, y_s: np.ndarray, method: str = "whiten_pca", rank: int = 16) -> Projector:
    z_s = z_s.astype(np.float64)
    d = z_s.shape[1]
    if method == "identity":
        return Projector(np.zeros(d, dtype=np.float32), np.eye(d, dtype=np.float32), method)
    m = z_s.mean(0)
    S, _ = shrunk_within_cov(z_s, y_s)
    Sinv = _inv_sqrt(S)
    if method == "whiten":
        return Projector(m.astype(np.float32), Sinv.astype(np.float32), method)
    Zw = (z_s - m) @ Sinv
    if method == "lda":
        classes = np.unique(y_s)
        r = int(min(rank, max(1, len(classes) - 1)))
        SB = np.zeros((d, d))
        for c in classes:
            mu = Zw[y_s == c].mean(0)
            SB += (y_s == c).sum() * np.outer(mu, mu)
        lam, V = np.linalg.eigh(SB / len(y_s))
        P = V[:, ::-1][:, :r]
    elif method == "whiten_pca":
        r = int(min(rank, d))
        lam, V = np.linalg.eigh(Zw.T @ Zw / len(y_s))
        P = V[:, ::-1][:, :r]
    else:
        raise ValueError(f"unknown closed-form method {method}")
    return Projector(m.astype(np.float32), (Sinv @ P).astype(np.float32), method)


def prototypes(u_s: np.ndarray, y_s: np.ndarray, n_classes: int) -> np.ndarray:
    P = np.zeros((n_classes, u_s.shape[1]), dtype=np.float32)
    for c in range(n_classes):
        m = y_s == c
        if m.any():
            v = u_s[m].mean(0)
            P[c] = v / max(np.linalg.norm(v), 1e-8)
    return P


def class_scores(u_q: np.ndarray, u_s: np.ndarray, y_s: np.ndarray, n_classes: int,
                 aggregation: str = "prototype", topk: int = 3) -> np.ndarray:
    """[Q, C] similarity score of each query to each class."""
    if aggregation == "prototype":
        return u_q @ prototypes(u_s, y_s, n_classes).T
    S = u_q @ u_s.T  # [Q, n_s]
    out = np.full((u_q.shape[0], n_classes), -1.0, dtype=np.float32)
    for c in range(n_classes):
        m = y_s == c
        if not m.any():
            continue
        Sc = S[:, m]
        if aggregation == "mean":
            out[:, c] = Sc.mean(1)
        elif aggregation == "max":
            out[:, c] = Sc.max(1)
        elif aggregation == "topk":
            k = min(topk, Sc.shape[1])
            out[:, c] = np.sort(Sc, axis=1)[:, -k:].mean(1)
        else:
            raise ValueError(aggregation)
    return out


def sample_shots(y: np.ndarray, shots: int, rng: np.random.Generator) -> np.ndarray:
    idx = []
    for c in np.unique(y):
        pool = np.where(y == c)[0]
        idx.extend(rng.choice(pool, size=min(shots, len(pool)), replace=False).tolist())
    return np.array(sorted(idx))


def fewshot_classify(z_train: np.ndarray, y_train: np.ndarray, z_test: np.ndarray, y_test: np.ndarray,
                     n_classes: int, cfg: FewShotConfig, seed: int = 0, projector: Projector | None = None,
                     method: str | None = None) -> dict:
    """Repeated draws of `shots` exemplars/class; projector=None -> closed-form fit from the shots."""
    method = method or cfg.method
    assert cfg.n_draws >= 1
    rng = np.random.default_rng(seed)
    accs, f1s = [], []
    rank = 0
    for _ in range(cfg.n_draws):
        idx = sample_shots(y_train, cfg.shots, rng)
        if projector is None and method == "lr":  # discriminative alternative: LR on the frozen embedding
            pred = fit_lr(z_train[idx], y_train[idx]).predict(z_test)
            rank = z_train.shape[1]
        else:
            proj = projector if projector is not None else fit_closed_form(z_train[idx], y_train[idx], method, cfg.rank)
            u_s, u_q = proj.apply(z_train[idx]), proj.apply(z_test)
            pred = class_scores(u_q, u_s, y_train[idx], n_classes, cfg.aggregation, cfg.topk).argmax(1)
            method, rank = proj.method, int(proj.rank)
        accs.append(float((pred == y_test).mean()))
        f1s.append(float(f1_score(y_test, pred, average="macro")))
    return {"acc": float(np.mean(accs)), "acc_std": float(np.std(accs)), "f1": float(np.mean(f1s)),
            "f1_std": float(np.std(f1s)), "draws": accs, "method": method, "rank": rank}


def fit_lr(z_s: np.ndarray, y_s: np.ndarray, C: float = 1.0):
    return LogisticRegression(C=C, max_iter=2000).fit(z_s, y_s)


def fewshot_multilabel(z_train, Y_train, z_test, Y_test, cfg: FewShotConfig, seed: int = 0,
                       projector: Projector | None = None, method: str | None = None) -> dict:
    """Each label = a binary sub-task with its own pos/neg prototypes; score = s(pos) - s(neg); ROC-AUC."""
    method = method or cfg.method
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(cfg.n_draws):
        per_label = []
        for l in range(Y_train.shape[1]):
            y = Y_train[:, l]
            idx = sample_shots(y, cfg.shots, rng)
            if projector is None and method == "lr":
                score = fit_lr(z_train[idx], y[idx]).decision_function(z_test)
            else:
                proj = projector if projector is not None else fit_closed_form(z_train[idx], y[idx], method, cfg.rank)
                u_s, u_q = proj.apply(z_train[idx]), proj.apply(z_test)
                sc = class_scores(u_q, u_s, y[idx], 2, cfg.aggregation, cfg.topk)
                score = sc[:, 1] - sc[:, 0]
            if l == 0 and float(np.std(score)) < 1e-7:
                log.warning("multilabel scores are constant (embedding collapse or all-zero embeddings) -> AUC will be 0.5")
            if len(np.unique(Y_test[:, l])) == 2:
                per_label.append(roc_auc_score(Y_test[:, l], score))
        aucs.append(float(np.mean(per_label)))
    return {"auc": float(np.mean(aucs)), "auc_std": float(np.std(aucs)), "draws": aucs, "method": method}


def pair_threshold(sim: np.ndarray, y: np.ndarray) -> float:
    """Threshold maximising F1 on (sim, y)."""
    order = np.argsort(-sim)
    s, yy = sim[order], y[order]
    tp = np.cumsum(yy)
    fp = np.cumsum(1 - yy)
    fn = yy.sum() - tp
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    k = int(np.argmax(f1))
    return float(s[k]) if k + 1 >= len(s) else float(0.5 * (s[k] + s[k + 1]))


def pair_eval(ua: np.ndarray, ub: np.ndarray, y: np.ndarray, threshold: float | None = None,
              ua_cal=None, ub_cal=None, y_cal=None) -> dict:
    sim = (ua * ub).sum(1)
    if threshold is None:
        cal = (ua_cal * ub_cal).sum(1) if ua_cal is not None else sim
        threshold = pair_threshold(cal, y_cal if y_cal is not None else y)
    pred = (sim >= threshold).astype(int)
    return {"acc": float((pred == y).mean()), "f1": float(f1_score(y, pred)), "threshold": threshold}
