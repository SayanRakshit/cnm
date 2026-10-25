"""Closed-form vocabulary distillation into the hashed word table (v7).

Model2Vec/potion build a static embedding by passing every vocabulary word through the teacher and
storing the (PCA-reduced) output per word.  CNM has no per-word rows — a word is the SUM of the hashed
rows it hits (unigram hashes + sub-word n-gram hashes) — so the analogous step is a sparse least-squares
problem: find the table E that makes  A E ≈ Y,  where A[w, r] counts how often word w hits row r and
Y[w] is the PCA of the teacher embedding of w.  It is solved once with damped LSQR (a few seconds for
40k words x 16k rows) and used as the *initialisation* of the table; multi-task training and the
general-corpus distillation then refine it.  Rows no word hits keep their random initialisation.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy import sparse
from scipy.sparse.linalg import lsqr

from .features import HashedFeaturizer
from .utils import log


def _pca(Y: np.ndarray, d: int) -> tuple[np.ndarray, np.ndarray]:
    mu = Y.mean(0, keepdims=True)
    U, S, Vt = np.linalg.svd(Y - mu, full_matrices=False)
    comps = Vt[:d].T  # [Dt, d]
    return (Y - mu) @ comps, comps


def word_rows(feat: HashedFeaturizer, word: str) -> np.ndarray:
    """Rows a single word hits when it is encoded on its own, without the bigram (context) rows."""
    ids = feat.word_ids([word])[0]  # [K]
    nh = feat.cfg.n_hashes
    keep = np.ones(len(ids), dtype=bool)
    if feat.cfg.use_bigrams:
        keep[nh : 2 * nh] = False  # bigram columns depend on the previous token
    ids = ids[keep]
    return ids[ids > 0]


@torch.no_grad()
def init_word_table_from_teacher(embedding: torch.nn.Embedding, feat: HashedFeaturizer, words: list[str],
                                 teacher: np.ndarray, target_std: float = 0.1, damp: float = 0.3) -> dict:
    """Least-squares initialisation of `embedding.weight` (the hashed word table) from teacher word
    embeddings.  Returns fit statistics (mean cosine between A E and the PCA targets, coverage)."""
    n_rows, d = embedding.weight.shape
    Y, _ = _pca(teacher.astype(np.float32), d)  # [N, d]
    rows_per_word = [word_rows(feat, w) for w in words]
    n_active = float(np.mean([len(r) for r in rows_per_word]))
    # scale: after summing ~n_active rows a word vector should look like the random init (std target_std/row)
    Y = Y / (np.linalg.norm(Y, axis=1, keepdims=True) + 1e-8) * (target_std * np.sqrt(d * n_active))
    ii, jj = [], []
    for w, r in enumerate(rows_per_word):
        ii.extend([w] * len(r))
        jj.extend(r.tolist())
    A = sparse.csr_matrix((np.ones(len(ii), np.float32), (ii, jj)), shape=(len(words), n_rows))
    E = np.zeros((n_rows, d), dtype=np.float32)
    for k in range(d):
        E[:, k] = lsqr(A, Y[:, k], damp=damp, atol=1e-6, btol=1e-6, iter_lim=200)[0]
    touched = np.asarray(A.sum(0)).ravel() > 0
    touched[0] = False  # padding row stays zero
    W = embedding.weight
    W[torch.from_numpy(np.where(touched)[0]).to(W.device)] = torch.from_numpy(E[touched]).to(W.device, W.dtype)
    W[0].zero_()  # padding row
    fit = A @ E
    cos = (fit * Y).sum(1) / (np.linalg.norm(fit, axis=1) * np.linalg.norm(Y, axis=1) + 1e-8)
    stats = {"words": len(words), "rows_touched": int(touched.sum()), "rows": int(n_rows), "rows_per_word": n_active,
             "fit_cosine_mean": float(cos.mean()), "fit_cosine_p10": float(np.quantile(cos, 0.1))}
    log.info(f"[init] closed-form word table from {len(words)} teacher word embeddings: "
             f"{stats['rows_touched']}/{n_rows} rows, {n_active:.1f} rows/word, fit cosine {stats['fit_cosine_mean']:.3f} "
             f"(p10 {stats['fit_cosine_p10']:.3f})")
    return stats
