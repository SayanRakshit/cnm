"""Fair lightweight baselines: TF-IDF + LR, NB-SVM (NB-weighted LR), and optional
static-embedding (Model2Vec/potion) and SetFit few-shot baselines.

All functions accept the same (task, split) inputs and return a metrics dict.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score

from .data import Task
from .fewshot import pair_threshold, sample_shots
from .utils import log


def _vectorizer(max_features: int = 200_000):
    return TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=max_features, sublinear_tf=True)


def _fit_lr(X, y, C: float = 4.0, max_iter: int = 2000):
    return LogisticRegression(C=C, max_iter=max_iter, solver="liblinear" if len(np.unique(y)) == 2 else "lbfgs")\
        .fit(X, y)


def _nb_ratio(X, y, alpha: float = 1.0):
    p = np.asarray(X[y == 1].sum(0)).ravel() + alpha
    q = np.asarray(X[y == 0].sum(0)).ravel() + alpha
    return np.log((p / p.sum()) / (q / q.sum()))


def _classify_metrics(y_true, pred) -> dict:
    return {"acc": float((pred == y_true).mean()), "f1": float(f1_score(y_true, pred, average="macro"))}


def tfidf_lr(task: Task, train_idx: np.ndarray | None = None, test_split: str = "test", nbsvm: bool = False) -> dict:
    """Full-data (train_idx=None) or few-shot (train_idx = shot indices) TF-IDF baseline."""
    tr, te = task.splits["train"], task.splits[test_split]
    name = "nbsvm" if nbsvm else "tfidf_lr"
    if task.kind == "pair":
        vec = _vectorizer()
        vec.fit(tr["text_a"] + tr["text_b"])
        idx = np.arange(len(tr["label"])) if train_idx is None else train_idx

        def feats(a, b):
            A, B = vec.transform(a), vec.transform(b)
            cos = np.asarray(A.multiply(B).sum(1)).ravel()
            return sparse.hstack([abs(A - B), A.multiply(B), sparse.csr_matrix(cos[:, None])]).tocsr()

        Xtr = feats([tr["text_a"][i] for i in idx], [tr["text_b"][i] for i in idx])
        clf = _fit_lr(Xtr, tr["label"][idx])
        pred = clf.predict(feats(te["text_a"], te["text_b"]))
        return {"baseline": name, **_classify_metrics(te["label"], pred), "f1": float(f1_score(te["label"], pred))}
    vec = _vectorizer()
    idx = np.arange(len(tr["label"])) if train_idx is None else train_idx
    Xtr = vec.fit_transform([tr["text"][i] for i in idx])
    Xte = vec.transform(te["text"])
    if task.kind == "multilabel":
        Y = tr["label"][idx]
        aucs = []
        for l in range(Y.shape[1]):
            y = Y[:, l]
            if len(np.unique(y)) < 2:
                continue
            Xl = Xtr.multiply(_nb_ratio(Xtr, y)).tocsr() if nbsvm else Xtr
            Xtl = Xte.multiply(_nb_ratio(Xtr, y)).tocsr() if nbsvm else Xte
            clf = _fit_lr(Xl, y)
            aucs.append(roc_auc_score(te["label"][:, l], clf.predict_proba(Xtl)[:, 1]))
        return {"baseline": name, "auc": float(np.mean(aucs))}
    y = tr["label"][idx]
    if nbsvm and len(np.unique(y)) == 2:
        r = _nb_ratio(Xtr, y)
        Xtr, Xte = Xtr.multiply(r).tocsr(), Xte.multiply(r).tocsr()
    clf = _fit_lr(Xtr, y)
    return {"baseline": name, **_classify_metrics(te["label"], clf.predict(Xte))}


def tfidf_lr_predict(train_texts: list[str], y: np.ndarray):
    """Fit TF-IDF + LR on (texts, labels) and return predict(texts) -> labels (classification tasks;
    used to score the same classifier on gold transcripts and on ASR hypotheses)."""
    vec = _vectorizer()
    clf = _fit_lr(vec.fit_transform(train_texts), y)
    return lambda texts: clf.predict(vec.transform(texts))


def potion_lr_predict(train_texts: list[str], y: np.ndarray, model_name: str = "minishlab/potion-base-8M"):
    """Same as tfidf_lr_predict with potion static embeddings; None if model2vec is unavailable."""
    Etr = potion_embed(train_texts, model_name)
    if Etr is None:
        return None
    clf = _fit_lr(Etr, y)
    return lambda texts: clf.predict(potion_embed(texts, model_name))


def fewshot_baseline(task: Task, shots: int, n_draws: int, seed: int = 0, nbsvm: bool = False,
                     test_split: str = "test") -> dict:
    rng = np.random.default_rng(seed)
    runs = []
    for _ in range(n_draws):
        y = task.labels("train")
        if task.kind == "multilabel":
            # union of per-label shot draws
            idx = np.unique(np.concatenate([sample_shots(y[:, l], shots, rng) for l in range(y.shape[1])]))
        else:
            idx = sample_shots(y, shots, rng)
        runs.append(tfidf_lr(task, idx, test_split, nbsvm))
    key = "auc" if task.kind == "multilabel" else "acc"
    out = {"baseline": runs[0]["baseline"] + f"@{shots}shot", key: float(np.mean([r[key] for r in runs])),
           key + "_std": float(np.std([r[key] for r in runs]))}
    if "f1" in runs[0]:
        out["f1"] = float(np.mean([r["f1"] for r in runs]))
    return out


# ------------------------------------------------------------------------------------------
# optional heavier baselines (Colab: pip install model2vec setfit)
# ------------------------------------------------------------------------------------------


def potion_embed(texts: list[str], model_name: str = "minishlab/potion-base-8M") -> np.ndarray | None:
    try:
        from model2vec import StaticModel

        m = StaticModel.from_pretrained(model_name)
        e = m.encode(texts)
        return e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-8)
    except Exception as e:  # noqa: BLE001
        log.warning(f"model2vec unavailable: {e}")
        return None


def potion_lr(task: Task, train_idx: np.ndarray | None = None, test_split: str = "test",
              model_name: str = "minishlab/potion-base-8M") -> dict | None:
    if task.kind == "pair":
        return None
    tr, te = task.splits["train"], task.splits[test_split]
    idx = np.arange(len(tr["label"])) if train_idx is None else train_idx
    Etr = potion_embed([tr["text"][i] for i in idx], model_name)
    if Etr is None:
        return None
    Ete = potion_embed(te["text"], model_name)
    if task.kind == "multilabel":
        Y = tr["label"][idx]
        aucs = [roc_auc_score(te["label"][:, l], _fit_lr(Etr, Y[:, l]).predict_proba(Ete)[:, 1])
                for l in range(Y.shape[1]) if len(np.unique(Y[:, l])) == 2]
        return {"baseline": f"potion_lr({model_name.split('/')[-1]})", "auc": float(np.mean(aucs))}
    clf = _fit_lr(Etr, tr["label"][idx])
    return {"baseline": f"potion_lr({model_name.split('/')[-1]})", **_classify_metrics(te["label"], clf.predict(Ete))}


def setfit_fewshot(task: Task, shots: int, seed: int = 0, model_name: str = "sentence-transformers/paraphrase-MiniLM-L3-v2",
                   test_split: str = "test", num_epochs: int = 1) -> dict | None:
    """SetFit at the same shot budget (needs `pip install setfit`)."""
    if task.kind != "classify":
        return None
    try:
        from datasets import Dataset
        from setfit import SetFitModel, Trainer, TrainingArguments
    except Exception as e:  # noqa: BLE001
        log.warning(f"setfit unavailable: {e}")
        return None
    rng = np.random.default_rng(seed)
    y = task.labels("train")
    idx = sample_shots(y, shots, rng)
    try:
        ds = Dataset.from_dict({"text": [task.texts("train")[i] for i in idx], "label": y[idx].tolist()})
        model = SetFitModel.from_pretrained(model_name)
        args = TrainingArguments(batch_size=16, num_epochs=num_epochs, seed=seed)
        Trainer(model=model, args=args, train_dataset=ds).train()
        pred = np.array(model.predict(task.texts(test_split)))
    except Exception as e:  # noqa: BLE001  (setfit/transformers version mismatches must not abort a long run)
        log.warning(f"setfit baseline failed: {e}")
        return None
    return {"baseline": f"setfit({model_name.split('/')[-1]})@{shots}shot", **_classify_metrics(task.labels(test_split), pred)}
