"""Metrics, bootstrap CIs, footprint accounting and latency."""
from __future__ import annotations

import time

import numpy as np
import torch

from .config import FewShotConfig
from .data import Task
from .features import Encoded, collate
from .fewshot import (Projector, fewshot_classify, fewshot_multilabel, fit_closed_form, fit_lr, pair_eval,
                      prototypes, trained_projector)
from .train import encode_texts
from .utils import count_params


def bootstrap_ci(correct: np.ndarray, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    correct = np.asarray(correct, dtype=np.float64)
    n = len(correct)
    idx = rng.integers(n, size=(n_boot, n))
    means = correct[idx].mean(1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap_delta(correct_a: np.ndarray, correct_b: np.ndarray, n_boot: int = 1000, seed: int = 0) -> dict:
    """CI of accuracy(A) - accuracy(B) on the same test items."""
    rng = np.random.default_rng(seed)
    d = np.asarray(correct_a, float) - np.asarray(correct_b, float)
    idx = rng.integers(len(d), size=(n_boot, len(d)))
    deltas = d[idx].mean(1)
    return {"delta": float(d.mean()), "ci_low": float(np.quantile(deltas, 0.025)),
            "ci_high": float(np.quantile(deltas, 0.975)), "p_b_better": float((deltas <= 0).mean())}


# ----------------------------------------------------------------------------------------------
# footprint
# ----------------------------------------------------------------------------------------------


def footprint_int8_bytes(model: torch.nn.Module) -> int:
    """1 byte per parameter (8-bit quantised weights, as in the AnySimLite on-device report)."""
    return count_params(model)


def cnm_footprint(model, tasks: list[Task], shots: int = 20, exemplar_dim: int | None = None) -> dict:
    """Shared encoder once + per task: projector (d x r int8) + prototypes (C x r, 1 byte each)."""
    enc = footprint_int8_bytes(model.encoder)
    per_task = {}
    for t in tasks:
        r = model.projectors.rank
        d = model.projectors.embed_dim
        proto = t.n_classes * r if t.kind != "pair" else 0
        per_task[t.name] = d * r + proto
    return {"encoder_bytes": enc, "per_task_bytes": per_task, "total_bytes": enc + sum(per_task.values()),
            "n_tasks": len(tasks)}


def anysimlite_footprint(models: dict[str, torch.nn.Module], tasks: list[Task], shots: int = 20, ex_dim: int = 16) -> dict:
    per_task = {}
    for t in tasks:
        m = models[t.name]
        ex = (t.n_classes * shots * ex_dim) if t.kind != "pair" else 0  # 16-d float8 exemplars, 320 B/class
        per_task[t.name] = footprint_int8_bytes(m.encoder) + ex
    return {"per_task_bytes": per_task, "total_bytes": sum(per_task.values()), "n_tasks": len(tasks)}


# ----------------------------------------------------------------------------------------------
# latency (CPU, single thread — a stand-in for on-device numbers)
# ----------------------------------------------------------------------------------------------


@torch.no_grad()
def cpu_latency_ms(encoder: torch.nn.Module, encoded: list[Encoded], n_runs: int = 100, batch_size: int = 1) -> dict:
    enc = encoder.to("cpu").eval()
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        items = encoded[:batch_size]
        b = collate(items)
        for _ in range(10):
            enc(b)
        t0 = time.perf_counter()
        for _ in range(n_runs):
            enc(b)
        dt = (time.perf_counter() - t0) / n_runs * 1000
    finally:
        torch.set_num_threads(prev)
    return {"batch_size": batch_size, "ms_per_batch": dt, "ms_per_item": dt / batch_size}


# ----------------------------------------------------------------------------------------------
# task-level evaluation
# ----------------------------------------------------------------------------------------------


def embed_split(encoder, featurizer, task: Task, split: str, device, batch_size: int = 512):
    sp = task.splits[split]
    if task.kind == "pair":
        za = encode_texts(encoder, featurizer.encode_many(sp["text_a"]), device, batch_size)
        zb = encode_texts(encoder, featurizer.encode_many(sp["text_b"]), device, batch_size)
        return za, zb
    return encode_texts(encoder, featurizer.encode_many(sp["text"]), device, batch_size)


def evaluate_task(encoder, featurizer, task: Task, cfg: FewShotConfig, device, projector: Projector | None,
                  seed: int = 0, closed_form_method: str | None = None, full_train_prototypes: bool = True,
                  test_split: str = "test", embeddings: dict | None = None) -> dict:
    """Evaluate one task.

    projector=None  -> closed-form metric fitted from the shots (unseen-task protocol)
    projector given -> trained W_t (seen-task protocol), prototypes still from `cfg.shots` exemplars
    """
    res: dict = {"task": task.name, "kind": task.kind, "metric": task.metric, "n_test": len(task.splits[test_split]["label"])}
    if task.kind == "pair":
        za_tr, zb_tr = embeddings["train"] if embeddings else embed_split(encoder, featurizer, task, "train", device)
        za_te, zb_te = embeddings[test_split] if embeddings else embed_split(encoder, featurizer, task, test_split, device)
        proj = projector or fit_closed_form(np.concatenate([za_tr, zb_tr]), np.zeros(2 * len(za_tr), int), "identity")
        rng = np.random.default_rng(seed)
        y_tr = task.labels("train")
        idx = np.concatenate([rng.choice(np.where(y_tr == c)[0], size=min(cfg.shots, (y_tr == c).sum()), replace=False)
                              for c in (0, 1)])  # 20 labelled pairs per class calibrate the threshold
        r = pair_eval(proj.apply(za_te), proj.apply(zb_te), task.labels(test_split),
                      ua_cal=proj.apply(za_tr[idx]), ub_cal=proj.apply(zb_tr[idx]), y_cal=y_tr[idx])
        res.update({"acc": r["acc"], "f1": r["f1"], "threshold": r["threshold"], "method": proj.method})
        if full_train_prototypes:
            r2 = pair_eval(proj.apply(za_te), proj.apply(zb_te), task.labels(test_split),
                           ua_cal=proj.apply(za_tr), ub_cal=proj.apply(zb_tr), y_cal=y_tr)
            res.update({"acc_fulltrain_threshold": r2["acc"], "f1_fulltrain_threshold": r2["f1"]})
            if "val" in task.splits:  # threshold from the validation pairs (the natural setting for a seen task)
                za_va, zb_va = embed_split(encoder, featurizer, task, "val", device)
                r3 = pair_eval(proj.apply(za_te), proj.apply(zb_te), task.labels(test_split),
                               ua_cal=proj.apply(za_va), ub_cal=proj.apply(zb_va), y_cal=task.labels("val"))
                res.update({"acc_val_threshold": r3["acc"], "f1_val_threshold": r3["f1"]})
        return res
    z_tr = embeddings["train"] if embeddings else embed_split(encoder, featurizer, task, "train", device)
    z_te = embeddings[test_split] if embeddings else embed_split(encoder, featurizer, task, test_split, device)
    y_tr, y_te = task.labels("train"), task.labels(test_split)
    if task.kind == "multilabel":
        r = fewshot_multilabel(z_tr, y_tr, z_te, y_te, cfg, seed, projector, closed_form_method)
        res.update({"auc": r["auc"], "auc_std": r["auc_std"], "method": r["method"]})
        return res
    r = fewshot_classify(z_tr, y_tr, z_te, y_te, task.n_classes, cfg, seed, projector, closed_form_method)
    res.update({k: r[k] for k in ("acc", "acc_std", "f1", "f1_std", "draws", "method", "rank")})
    if full_train_prototypes:  # all training items as exemplars (class means) — the upper reference
        method = closed_form_method or cfg.method
        if projector is None and method == "lr":
            pred = fit_lr(z_tr[:20000], y_tr[:20000]).predict(z_te)  # LR on (a cap of) the full training set
        else:
            proj = projector or fit_closed_form(z_tr, y_tr, method, cfg.rank)
            u_tr, u_te = proj.apply(z_tr), proj.apply(z_te)
            pred = (u_te @ prototypes(u_tr, y_tr, task.n_classes).T).argmax(1)
        res["acc_fulltrain_prototypes"] = float((pred == y_te).mean())
        res["correct_fulltrain"] = (pred == y_te).astype(np.int8).tolist()
    return res
