"""Training loops.

* ``train_multitask``  – CNM: one shared encoder, task-conditioned SupCon on hard batches,
  optional relational KD from a teacher and optional ASR-invariance InfoNCE.
* ``train_anysimlite`` – per-task AnySimLite reimplementation: labelled pairs (8:2 hard/easy
  dissimilar pairs) + cosine-BCE.
* ``encode_texts``     – batched inference helper.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from .config import ExperimentConfig, TrainConfig
from .data import Task
from .features import Encoded, HashedFeaturizer, VocabFeaturizer, collate
from .losses import cosine_bce_loss, feature_kd_loss, infonce_pair_loss, relational_kd_loss, supcon_loss
from .mining import HardBatchSampler, PairSampler, cluster_embeddings, teacher_embeddings
from .models import CNM, AnySimLiteModel
from .utils import log


@dataclass
class TaskState:
    task: Task
    encoded: list[Encoded]
    labels: np.ndarray
    clusters: np.ndarray | None = None
    teacher: np.ndarray | None = None
    sampler: HardBatchSampler | None = None
    encoded_b: list[Encoded] | None = None  # pair tasks
    aug: list[list[Encoded]] | None = None  # alternative views per item (e.g. ASR hypotheses)
    teacher_method: str = "none"
    pair_samplers: dict = field(default_factory=dict)  # label column -> PairSampler (AnySimLite training)

    @property
    def n(self) -> int:
        return len(self.labels)

    def pair_sampler(self, col: int | None = None) -> PairSampler:
        key = -1 if col is None else int(col)
        if key not in self.pair_samplers:
            y = self.labels if col is None else self.labels[:, col]
            self.pair_samplers[key] = PairSampler(y, self.clusters)
        return self.pair_samplers[key]


_ENCODE_CACHE: dict = {}


def cached_encode(featurizer, texts: list[str], key: str) -> list[Encoded]:
    """encode_many with an in-process cache (leave-one-task-out and the regime-3 variants re-featurise the
    same training texts several times per run; hashing ~400k texts in Python costs ~10 min each time)."""
    if not hasattr(featurizer, "cfg") or featurizer.name != "hashed":
        return featurizer.encode_many(texts)
    probe = "\x1f".join(texts[:: max(1, len(texts) // 500)])
    k = (key, repr(featurizer.cfg), len(texts), hash(probe))
    if k not in _ENCODE_CACHE:
        if len(_ENCODE_CACHE) >= 24:  # bounded: a few hundred MB per large task
            _ENCODE_CACHE.pop(next(iter(_ENCODE_CACHE)))
        _ENCODE_CACHE[k] = featurizer.encode_many(texts)
    return _ENCODE_CACHE[k]


def prepare_task_state(task: Task, featurizer, cfg: ExperimentConfig, cache_dir: str | Path | None = None,
                       seed: int = 0, aug_texts: list[list[str]] | None = None, need_clusters: bool = True) -> TaskState:
    tr = task.splits["train"]
    if task.kind == "pair":
        enc_a = cached_encode(featurizer, tr["text_a"], f"{task.name}:train:a")
        enc_b = cached_encode(featurizer, tr["text_b"], f"{task.name}:train:b")
        return TaskState(task, enc_a, np.asarray(tr["label"]), encoded_b=enc_b)
    enc = cached_encode(featurizer, tr["text"], f"{task.name}:train")
    labels = np.asarray(tr["label"])
    teacher = clusters = sampler = None
    method = "none"
    if need_clusters:
        cp = Path(cache_dir) / task.name / "train_teacher" if cache_dir else None
        teacher, method = teacher_embeddings(tr["text"], cfg.teacher, cache_path=cp)
        clusters = cluster_embeddings(teacher, seed=seed)
        sampler = HardBatchSampler(labels if labels.ndim == 1 else labels[:, 0], clusters,
                                   cfg.train.batch_size, cfg.train.hard_ratio, seed=seed)
        teacher = teacher.astype(np.float16)
    aug = [featurizer.encode_many(a) for a in aug_texts] if aug_texts is not None else None
    return TaskState(task, enc, labels, clusters, teacher, sampler, aug=aug, teacher_method=method)


@dataclass
class GeneralKD:
    """General-English distillation stream (cnm/corpus.py): encoded texts + teacher embeddings, sampled
    evenly from the word / phrase / sentence groups every step."""

    encoded: list[Encoded]
    teacher: np.ndarray                 # [N, D] float16
    groups: dict[str, np.ndarray]
    weight: float = 2.0
    batch_size: int = 128
    every: int = 1
    texts: list[str] | None = None      # the corpus strings (the word group feeds the closed-form table init)

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        per = max(1, self.batch_size // max(1, len(self.groups)))
        idx = [g[rng.integers(len(g), size=per)] for g in self.groups.values()]
        return np.concatenate(idx)


_KD_WARNED: set[str] = set()


def _kd_dim_ok(head: torch.nn.Module, teacher: torch.Tensor, what: str) -> bool:
    """The feature-KD head maps into one teacher space; a source with another dimensionality (e.g. a
    TF-IDF-SVD teacher fitted on a tiny task) is skipped with a single warning instead of crashing."""
    if head.out_features == teacher.shape[1]:
        return True
    if what not in _KD_WARNED:
        _KD_WARNED.add(what)
        log.warning(f"feature KD skipped for {what}: teacher dim {teacher.shape[1]} != head dim {head.out_features} "
                    f"(relational KD is used for tasks instead)")
    return False


def _lr_at(step: int, total: int, base: float, warmup_frac: float = 0.05) -> float:
    warm = max(1, int(total * warmup_frac))
    if step < warm:
        return base * (step + 1) / warm
    p = (step - warm) / max(1, total - warm)
    return base * 0.5 * (1 + math.cos(math.pi * p))


@torch.no_grad()
def encode_texts(encoder: torch.nn.Module, encoded: list[Encoded], device: torch.device,
                 batch_size: int = 512) -> np.ndarray:
    """Return L2-normalised embeddings [N, d] (float32)."""
    encoder.eval()
    order = np.argsort([e.word.shape[0] for e in encoded])  # length-sorted for less padding
    out = np.zeros((len(encoded), encoder.cfg.embed_dim), dtype=np.float32)
    for s in range(0, len(order), batch_size):
        idx = order[s : s + batch_size]
        batch = collate([encoded[i] for i in idx], device)
        out[idx] = encoder(batch).cpu().numpy()
    return out


def _pick_task(states: list[TaskState], alpha: float, rng: np.random.Generator) -> int:
    w = np.array([s.n for s in states], dtype=np.float64) ** alpha
    return int(rng.choice(len(states), p=w / w.sum()))


def train_multitask(model: CNM, states: list[TaskState], cfg: TrainConfig, device: torch.device,
                    asr_pairs: tuple[list[Encoded], list[Encoded]] | None = None,
                    eval_fn: Callable[[CNM, int], dict] | None = None, general: GeneralKD | None = None) -> list[dict]:
    """Multi-task contrastive training of the shared encoder + per-task projectors (+ optional
    general-English feature distillation, ASR-invariance InfoNCE)."""
    model.to(device)
    for s in states:
        model.add_task(s.task.name, s.task.kind)
    model.to(device)
    if general is not None and (general.weight <= 0 or getattr(model, "kd_head", None) is None):
        if general.weight > 0:
            log.warning("general-corpus distillation requested but the model has no kd_head; skipping it")
        general = None
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    use_amp = bool(cfg.amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    rng = np.random.default_rng(cfg.seed)
    history: list[dict] = []
    t0 = time.time()
    run = {"loss": 0.0, "n": 0, "gkd": 0.0, "n_gkd": 0}
    for step in range(cfg.steps):
        model.train()
        for g in opt.param_groups:
            g["lr"] = _lr_at(step, cfg.steps, cfg.lr)
        st = states[_pick_task(states, cfg.task_sampling_alpha, rng)]
        name = st.task.name
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            if st.task.kind == "pair":
                idx = rng.integers(st.n, size=cfg.batch_size)
                za = model.embed(collate([st.encoded[i] for i in idx], device))
                zb = model.embed(collate([st.encoded_b[i] for i in idx], device))
                cos = (model.project(za, name) * model.project(zb, name)).sum(1)
                y = torch.as_tensor(st.labels[idx], device=device)
                loss = cosine_bce_loss(model.pair_heads[name](cos), y)
            else:
                if st.labels.ndim == 2:  # multilabel: one label column per step
                    col = int(rng.integers(st.labels.shape[1]))
                    yvec = st.labels[:, col]
                    idx = st.sampler.next_batch(yvec, key=col)
                else:
                    yvec = st.labels
                    idx = st.sampler.next_batch()
                items = [st.encoded[i] for i in idx]
                if st.aug is not None and cfg.aug_prob > 0:  # swap in an ASR hypothesis as an extra view
                    items = [st.aug[i][int(rng.integers(len(st.aug[i])))] if (st.aug[i] and rng.random() < cfg.aug_prob) else it
                             for it, i in zip(items, idx)]
                z = model.embed(collate(items, device))
                y = torch.as_tensor(yvec[idx], device=device)
                loss = supcon_loss(model.project(z, name), y, cfg.temperature)
                if cfg.kd_weight > 0 and st.teacher is not None:
                    te = torch.as_tensor(st.teacher[idx].astype(np.float32), device=device)
                    head = getattr(model, "kd_head", None)
                    if cfg.kd_mode == "feature" and head is not None and _kd_dim_ok(head, te, f"task {name}"):
                        loss = loss + cfg.kd_weight * feature_kd_loss(z, head, te)
                    else:
                        loss = loss + cfg.kd_weight * relational_kd_loss(z, te)
            if asr_pairs is not None and cfg.asr_weight > 0 and step % cfg.asr_every == 0:
                gold, hyp = asr_pairs
                pidx = rng.integers(len(gold), size=min(cfg.batch_size, len(gold)))
                zg = model.embed(collate([gold[i] for i in pidx], device))
                zh = model.embed(collate([hyp[i] for i in pidx], device))
                loss = loss + cfg.asr_weight * infonce_pair_loss(zg, zh, cfg.temperature)
            if general is not None and step % general.every == 0:  # general-English feature distillation
                gidx = general.sample(rng)
                zg = model.embed(collate([general.encoded[i] for i in gidx], device))
                tg = torch.as_tensor(general.teacher[gidx].astype(np.float32), device=device)
                if _kd_dim_ok(model.kd_head, tg, "general corpus"):
                    gkd = feature_kd_loss(zg, model.kd_head, tg)
                    loss = loss + general.weight * gkd
                    run["gkd"] += float(gkd.item())
                    run["n_gkd"] += 1
                else:
                    general = None
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        scaler.step(opt)
        scaler.update()
        lv = float(loss.item())
        if np.isfinite(lv):
            run["loss"] += lv
            run["n"] += 1
        if (step + 1) % cfg.log_every == 0:
            zz = z if st.task.kind != "pair" else za
            spread = float(zz.detach().float().std(0).mean())
            gk = f" general-kd {run['gkd'] / run['n_gkd']:.4f}" if run["n_gkd"] else ""
            log.info(f"step {step + 1}/{cfg.steps} loss {run['loss'] / max(run['n'], 1):.4f}{gk} emb-spread {spread:.4f} ({time.time() - t0:.0f}s)")
            if spread < 1e-3:
                log.warning(f"embeddings have collapsed (spread {spread:.2e})")
            history.append({"step": step + 1, "loss": run["loss"] / max(run["n"], 1), "emb_spread": spread,
                            **({"general_kd": run["gkd"] / run["n_gkd"]} if run["n_gkd"] else {})})
            run = {"loss": 0.0, "n": 0, "gkd": 0.0, "n_gkd": 0}
        if eval_fn is not None and ((step + 1) % cfg.eval_every == 0 or step + 1 == cfg.steps):
            res = eval_fn(model, step + 1)
            log.info(f"  eval@{step + 1}: {res}")
            history.append({"step": step + 1, **res})
    return history


def train_anysimlite(model: AnySimLiteModel, st: TaskState, cfg: TrainConfig, device: torch.device,
                     eval_fn: Callable[[AnySimLiteModel, int], dict] | None = None) -> list[dict]:
    """Per-task AnySimLite training on labelled pairs (similar = same class; dissimilar pairs are
    8:2 intra-/inter-cluster)."""
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    use_amp = bool(cfg.amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    rng = np.random.default_rng(cfg.seed)
    history: list[dict] = []
    t0 = time.time()
    run = {"loss": 0.0, "n": 0, "nan": 0}
    for step in range(cfg.steps):
        model.train()
        for g in opt.param_groups:
            g["lr"] = _lr_at(step, cfg.steps, cfg.lr)
        if st.task.kind == "pair":
            idx = rng.integers(st.n, size=cfg.batch_size)
            a = [st.encoded[i] for i in idx]
            b = [st.encoded_b[i] for i in idx]
            y = st.labels[idx].astype(np.float32)
        else:
            col = None if st.labels.ndim == 1 else int(rng.integers(st.labels.shape[1]))
            I, J, y = st.pair_sampler(col).sample(cfg.batch_size, rng, hard_ratio=cfg.hard_ratio)
            a = [st.encoded[i] for i in I]
            b = [st.encoded[j] for j in J]
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            za, zb = model.embed(collate(a, device)), model.embed(collate(b, device))
            loss = cosine_bce_loss(model.head((za * zb).sum(1)), torch.as_tensor(y, device=device))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        scaler.step(opt)
        scaler.update()
        lv = float(loss.item())
        if np.isfinite(lv):
            run["loss"] += lv
            run["n"] += 1
        else:
            run["nan"] += 1
        if (step + 1) % cfg.log_every == 0:
            spread = float(za.detach().float().std(0).mean())  # ~0 => embedding collapse
            mean_loss = run["loss"] / max(run["n"], 1)
            log.info(f"[{st.task.name}] step {step + 1}/{cfg.steps} pair-loss {mean_loss:.4f} emb-spread {spread:.4f} "
                     f"scale {float(model.head.scale.detach()):.2f} ({time.time() - t0:.0f}s)"
                     + (f" NaN-steps {run['nan']}" if run["nan"] else ""))
            if spread < 1e-3:
                log.warning(f"[{st.task.name}] embeddings have collapsed (spread {spread:.2e}); results will be at chance")
            history.append({"step": step + 1, "loss": mean_loss, "emb_spread": spread, "nan_steps": run["nan"]})
            run = {"loss": 0.0, "n": 0, "nan": 0}
        if eval_fn is not None and ((step + 1) % cfg.eval_every == 0 or step + 1 == cfg.steps):
            res = eval_fn(model, step + 1)
            log.info(f"  eval@{step + 1}: {res}")
            history.append({"step": step + 1, **res})
    return history


def build_featurizer(kind: str, cfg: ExperimentConfig, fit_texts: list[str] | None = None):
    if kind == "hashed":
        return HashedFeaturizer(cfg.feat)
    f = VocabFeaturizer(cfg.feat)
    return f.fit(fit_texts or [])
