#!/usr/bin/env python
"""Diagnose a single task's AnySimLite training: loss, embedding spread, head scale, NaN steps,
with AMP on and off, then a quick evaluation on a test subset.

    python scripts/diagnose_task.py --task jigsaw --steps 1500 --test_max 5000
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from common import add_common_args, build_config  # noqa: E402

from cnm.data import load_task, subsample_split  # noqa: E402
from cnm.evaluate import evaluate_task  # noqa: E402
from cnm.features import VocabFeaturizer  # noqa: E402
from cnm.fewshot import trained_projector  # noqa: E402
from cnm.models import AnySimLiteModel  # noqa: E402
from cnm.train import encode_texts, prepare_task_state, train_anysimlite  # noqa: E402
from cnm.utils import count_params, get_device, log, save_json, set_seed  # noqa: E402


def main():
    ap = add_common_args(argparse.ArgumentParser())
    ap.add_argument("--task", default="jigsaw")
    ap.add_argument("--test_max", type=int, default=5000)
    ap.add_argument("--train_max", type=int, default=50000)
    args = ap.parse_args()
    cfg = build_config(args)
    cfg = replace(cfg, train=replace(cfg.train, steps=args.steps or 1500, log_every=100))
    device = get_device()
    task = load_task(args.task, args.cache_dir, max_train=args.train_max, seed=cfg.train.seed)
    task.splits["test"] = subsample_split(task.splits["test"], args.test_max, 0, stratify=task.kind == "classify")
    report = {}
    for amp in ([True, False] if device.type == "cuda" else [False]):
        set_seed(cfg.train.seed)
        c = replace(cfg, train=replace(cfg.train, amp=amp))
        fit_texts = (task.splits["train"]["text_a"] + task.splits["train"]["text_b"]) if task.kind == "pair" else task.texts("train")
        feat = VocabFeaturizer(c.feat).fit(fit_texts)
        st = prepare_task_state(task, feat, c, args.cache_dir, c.train.seed)
        model = AnySimLiteModel(feat.n_rows, c.model)
        log.info(f"===== {args.task} AMP={amp} vocab={feat.n_rows - 2} params={count_params(model.encoder):,} =====")
        hist = train_anysimlite(model, st, c.train, device)
        # embedding statistics on a test subset
        n = min(2000, len(task.labels("test")))
        texts = task.texts("test")[:n] if task.kind != "pair" else task.splits["test"]["text_a"][:n]
        z = encode_texts(model.encoder, feat.encode_many(texts), device)
        stats = {"finite": bool(np.isfinite(z).all()), "spread": float(z.std(0).mean()),
                 "mean_norm": float(np.linalg.norm(z, axis=1).mean()),
                 "n_distinct_rows": int(len(np.unique(np.round(z, 5), axis=0)))}
        fs = replace(c.fewshot, aggregation="mean", n_draws=2)
        res = evaluate_task(model.encoder, feat, task, fs, device, trained_projector(np.eye(c.model.embed_dim, dtype=np.float32)),
                            c.train.seed, full_train_prototypes=False)
        key = "auc" if task.kind == "multilabel" else "acc"
        log.info(f"AMP={amp}: {key}={res[key]:.4f} embedding stats={stats} head scale={float(model.head.scale.detach()):.2f}")
        report[f"amp={amp}"] = {"metric": res[key], "stats": stats, "history": hist}
    save_json(report, Path(args.out) / f"diagnose_{args.task}.json")
    log.info(f"written {Path(args.out) / f'diagnose_{args.task}.json'}")


if __name__ == "__main__":
    main()
