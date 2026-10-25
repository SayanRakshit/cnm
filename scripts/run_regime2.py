#!/usr/bin/env python
"""Regime 2 — true few-shot, leave-one-task-out: the shared encoder is trained on all tasks
except the held-out one; the held-out task's metric is estimated in closed form from
`shots` exemplars per class (no gradient steps).  Baselines at the same shot budget.

    python scripts/run_regime2.py --tasks snips,atis,sms_spam,ag_news,imdb,sentiment140,jigsaw,slurp \
        --holdouts snips,ag_news,imdb,slurp [--setfit] [--potion]
"""
from __future__ import annotations

import argparse
from pathlib import Path

from common import add_common_args, build_config, task_list  # noqa: E402

from cnm.data import load_tasks  # noqa: E402
from cnm.pipeline import regime2  # noqa: E402
from cnm.tables import write_all_tables  # noqa: E402
from cnm.utils import get_device, log, save_json  # noqa: E402


def main():
    ap = add_common_args(argparse.ArgumentParser())
    ap.add_argument("--holdouts", default=None, help="comma-separated held-out tasks (default: every task in --tasks)")
    ap.add_argument("--methods", default="whiten_pca,identity,lda,whiten,lr")
    ap.add_argument("--setfit", action="store_true", help="SetFit baseline at the same shots (pip install setfit)")
    ap.add_argument("--potion", action="store_true")
    ap.add_argument("--no_anysimlite_shots", action="store_true")
    ap.add_argument("--cnm_steps", type=int, default=None, help="alias of --steps (the shared encoder's budget)")
    ap.add_argument("--resume", action="store_true", help="skip holdouts already in <out>/regime2.partial.json")
    args = ap.parse_args()
    if args.cnm_steps is not None:
        args.steps = args.cnm_steps
    cfg = build_config(args)
    device = get_device()
    log.info(f"device={device}")
    tasks = load_tasks(task_list(args), args.cache_dir, max_train=cfg.max_train_per_task, seed=cfg.train.seed)
    holdouts = [h.strip() for h in args.holdouts.split(",")] if args.holdouts else None
    res = regime2(tasks, cfg, device, args.cache_dir, holdouts=holdouts, methods=tuple(args.methods.split(",")),
                  setfit=args.setfit, potion=args.potion, anysimlite_shots=not args.no_anysimlite_shots,
                  save_dir=args.out, resume=args.resume)
    save_json(res, Path(args.out) / "regime2.json")
    made = write_all_tables(args.out)
    print("\n" + made["regime2"])


if __name__ == "__main__":
    main()
