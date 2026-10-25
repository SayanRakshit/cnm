#!/usr/bin/env python
"""Regime 1 — full-data per-task protocol (AnySimLite Table 2 setting):
per-task AnySimLite reimplementation vs one shared CNM encoder, 20 exemplars/class at inference,
plus TF-IDF / NB-SVM (and optional Model2Vec) baselines, footprint and latency.

    python scripts/run_regime1.py --tasks snips,atis,sms_spam,ag_news,imdb,sentiment140,jigsaw,qqp
"""
from __future__ import annotations

import argparse
from pathlib import Path

from common import add_common_args, build_config, task_list  # noqa: E402

from cnm.data import load_tasks  # noqa: E402
from cnm.pipeline import regime1  # noqa: E402
from cnm.tables import write_all_tables  # noqa: E402
from cnm.utils import get_device, log, save_json  # noqa: E402


def main():
    ap = add_common_args(argparse.ArgumentParser())
    ap.add_argument("--potion", action="store_true", help="also run Model2Vec potion-base-8M + LR (pip install model2vec)")
    ap.add_argument("--no_baselines", action="store_true")
    ap.add_argument("--skip_anysimlite", action="store_true", help="only the shared CNM encoder + baselines")
    ap.add_argument("--cnm_steps", type=int, default=None,
                    help="steps for the shared encoder (default: --steps x number of tasks = same total budget as the per-task models)")
    args = ap.parse_args()
    cfg = build_config(args)
    device = get_device()
    log.info(f"device={device}")
    tasks = load_tasks(task_list(args), args.cache_dir, max_train=cfg.max_train_per_task, seed=cfg.train.seed)
    if not tasks:
        raise SystemExit("no tasks loaded")
    res = regime1(tasks, cfg, device, args.cache_dir, baselines=not args.no_baselines, potion=args.potion,
                  save_dir=args.out, skip_anysimlite=args.skip_anysimlite, cnm_steps=args.cnm_steps)
    save_json(res, Path(args.out) / "regime1.json")
    made = write_all_tables(args.out)
    print("\n" + made["regime1"])


if __name__ == "__main__":
    main()
