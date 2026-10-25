#!/usr/bin/env python
"""Regime 3 — speech-adjacent robustness: accuracy on gold vs ASR transcripts, binned by WER,
for the shared encoder with / without the ASR-invariance objective.

Real speech (after scripts/transcribe_slurp.py):
    python scripts/run_regime3.py --tasks snips,atis,sms_spam,ag_news --transcripts asr/whisper-tiny.en,asr/whisper-base.en
Held-out SLURP (invariance pairs used unlabelled, SLURP metric fitted from 20 shots):
    python scripts/run_regime3.py ... --holdout_slurp
Synthetic-noise stand-in only (no audio):
    python scripts/run_regime3.py --tasks snips,atis,sms_spam --no_slurp --synthetic_wers 0.2,0.4
"""
from __future__ import annotations

import argparse
from pathlib import Path

from common import add_common_args, build_config, task_list  # noqa: E402

from cnm.asr import load_transcripts  # noqa: E402
from cnm.data import load_task, load_tasks  # noqa: E402
from cnm.pipeline import regime3  # noqa: E402
from cnm.tables import write_all_tables  # noqa: E402
from cnm.utils import get_device, log, save_json  # noqa: E402


def main():
    ap = add_common_args(argparse.ArgumentParser())
    ap.set_defaults(tasks="snips,atis,sms_spam,ag_news")
    ap.add_argument("--transcripts", default="", help="comma-separated dirs with train.jsonl/test.jsonl (from transcribe_slurp.py)")
    ap.add_argument("--no_slurp", action="store_true")
    ap.add_argument("--holdout_slurp", action="store_true", help="exclude SLURP labels from training; closed-form metric from shots")
    ap.add_argument("--synthetic_wers", default="0.2,0.4")
    ap.add_argument("--invariance_weight", type=float, default=0.5)
    ap.add_argument("--aug_prob", type=float, default=0.5)
    ap.add_argument("--cnm_steps", type=int, default=None, help="alias of --steps (the shared encoder's budget)")
    ap.add_argument("--no_baselines", action="store_true", help="skip the TF-IDF+LR reference rows")
    ap.add_argument("--potion", action="store_true", help="also score potion-8M+LR on gold and ASR transcripts")
    ap.add_argument("--anysimlite", action="store_true", help="also train the per-task AnySimLite model per dataset (6000 steps each)")
    args = ap.parse_args()
    if args.cnm_steps is not None:
        args.steps = args.cnm_steps
    cfg = build_config(args)
    device = get_device()
    log.info(f"device={device}")
    text_tasks = load_tasks([t for t in task_list(args) if t != "slurp"], args.cache_dir, max_train=cfg.max_train_per_task,
                            seed=cfg.train.seed)
    slurp = None if args.no_slurp else load_task("slurp", args.cache_dir, max_train=cfg.max_train_per_task, seed=cfg.train.seed)
    transcripts = {}
    for d in [x.strip() for x in args.transcripts.split(",") if x.strip()]:
        d = Path(d)
        entry = {}
        for split in ("train", "test"):
            if (d / f"{split}.jsonl").exists():
                entry[split] = load_transcripts(d / f"{split}.jsonl")
        if entry:
            transcripts[d.name] = entry
            log.info(f"transcripts {d.name}: " + ", ".join(f"{k}={len(v)}" for k, v in entry.items()))
    if slurp is not None and not transcripts:
        log.warning("no --transcripts given: SLURP will be trained on but evaluated only through synthetic noise "
                    "(run scripts/transcribe_slurp.py for real Whisper output)")
        text_tasks = text_tasks + [slurp]
        slurp = None
    wers = tuple(float(w) for w in args.synthetic_wers.split(",") if w)
    res = regime3(slurp, text_tasks, cfg, device, args.cache_dir, transcripts or None, synthetic_wers=wers,
                  holdout_slurp=args.holdout_slurp, invariance_weight=args.invariance_weight, aug_prob=args.aug_prob,
                  baselines=not args.no_baselines, potion=args.potion, anysimlite=args.anysimlite, save_dir=args.out)
    save_json(res, Path(args.out) / "regime3.json")
    made = write_all_tables(args.out)
    print("\n" + made["regime3"])


if __name__ == "__main__":
    main()
