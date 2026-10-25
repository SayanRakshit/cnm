from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cnm.config import full_config, smoke_config, with_overrides  # noqa: E402
from cnm.data import TEXT_TASKS_PAPER  # noqa: E402


def add_common_args(ap: argparse.ArgumentParser) -> argparse.ArgumentParser:
    ap.add_argument("--preset", choices=["full", "smoke"], default="full")
    ap.add_argument("--tasks", default=",".join(TEXT_TASKS_PAPER),
                    help="comma-separated task names (snips,atis,sms_spam,ag_news,imdb,sentiment140,jigsaw,qqp,slurp,titlesim)")
    ap.add_argument("--cache_dir", default="data_cache")
    ap.add_argument("--out", default="results")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--max_train", type=int, default=None, help="cap on training items per task (default 200k)")
    ap.add_argument("--teacher", default=None, choices=["auto", "minilm", "tfidf_svd"])
    ap.add_argument("--kd_weight", type=float, default=None)
    ap.add_argument("--kd_mode", default=None, choices=["feature", "relational"])
    ap.add_argument("--n_buckets", type=int, default=None)
    ap.add_argument("--embed_dim", type=int, default=None)
    ap.add_argument("--rank", type=int, default=None)
    ap.add_argument("--subword_ngram", type=int, default=None, help="0 = off, 3 = hashed char-3-grams per word")
    ap.add_argument("--shots", type=int, default=None)
    ap.add_argument("--n_draws", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--no_general", action="store_true", help="no general-English distillation corpus (v1-v5 behaviour)")
    ap.add_argument("--gkd_weight", type=float, default=None, help="weight of the general-corpus feature distillation (default 2.0)")
    ap.add_argument("--general_words", type=int, default=None)
    ap.add_argument("--general_sentences", type=int, default=None)
    ap.add_argument("--general_phrases", type=int, default=None)
    ap.add_argument("--no_cf_init", action="store_true", help="no closed-form init of the word table from teacher word embeddings")
    ap.add_argument("--no_static_path", action="store_true", help="CNM encoder without the static mean-word-vector path (v6 design)")
    return ap


def build_config(args):
    cfg = full_config() if args.preset == "full" else smoke_config()
    tr, md, ft, fs = {}, {}, {}, {}
    if args.steps is not None:
        tr["steps"] = args.steps
    if args.batch_size is not None:
        tr["batch_size"] = args.batch_size
    if args.lr is not None:
        tr["lr"] = args.lr
    if args.kd_weight is not None:
        tr["kd_weight"] = args.kd_weight
    if getattr(args, "kd_mode", None) is not None:
        tr["kd_mode"] = args.kd_mode
    if args.seed is not None:
        tr["seed"] = args.seed
    if args.no_amp:
        tr["amp"] = False
    if args.embed_dim is not None:
        md["embed_dim"] = args.embed_dim
    if args.rank is not None:
        md["proj_rank"] = args.rank
        fs["rank"] = args.rank
    if args.n_buckets is not None:
        ft["n_buckets"] = args.n_buckets
    if args.subword_ngram is not None:
        ft["subword_ngram"] = args.subword_ngram
    if args.shots is not None:
        fs["shots"] = args.shots
    if args.n_draws is not None:
        fs["n_draws"] = args.n_draws
    ge = {}
    if getattr(args, "no_general", False):
        ge["enabled"] = False
    if getattr(args, "gkd_weight", None) is not None:
        ge["weight"] = args.gkd_weight
    if getattr(args, "general_words", None) is not None:
        ge["n_words"] = args.general_words
    if getattr(args, "general_sentences", None) is not None:
        ge["n_sentences"] = args.general_sentences
    if getattr(args, "general_phrases", None) is not None:
        ge["n_phrases"] = args.general_phrases
    if getattr(args, "no_cf_init", False):
        ge["closed_form_init"] = False
    if getattr(args, "no_static_path", False):
        md["static_path"] = False
    kw = {}
    if ge:
        kw["general"] = ge
    if tr:
        kw["train"] = tr
    if md:
        kw["model"] = md
    if ft:
        kw["feat"] = ft
    if fs:
        kw["fewshot"] = fs
    if args.teacher is not None:
        kw["teacher"] = args.teacher
    if args.max_train is not None:
        kw["max_train_per_task"] = args.max_train
    return with_overrides(cfg, **kw)


def task_list(args) -> list[str]:
    return [t.strip() for t in args.tasks.split(",") if t.strip()]
