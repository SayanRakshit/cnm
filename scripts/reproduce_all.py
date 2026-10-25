#!/usr/bin/env python
"""Reproduce every table of the paper from scratch, stage by stage, with resume.

    python scripts/reproduce_all.py                 # everything (≈18 GPU-hours on a T4; see REPRODUCE.md)
    python scripts/reproduce_all.py --stages smoke,table1,table2
    python scripts/reproduce_all.py --fast          # 1/4 budgets everywhere: a complete dry run in ≈4 h

Each stage is a subprocess with the exact command line printed first (so any single stage can be re-run by
hand); a stage whose final JSON already exists in --out is skipped, so an interrupted night is resumed by
re-running the same command.  Outputs: <out>/regime{1,2,3}.json, <out>/abl_*/, <out>/tables/*.md|*.tex.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASKS8 = "snips,atis,sms_spam,ag_news,imdb,sentiment140,jigsaw,qqp"            # Table 1 (AnySimLite's text tasks)
TASKS_FS = "snips,atis,sms_spam,ag_news,imdb,sentiment140,jigsaw,slurp"        # Table 2 (SLURP instead of the pair task)
HOLDOUTS = "snips,atis,sms_spam,ag_news,imdb,slurp"
SPEECH_TASKS = "snips,atis,sms_spam,ag_news"
WHISPER = "tiny.en,base.en,small.en"

# regime-1 ablations of the shared encoder (Table 4): name -> extra flags
ABLATIONS = {
    "rank4": "--rank 4", "rank64": "--rank 64", "d32": "--embed_dim 32", "buckets16k": "--n_buckets 16384",
    "subword0": "--subword_ngram 0", "nokd": "--kd_weight 0", "kd_relational": "--kd_mode relational --kd_weight 0.5",
    "nogeneral": "--no_general", "noinit": "--no_cf_init", "nostatic": "--no_static_path",
}
# few-shot ablations (2-holdout protocol): name -> extra flags
FS_ABLATIONS = {"nogeneral": "--no_general", "noinit": "--no_cf_init", "nostatic": "--no_static_path",
                "buckets16k": "--n_buckets 16384", "subword0": "--subword_ngram 0",
                # the two "earlier version" rows of the paper's ablation table
                "v6_16k_noinit_nostatic": "--n_buckets 16384 --no_cf_init --no_static_path",
                "v5_16k_nogeneral_nosubword": "--n_buckets 16384 --no_cf_init --no_static_path --no_general --subword_ngram 0"}


def sh(cmd: str, log: Path) -> None:
    print(f"\n$ {cmd}\n", flush=True)
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"\n$ {cmd}\n")
    r = subprocess.run(cmd, shell=True, cwd=ROOT)
    if r.returncode != 0:
        raise SystemExit(f"stage failed (exit {r.returncode}): {cmd}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="smoke,table1,table2,transcribe,table3,ablations,fs_ablations,tables",
                    help="comma-separated subset of: smoke,table1,table2,transcribe,table3,ablations,fs_ablations,tables")
    ap.add_argument("--out", default="results")
    ap.add_argument("--asr_dir", default="asr")
    ap.add_argument("--fast", action="store_true", help="quarter budgets (dry run of the whole pipeline)")
    ap.add_argument("--tar", default=None, help="already downloaded slurp_real.tar.gz (saves the 4 GB download)")
    ap.add_argument("--no_potion", action="store_true", help="skip the Model2Vec/potion baselines (pip install model2vec)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = out / "reproduce.log"
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    q = 4 if args.fast else 1
    steps_pt, steps_sh, steps_fs, draws = 8000 // q, 32000 // q, 32000 // q, 10 if not args.fast else 3
    potion = "" if args.no_potion else " --potion"
    t0 = time.time()

    if "smoke" in stages:
        sh("python scripts/run_smoke.py --real --steps 200 && python -m pytest -q tests/", log)

    if "table1" in stages and not (out / "regime1.json").exists():
        # per-task AnySimLite models (8000 steps each) + the shared encoder (32k steps) + TF-IDF / NB-SVM / potion baselines
        sh(f"python scripts/run_regime1.py --tasks {TASKS8} --steps {steps_pt} --cnm_steps {steps_sh}{potion} --out {out}", log)

    if "table2" in stages and not (out / "regime2.json").exists():
        sh(f"python scripts/run_regime2.py --tasks {TASKS_FS} --holdouts {HOLDOUTS} --steps {steps_fs} --n_draws {draws}{potion} "
           f"--resume --out {out}", log)

    if "transcribe" in stages:
        missing = [w for w in WHISPER.split(",") if not (Path(args.asr_dir) / f"whisper-{w}" / "test.jsonl").exists()]
        if missing:
            tar = f" --tar {args.tar}" if args.tar else ""
            sh(f"python scripts/transcribe_slurp.py --sizes {','.join(missing)} --train_max 6000 --out {args.asr_dir}{tar}", log)

    if "table3" in stages and not (out / "regime3.json").exists():
        tr = ",".join(f"{args.asr_dir}/whisper-{w}" for w in WHISPER.split(","))
        sh(f"python scripts/run_regime3.py --tasks {SPEECH_TASKS} --transcripts {tr} --steps {steps_sh}{potion} --anysimlite --out {out}", log)
        sh(f"python scripts/run_regime3.py --tasks {SPEECH_TASKS} --transcripts {tr} --steps {steps_sh} --holdout_slurp "
           f"--out {out}/holdout_slurp", log)

    if "ablations" in stages:
        for name, flags in ABLATIONS.items():
            d = out / f"abl_{name}"
            if not (d / "regime1.json").exists():
                sh(f"python scripts/run_regime1.py --tasks {TASKS8} --skip_anysimlite --no_baselines --cnm_steps {steps_sh} {flags} --out {d}", log)

    if "fs_ablations" in stages:
        base = f"python scripts/run_regime2.py --tasks {TASKS_FS} --holdouts snips,ag_news --steps {6000 // q} --n_draws 5 --no_anysimlite_shots"
        if not (out / "abl_fs_full" / "regime2.json").exists():
            sh(f"{base} --out {out}/abl_fs_full", log)
        for name, flags in FS_ABLATIONS.items():
            d = out / f"abl_fs_{name}"
            if not (d / "regime2.json").exists():
                sh(f"{base} {flags} --out {d}", log)

    if "tables" in stages:
        sh(f"python scripts/make_tables.py --out {out}", log)
        sh(f"python scripts/collect_ablations.py {out} {out}/abl_*", log)
        sh(f"python scripts/collect_fewshot_ablations.py {out}/abl_fs_*", log)
    print(f"\nall requested stages done in {(time.time() - t0) / 3600:.1f} h; tables in {out}/tables/")


if __name__ == "__main__":
    main()
