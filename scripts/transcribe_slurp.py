#!/usr/bin/env python
"""Download SLURP audio (Zenodo) and transcribe it with faster-whisper.

    pip install faster-whisper
    python scripts/transcribe_slurp.py --sizes tiny.en,base.en,small.en --train_max 6000

Outputs asr/whisper-<size>/{train,test}.jsonl  ({"file":..., "hyp":...} per line) that
scripts/run_regime3.py consumes.  Test = all test recordings (13k, ~10 h);  train = one recording per
training sentence (headset preferred) capped at --train_max, used only as unlabelled
(gold, hypothesis) pairs for the invariance loss.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cnm.asr import SLURP_AUDIO_URL, corpus_wer, download_slurp_audio, transcribe  # noqa: E402
from cnm.data import load_task  # noqa: E402
from cnm.utils import log, save_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", default="data_cache")
    ap.add_argument("--audio_dir", default="slurp_audio")
    ap.add_argument("--tar", default=None, help="path to an already downloaded slurp_real.tar.gz (e.g. on Drive)")
    ap.add_argument("--url", default=SLURP_AUDIO_URL)
    ap.add_argument("--out", default="asr")
    ap.add_argument("--sizes", default="tiny.en,base.en")
    ap.add_argument("--train_max", type=int, default=6000)
    ap.add_argument("--test_max", type=int, default=None)
    ap.add_argument("--headset_only", action="store_true", help="test: only close-talk headset recordings")
    ap.add_argument("--skip_train", action="store_true")
    args = ap.parse_args()

    slurp = load_task("slurp", args.cache_dir)
    test_files = []
    for recs in slurp.splits["test"]["recordings"]:
        for f in recs:
            if args.headset_only and "headset" not in f:
                continue
            test_files.append(f)
    test_files = sorted(set(test_files))[: args.test_max]
    train_files = []
    if not args.skip_train:
        for recs in slurp.splits["train"]["recordings"]:
            if not recs:
                continue
            pref = [f for f in recs if "headset" in f] or recs
            train_files.append(pref[0])
        train_files = train_files[: args.train_max]
    needed = sorted(set(test_files + train_files))
    log.info(f"need {len(needed)} audio files ({len(test_files)} test, {len(train_files)} train)")
    download_slurp_audio(args.audio_dir, needed, tar_path=args.tar, url=args.url)

    summary = {}
    for size in [s.strip() for s in args.sizes.split(",") if s.strip()]:
        d = Path(args.out) / f"whisper-{size}"
        for split, files in [("test", test_files), ("train", train_files)]:
            if not files:
                continue
            hyps = transcribe(args.audio_dir, files, d / f"{split}.jsonl", model_size=size)
            lut = {f: s for recs, s in zip(slurp.splits[split]["recordings"], slurp.splits[split]["text"]) for f in recs}
            pairs = [(lut[f], hyps[f]) for f in files if f in hyps and f in lut]
            w = corpus_wer([p[0] for p in pairs], [p[1] for p in pairs])
            summary[f"{size}/{split}"] = {"n": len(pairs), "corpus_wer": w}
            log.info(f"whisper-{size} {split}: n={len(pairs)} corpus WER={100 * w:.1f}%")
    save_json(summary, Path(args.out) / "wer_summary.json")


if __name__ == "__main__":
    main()
