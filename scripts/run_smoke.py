#!/usr/bin/env python
"""End-to-end smoke test: every component, tiny settings, synthetic data (+ real GitHub-hosted
datasets if reachable).  Runs in a few minutes on CPU.  Exits non-zero on any failed check.

    python scripts/run_smoke.py                 # synthetic only
    python scripts/run_smoke.py --real          # + snips/atis/sms_spam/slurp subsets from GitHub
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cnm.asr import corpus_wer, synth_noise_split, wer  # noqa: E402
from cnm.config import smoke_config, with_overrides  # noqa: E402
from cnm.data import load_tasks  # noqa: E402
from cnm.fewshot import fit_closed_form, prototypes  # noqa: E402
from cnm.pipeline import regime1, regime2, regime3  # noqa: E402
from cnm.synthetic import make_synthetic_tasks  # noqa: E402
from cnm.tables import write_all_tables  # noqa: E402
from cnm.utils import get_device, log, save_json, set_seed  # noqa: E402


def check(cond: bool, msg: str) -> None:
    status = "PASS" if cond else "FAIL"
    log.info(f"[{status}] {msg}")
    if not cond:
        raise SystemExit(f"smoke test failed: {msg}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true", help="also load small real datasets from GitHub mirrors")
    ap.add_argument("--out", default="results_smoke")
    ap.add_argument("--cache_dir", default="data_cache")
    ap.add_argument("--steps", type=int, default=150)
    args = ap.parse_args()
    t0 = time.time()
    set_seed(0)
    device = get_device()
    log.info(f"device={device} torch={torch.__version__}")
    cfg = with_overrides(smoke_config(), train=dict(steps=args.steps))
    out = Path(args.out)

    # ---- 0. closed-form projector sanity on separable Gaussians (pure numpy) -------------------
    rng = np.random.default_rng(0)
    d, C, k = 32, 3, 10
    means = rng.normal(size=(C, d)) * 2.0
    zs = np.concatenate([means[c] + rng.normal(size=(k, d)) for c in range(C)])
    ys = np.repeat(np.arange(C), k)
    zq = np.concatenate([means[c] + rng.normal(size=(200, d)) for c in range(C)])
    yq = np.repeat(np.arange(C), 200)
    for m in ["identity", "whiten", "lda", "whiten_pca"]:
        p = fit_closed_form(zs, ys, m, rank=8)
        pred = (p.apply(zq) @ prototypes(p.apply(zs), ys, C).T).argmax(1)
        acc = (pred == yq).mean()
        check(acc > 0.9, f"closed-form '{m}' on separable Gaussians (n={C * k} < d={d}): acc={acc:.3f}")

    # ---- 1. synthetic ASR-noise calibration ----------------------------------------------------
    texts = ["set an alarm for seven in the morning please", "what is the weather like in london tomorrow"] * 50
    hyps, wers = synth_noise_split(texts, 0.3, seed=0)
    cw = corpus_wer(texts, hyps)
    check(0.15 < cw < 0.5, f"synthetic ASR noise at target 0.3 gives corpus WER {cw:.3f}")
    check(wer("hello world", "hello world") == 0.0 and wer("hello world", "hello") == 0.5, "wer() basics")

    # ---- 2. tasks ------------------------------------------------------------------------------
    tasks = make_synthetic_tasks(seed=0, n_train=600, n_val=120, n_test=240)
    real = []
    if args.real:
        real = load_tasks(["snips", "atis", "sms_spam"], args.cache_dir, max_train=cfg.max_train_per_task)
        for t in real:  # keep the smoke test fast
            for sp in ("val", "test"):
                if len(t.labels(sp)) > 300:
                    from cnm.data import subsample_split

                    t.splits[sp] = subsample_split(t.splits[sp], 300, 0)
        tasks = tasks + real
    check(len(tasks) >= 5, f"{len(tasks)} tasks: {[t.name for t in tasks]}")

    # ---- 3. regime 1: AnySimLite per task vs CNM shared -----------------------------------------
    r1 = regime1(tasks, cfg, device, args.cache_dir, baselines=True, latency=True, cnm_steps=cfg.train.steps)
    save_json(r1, out / "regime1.json")
    for t in tasks:
        a, c = r1["anysimlite"][t.name], r1["cnm"][t.name]
        if t.kind == "multilabel":
            check(np.isfinite(a["auc"]) and np.isfinite(c["auc"]), f"{t.name}: AUC finite (ASL {a['auc']:.3f} / CNM {c['auc']:.3f})")
        else:
            chance = 1.0 / t.n_classes if t.kind == "classify" else 0.5
            check(c["acc"] > chance + 0.1 or c.get("acc_fulltrain_prototypes", c.get("acc_fulltrain_threshold", 0)) > chance + 0.1,
                  f"{t.name}: CNM above chance (20-shot acc {c['acc']:.3f}, chance {chance:.2f})")
            check(a["acc"] > chance, f"{t.name}: AnySimLite above chance (acc {a['acc']:.3f})")
    fp = r1["footprint"]
    check(fp["cnm"]["total_bytes"] < fp["anysimlite"]["total_bytes"],
          f"footprint: CNM {fp['cnm']['total_bytes'] / 1024:.0f} KB < AnySimLite {fp['anysimlite']['total_bytes'] / 1024:.0f} KB for {fp['cnm']['n_tasks']} tasks")
    check(r1["latency"]["cnm_encoder"]["ms_per_item"] < 1000, f"latency {r1['latency']['cnm_encoder']['ms_per_item']:.1f} ms/item (1 thread CPU)")

    # ---- 4. regime 2: leave-one-task-out closed-form few-shot -----------------------------------
    hold = ["syn_intent"] + (["snips"] if any(t.name == "snips" for t in tasks) else [])
    r2 = regime2(tasks, cfg, device, args.cache_dir, holdouts=hold, anysimlite_shots=True)
    save_json(r2, out / "regime2.json")
    for h, r in r2["holdout"].items():
        nc = next(t for t in tasks if t.name == h).n_classes
        check(r["cnm_whiten_pca"]["acc"] > 1.0 / nc, f"LOTO {h}: closed-form acc {r['cnm_whiten_pca']['acc']:.3f} > chance")
        check("tfidf_shots" in r and "anysimlite_shots" in r, f"LOTO {h}: baselines present")

    # ---- 5. regime 3: ASR robustness with synthetic noise (real SLURP transcripts need audio) ---
    text_tasks = [t for t in tasks if t.kind == "classify"][:2]
    slurp = None
    if args.real:
        s = load_tasks(["slurp"], args.cache_dir, max_train=cfg.max_train_per_task)
        if s:
            slurp = s[0]
            from cnm.data import subsample_split

            slurp.splits["test"] = subsample_split(slurp.splits["test"], 300, 0)
            # synthetic "transcripts" for SLURP recordings (stand-in for Whisper output)
            tr_h, _ = synth_noise_split(slurp.texts("train"), 0.3, 1)
            te_h, _ = synth_noise_split(slurp.texts("test"), 0.3, 2)
            transcripts = {"synthetic-asr": {
                "train": {f: h for recs, h in zip(slurp.splits["train"]["recordings"], tr_h) for f in recs},
                "test": {f: h for recs, h in zip(slurp.splits["test"]["recordings"], te_h) for f in recs}}}
    r3 = regime3(slurp, text_tasks, cfg, device, args.cache_dir, transcripts if slurp else None, synthetic_wers=(0.3,))
    save_json(r3, out / "regime3.json")
    for ds, per_asr in r3["results"].items():
        for asr_name, per_model in per_asr.items():
            for mname, rr in per_model.items():
                check(0 <= rr["asr"]["overall_acc"] <= 1 and rr["asr"]["corpus_mean_wer"] > 0, f"ASR eval {ds}/{asr_name}/{mname}: acc={rr['asr']['overall_acc']:.3f} wer={rr['asr']['corpus_mean_wer']:.2f}")

    # ---- 6. tables -----------------------------------------------------------------------------
    made = write_all_tables(out)
    check(set(made) == {"regime1", "regime2", "regime3"}, f"tables written: {sorted(made)}")
    print("\n" + made["regime1"] + "\n")
    print(made["regime2"] + "\n")
    print(made["regime3"] + "\n")
    log.info(f"SMOKE TEST PASSED in {time.time() - t0:.0f}s — results in {out}/")


if __name__ == "__main__":
    main()
