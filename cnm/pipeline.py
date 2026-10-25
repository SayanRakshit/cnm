"""High-level experiment functions used by the scripts (and by the smoke test)."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from .asr import accuracy_vs_wer, build_asr_pairs, synth_noise_split
from .baselines import fewshot_baseline, potion_lr, potion_lr_predict, setfit_fewshot, tfidf_lr, tfidf_lr_predict
from .config import ExperimentConfig
from .corpus import general_corpus
from .data import Task
from .evaluate import (anysimlite_footprint, cnm_footprint, cpu_latency_ms, embed_split, evaluate_task)
from .features import HashedFeaturizer, VocabFeaturizer
from .fewshot import Projector, fit_closed_form, prototypes, sample_shots, trained_projector
from .init import init_word_table_from_teacher
from .mining import teacher_embeddings
from .models import CNM, AnySimLiteModel
from .train import GeneralKD, TaskState, cached_encode, encode_texts, prepare_task_state, train_anysimlite, train_multitask
from .utils import count_params, load_json, log, save_json, set_seed


# ------------------------------------------------------------------------------------------
# AnySimLite per task
# ------------------------------------------------------------------------------------------


def save_checkpoint(path: str | Path, model: torch.nn.Module, featurizer, cfg: ExperimentConfig, extra: dict | None = None) -> None:
    """Weights + featurizer state so a run can be re-evaluated / diagnosed without retraining."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    feat_state = {"kind": featurizer.name, "feat_cfg": cfg.feat.__dict__}
    if isinstance(featurizer, VocabFeaturizer):
        feat_state["vocab"] = featurizer.vocab
    torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "featurizer": feat_state,
                "config": cfg.to_dict(), **(extra or {})}, path)


def load_featurizer(feat_state: dict, cfg: ExperimentConfig):
    if feat_state["kind"] == "vocab":
        f = VocabFeaturizer(cfg.feat)
        f.vocab = feat_state["vocab"]
        f.n_rows = len(f.vocab) + 2
        return f
    return HashedFeaturizer(cfg.feat)


def run_anysimlite_per_task(tasks: list[Task], cfg: ExperimentConfig, device, cache_dir=None, save_dir=None) -> dict:
    out = {}
    for t in tasks:
        set_seed(cfg.train.seed)
        fit_texts = (t.splits["train"]["text_a"] + t.splits["train"]["text_b"]) if t.kind == "pair" else t.texts("train")
        feat = VocabFeaturizer(cfg.feat).fit(fit_texts)
        st = prepare_task_state(t, feat, cfg, cache_dir, cfg.train.seed)
        model = AnySimLiteModel(feat.n_rows, cfg.model)
        log.info(f"[AnySimLite:{t.name}] vocab={feat.n_rows - 2} params={count_params(model.encoder):,}")
        hist = train_anysimlite(model, st, cfg.train, device)
        d = cfg.model.embed_dim
        fs = replace(cfg.fewshot, aggregation="mean")  # AnySimLite aggregates exemplar similarities
        res = evaluate_task(model.encoder, feat, t, fs, device, trained_projector(np.eye(d, dtype=np.float32)), cfg.train.seed)
        res.update({"params": count_params(model.encoder), "vocab": feat.n_rows - 2, "history": hist})
        out[t.name] = {"result": res, "model": model, "featurizer": feat, "state": st}
        log.info(f"[AnySimLite:{t.name}] {_short(res)}")
        if save_dir is not None:
            save_checkpoint(Path(save_dir) / "models" / f"anysimlite_{t.name}.pt", model, feat, cfg, {"task": t.name})
    return out


# ------------------------------------------------------------------------------------------
# CNM shared encoder
# ------------------------------------------------------------------------------------------


def _val_eval_fn(feat, states: list[TaskState], device, max_items: int = 1500):
    """Cheap validation monitor: full-train-subset prototypes -> val accuracy per classify task."""
    cache = {}
    for st in states:
        t = st.task
        if t.kind != "classify" or "val" not in t.splits:
            continue
        rng = np.random.default_rng(0)
        tr_idx = rng.permutation(st.n)[:max_items]
        va_idx = rng.permutation(len(t.labels("val")))[:max_items]
        cache[t.name] = ([st.encoded[i] for i in tr_idx], st.labels[tr_idx],
                         feat.encode_many([t.texts("val")[i] for i in va_idx]), t.labels("val")[va_idx], t.n_classes)

    def fn(model: CNM, step: int) -> dict:
        res = {}
        for name, (e_tr, y_tr, e_va, y_va, C) in cache.items():
            z_tr = encode_texts(model.encoder, e_tr, device)
            z_va = encode_texts(model.encoder, e_va, device)
            W = model.projectors.W[name].detach().cpu().numpy()
            p = trained_projector(W)
            pred = (p.apply(z_va) @ prototypes(p.apply(z_tr), y_tr, C).T).argmax(1)
            res[f"val_acc/{name}"] = round(float((pred == y_va).mean()), 4)
        return res

    return fn


def build_general_kd(tasks: list[Task], feat, cfg: ExperimentConfig, cache_dir=None) -> GeneralKD | None:
    """General-English distillation stream (words + phrases + sentences embedded by the teacher).
    The training-text fallback only ever sees the tasks the encoder is trained on."""
    g = cfg.general
    if not g.enabled or g.weight <= 0:
        return None
    fallback = [x for t in tasks if t.kind != "pair" for x in t.texts("train")[:20000]]
    corpus = general_corpus(cache_dir, g, fallback_texts=fallback, allow_network=g.network, seed=cfg.train.seed)
    if len(corpus) < 50:
        log.warning("[general] corpus too small; general distillation disabled")
        return None
    cp = Path(cache_dir) / "_general" / "teacher" if cache_dir else None
    emb, method = teacher_embeddings(corpus.texts, cfg.teacher, cache_path=cp)
    log.info(f"[general] {len(corpus)} texts embedded by {method} "
             f"({', '.join(f'{k}={len(v)}' for k, v in corpus.groups.items())}); weight={g.weight}, {g.batch_size}/step")
    return GeneralKD(cached_encode(feat, corpus.texts, "general-corpus"), emb.astype(np.float16), corpus.groups, g.weight,
                     g.batch_size, g.every, texts=corpus.texts)


def run_cnm_multitask(tasks: list[Task], cfg: ExperimentConfig, device, cache_dir=None,
                      asr_pairs_texts: tuple[list[str], list[str]] | None = None,
                      aug_texts: dict[str, list[list[str]]] | None = None, monitor: bool = True):
    set_seed(cfg.train.seed)
    feat = HashedFeaturizer(cfg.feat)
    states = [prepare_task_state(t, feat, cfg, cache_dir, cfg.train.seed,
                                 aug_texts=(aug_texts or {}).get(t.name)) for t in tasks]
    general = build_general_kd(tasks, feat, cfg, cache_dir)
    teacher_dim = next((s.teacher.shape[1] for s in states if s.teacher is not None), None)
    if general is not None:
        teacher_dim = general.teacher.shape[1]
    need_head = cfg.train.kd_mode == "feature" or general is not None
    model = CNM(feat.n_rows, cfg.model, teacher_dim=teacher_dim if need_head else None)
    for t in tasks:
        model.add_task(t.name, t.kind)
    init_stats = None
    if general is not None and cfg.general.closed_form_init and "words" in general.groups and len(general.groups["words"]) >= 50:
        widx = general.groups["words"]
        init_stats = init_word_table_from_teacher(model.encoder.word.embedding, feat, [general.texts[i] for i in widx],
                                                  general.teacher[widx].astype(np.float32))
    log.info(f"[CNM] shared encoder params={count_params(model.encoder):,} "
             f"(+{cfg.model.embed_dim * cfg.model.proj_rank} per task)  teacher={states[0].teacher_method} "
             f"kd={cfg.train.kd_mode}x{cfg.train.kd_weight} general-kd={'off' if general is None else f'x{general.weight}'}")
    asr_pairs = None
    if asr_pairs_texts is not None:
        asr_pairs = (feat.encode_many(asr_pairs_texts[0]), feat.encode_many(asr_pairs_texts[1]))
    hist = train_multitask(model, states, cfg.train, device, asr_pairs=asr_pairs,
                           eval_fn=_val_eval_fn(feat, states, device) if monitor else None, general=general)
    if init_stats is not None:
        hist.append({"step": 0, "closed_form_init": init_stats})
    return model, feat, states, hist


def cnm_projector(model: CNM, task: str) -> Projector:
    return trained_projector(model.projectors.W[task].detach().cpu().numpy())


def eval_cnm_seen(model: CNM, feat, tasks: list[Task], cfg: ExperimentConfig, device, test_split: str = "test") -> dict:
    out = {}
    for t in tasks:
        res = evaluate_task(model.encoder, feat, t, cfg.fewshot, device, cnm_projector(model, t.name), cfg.train.seed,
                            test_split=test_split)
        out[t.name] = res
        log.info(f"[CNM:{t.name}] {_short(res)}")
    return out


# ------------------------------------------------------------------------------------------
# Regime 1 wrapper
# ------------------------------------------------------------------------------------------


def cnm_budget(cfg: ExperimentConfig, n_tasks: int, cnm_steps: int | None = None) -> ExperimentConfig:
    """The shared encoder is ONE model serving n_tasks tasks: give it the same total number of
    optimisation steps as the n_tasks per-task models unless cnm_steps is set explicitly."""
    steps = cnm_steps or cfg.train.steps * n_tasks
    return replace(cfg, train=replace(cfg.train, steps=steps, eval_every=max(cfg.train.eval_every, steps // 10)))


def _partial(res: dict, save_dir, stage: str) -> None:
    """Write intermediate results after every stage so a crash never discards finished work."""
    if save_dir is None:
        return
    res["stage"] = stage
    save_json(res, Path(save_dir) / "regime1.partial.json")


def regime1(tasks: list[Task], cfg: ExperimentConfig, device, cache_dir=None, baselines: bool = True,
            potion: bool = False, latency: bool = True, save_dir=None, skip_anysimlite: bool = False,
            cnm_steps: int | None = None) -> dict:
    res: dict = {"config": cfg.to_dict(), "tasks": [t.name for t in tasks], "anysimlite": {}, "cnm": {}, "baselines": {}}
    asl = {}
    if not skip_anysimlite:
        for t in tasks:  # one task at a time so partial results are saved as they finish
            asl.update(run_anysimlite_per_task([t], cfg, device, cache_dir, save_dir))
            res["anysimlite"][t.name] = _strip(asl[t.name]["result"])
            _partial(res, save_dir, f"anysimlite:{t.name}")
    cfg_cnm = cnm_budget(cfg, len(tasks), cnm_steps)
    res["cnm_steps"] = cfg_cnm.train.steps
    log.info(f"[CNM] training budget: {cfg_cnm.train.steps} steps (per-task AnySimLite: {cfg.train.steps} x {len(tasks)} models)")
    model, feat, states, hist = run_cnm_multitask(tasks, cfg_cnm, device, cache_dir)
    if save_dir is not None:
        save_checkpoint(Path(save_dir) / "models" / "cnm_shared.pt", model, feat, cfg, {"tasks": [t.name for t in tasks]})
    cnm = eval_cnm_seen(model, feat, tasks, cfg, device)
    res.update({"cnm": {k: _strip(v) for k, v in cnm.items()}, "cnm_history": hist,
                "footprint": {"cnm": cnm_footprint(model, tasks, cfg.fewshot.shots),
                              "anysimlite": (anysimlite_footprint({k: v["model"] for k, v in asl.items()}, tasks, cfg.fewshot.shots)
                                             if asl else {"per_task_bytes": {}, "total_bytes": 0, "n_tasks": 0})}})
    _partial(res, save_dir, "cnm")
    if baselines:
        for t in tasks:
            b = {"tfidf_lr": tfidf_lr(t), "nbsvm": tfidf_lr(t, nbsvm=True)}
            if potion:
                p = potion_lr(t)
                if p:
                    b["potion_lr"] = p
            res["baselines"][t.name] = b
            log.info(f"[baselines:{t.name}] {b}")
            _partial(res, save_dir, f"baselines:{t.name}")
    if latency:
        enc = feat.encode_many(tasks[0].texts("test")[:32] if tasks[0].kind != "pair" else tasks[0].splits["test"]["text_a"][:32])
        res["latency"] = {"cnm_encoder": cpu_latency_ms(model.encoder, enc, n_runs=50),
                          "cnm_encoder_batch32": cpu_latency_ms(model.encoder, enc, n_runs=10, batch_size=32)}
        model.to(device)
    return res


# ------------------------------------------------------------------------------------------
# Regime 2: leave-one-task-out few-shot
# ------------------------------------------------------------------------------------------


def regime2(tasks: list[Task], cfg: ExperimentConfig, device, cache_dir=None, holdouts: list[str] | None = None,
            methods=("whiten_pca", "identity", "lda", "whiten", "lr"), setfit: bool = False, potion: bool = False,
            anysimlite_shots: bool = True, save_dir=None, resume: bool = False) -> dict:
    holdouts = holdouts or [t.name for t in tasks]
    out = {"config": cfg.to_dict(), "holdout": {}}
    partial = Path(save_dir) / "regime2.partial.json" if save_dir is not None else None
    if resume and partial is not None and partial.exists():
        prev = load_json(partial)
        out["holdout"] = {k: v for k, v in prev.get("holdout", {}).items() if k in holdouts}
        if out["holdout"]:
            log.info(f"[regime2] resuming: finished holdouts {list(out['holdout'])}")
    for h in holdouts:
        if h in out["holdout"]:
            continue
        held = next(t for t in tasks if t.name == h)
        others = [t for t in tasks if t.name != h]
        if not others:
            raise ValueError("need at least 2 tasks for leave-one-task-out")
        log.info(f"===== hold out {h}: training shared encoder on {[t.name for t in others]} =====")
        model, feat, _, _ = run_cnm_multitask(others, cfg, device, cache_dir, monitor=False)
        emb = {"train": embed_split(model.encoder, feat, held, "train", device),
               "test": embed_split(model.encoder, feat, held, "test", device)}
        r = {}
        for m in (methods if held.kind != "pair" else ("identity",)):  # pair tasks: similarity threshold on raw z
            r[f"cnm_{m}"] = _strip(evaluate_task(model.encoder, feat, held, cfg.fewshot, device, None, cfg.train.seed,
                                                 closed_form_method=m, embeddings=emb))
            log.info(f"[LOTO:{h}] closed-form {m}: {_short(r[f'cnm_{m}'])}")
        r["tfidf_shots"] = fewshot_baseline(held, cfg.fewshot.shots, cfg.fewshot.n_draws, cfg.train.seed)
        log.info(f"[LOTO:{h}] tfidf@shots: {r['tfidf_shots']}")
        if anysimlite_shots and held.kind == "classify":
            r["anysimlite_shots"] = _anysimlite_on_shots(held, cfg, device)
            log.info(f"[LOTO:{h}] AnySimLite trained on shots only: {_short(r['anysimlite_shots'])}")
        if potion and held.kind != "pair":
            rng = np.random.default_rng(cfg.train.seed)
            y = held.labels("train")
            idx = sample_shots(y if y.ndim == 1 else y[:, 0], cfg.fewshot.shots, rng)
            p = potion_lr(held, idx)
            if p:
                r["potion_shots"] = p
        if setfit and held.kind == "classify":
            s = setfit_fewshot(held, cfg.fewshot.shots, cfg.train.seed)
            if s:
                r["setfit"] = s
        out["holdout"][h] = r
        if partial is not None:
            save_json(out, partial)
    return out


def _anysimlite_on_shots(task: Task, cfg: ExperimentConfig, device) -> dict:
    """The original recipe restricted to the same 20 shots/class (its encoder must be trained per task)."""
    accs = []
    for k in range(min(cfg.fewshot.n_draws, 3)):  # a per-task model per draw: 3 draws are enough for this reference
        rng = np.random.default_rng(cfg.train.seed + k)
        idx = sample_shots(task.labels("train"), cfg.fewshot.shots, rng)
        sub = Task(task.name, task.kind, task.label_names,
                   {"train": {"text": [task.texts("train")[i] for i in idx], "label": task.labels("train")[idx]},
                    "test": task.splits["test"]}, task.metric)
        feat = VocabFeaturizer(cfg.feat, min_freq=1).fit(sub.texts("train"))
        # <= 1500 steps of batch 32 (>= 25 epochs over 20 shots x C classes); the shared-encoder budget must not inflate this
        c2 = replace(cfg, train=replace(cfg.train, steps=min(1500, max(50, cfg.train.steps // 4)), batch_size=min(cfg.train.batch_size, 32)))
        st = prepare_task_state(sub, feat, c2, None, cfg.train.seed + k)
        model = AnySimLiteModel(feat.n_rows, cfg.model)
        train_anysimlite(model, st, c2.train, device)
        fs = replace(cfg.fewshot, n_draws=1, aggregation="mean", shots=10 ** 9)  # all shots are the exemplars
        r = evaluate_task(model.encoder, feat, sub, fs, device, trained_projector(np.eye(cfg.model.embed_dim, dtype=np.float32)),
                          cfg.train.seed + k, full_train_prototypes=False)
        accs.append(r["acc"])
    return {"acc": float(np.mean(accs)), "acc_std": float(np.std(accs)), "draws": accs, "method": "anysimlite_shots"}


# ------------------------------------------------------------------------------------------
# Regime 3: speech-adjacent robustness (real ASR transcripts or synthetic noise)
# ------------------------------------------------------------------------------------------


def _asr_eval_one(encoder, feat, task: Task, proj: Projector, device, gold_test: list[str], hyp_test: list[str],
                  label_test: np.ndarray, wer_test: np.ndarray, shots: int, seed: int) -> dict:
    z_tr = encode_texts(encoder, feat.encode_many(task.texts("train")), device)
    y_tr = task.labels("train")
    z_gold = encode_texts(encoder, feat.encode_many(gold_test), device)
    z_hyp = encode_texts(encoder, feat.encode_many(hyp_test), device)
    u_tr = proj.apply(z_tr)
    P_full = prototypes(u_tr, y_tr, task.n_classes)
    rng = np.random.default_rng(seed)
    idx = sample_shots(y_tr, shots, rng)
    P_shot = prototypes(u_tr[idx], y_tr[idx], task.n_classes)
    out = {}
    for name, P in [("fulltrain", P_full), (f"{shots}shot", P_shot)]:
        pg = (proj.apply(z_gold) @ P.T).argmax(1)
        ph = (proj.apply(z_hyp) @ P.T).argmax(1)
        out[name] = {"gold_acc": float((pg == label_test).mean()), "asr": accuracy_vs_wer(ph, label_test, wer_test)}
    return out


def _baseline_asr_rows(task: Task, per_asr: dict[str, dict], potion: bool, anysimlite_cfg: ExperimentConfig | None,
                       device, seed: int, cache_dir=None) -> dict[str, dict[str, dict]]:
    """Lexical / static-embedding / per-task-AnySimLite references scored on the same gold and ASR test
    transcripts as the CNM variants (all trained on the gold training texts only)."""
    rows: dict[str, dict[str, dict]] = {}
    y_tr = task.labels("train")
    preds = {"tfidf+lr": tfidf_lr_predict(task.texts("train"), y_tr)}
    if potion:
        p = potion_lr_predict(task.texts("train"), y_tr)
        if p is not None:
            preds["potion-8M+lr"] = p
    for name, fn in preds.items():
        for asr_name, te in per_asr.items():
            pg, ph = np.asarray(fn(te["gold"])), np.asarray(fn(te["hyp"]))
            rows.setdefault(asr_name, {})[name] = {"gold_acc": float((pg == te["label"]).mean()),
                                                   "asr": accuracy_vs_wer(ph, te["label"], te["wer"])}
    if anysimlite_cfg is not None:
        asl = run_anysimlite_per_task([task], anysimlite_cfg, device, cache_dir)[task.name]
        proj = trained_projector(np.eye(anysimlite_cfg.model.embed_dim, dtype=np.float32))
        for asr_name, te in per_asr.items():
            r = _asr_eval_one(asl["model"].encoder, asl["featurizer"], task, proj, device, te["gold"], te["hyp"],
                              te["label"], te["wer"], anysimlite_cfg.fewshot.shots, seed)
            for proto_name, rr in r.items():
                rows.setdefault(asr_name, {})[f"anysimlite per-task ({proto_name} protos)"] = rr
    for asr_name, per_model in rows.items():
        for name, rr in per_model.items():
            log.info(f"[ASR:{task.name}/{asr_name}/{name}] gold={rr['gold_acc']:.4f} asr={rr['asr']['overall_acc']:.4f}")
    return rows


def regime3(slurp: Task | None, text_tasks: list[Task], cfg: ExperimentConfig, device, cache_dir=None,
            transcripts: dict[str, dict[str, dict[str, str]]] | None = None, synthetic_wers=(0.2, 0.4),
            holdout_slurp: bool = False, invariance_weight: float = 0.5, aug_prob: float = 0.5,
            baselines: bool = True, potion: bool = False, anysimlite: bool = False, anysimlite_steps: int = 6000,
            save_dir=None) -> dict:
    """transcripts: {asr_name: {"train": {file: hyp}, "test": {file: hyp}}} for SLURP (real speech).
    Synthetic noise is applied to the text tasks (clearly labelled as synthetic).
    baselines: TF-IDF+LR (and potion+LR with potion=True) trained on gold text and scored on gold and ASR;
    anysimlite: additionally the per-task AnySimLite model (one more training run per dataset)."""
    results: dict = {}
    dropped = [t.name for t in text_tasks if t.kind != "classify"]
    if dropped:
        log.warning(f"regime3 uses classification tasks only; dropping {dropped}")
    text_tasks = [t for t in text_tasks if t.kind == "classify"]
    train_tasks = list(text_tasks) + ([slurp] if (slurp is not None and not holdout_slurp) else [])
    # --- build invariance pairs (train split) -------------------------------------------------
    pairs_gold, pairs_hyp = [], []
    aug: dict[str, list[list[str]]] = {}
    test_sets: dict[str, dict[str, dict]] = {}  # dataset -> asr_name -> eval dict
    if slurp is not None and transcripts:
        for asr_name, sp in transcripts.items():
            if "train" in sp:
                pr = build_asr_pairs(slurp, sp["train"], "train")
                pairs_gold += pr["gold"]; pairs_hyp += pr["hyp"]
                per_item = aug.setdefault(slurp.name, [[] for _ in range(len(slurp.labels("train")))])
                for u, h in zip(pr["utt"], pr["hyp"]):  # hypotheses of every ASR system become extra views
                    per_item[int(u)].append(h)
            if "test" in sp:
                te = build_asr_pairs(slurp, sp["test"], "test")
                test_sets.setdefault("slurp", {})[asr_name] = te
    for t in text_tasks:
        for w in synthetic_wers:
            hyps, wers = synth_noise_split(t.texts("test"), w, cfg.train.seed)
            test_sets.setdefault(t.name, {})[f"synthetic@{w:.1f}"] = {
                "gold": t.texts("test"), "hyp": hyps, "label": t.labels("test"), "wer": wers}
        # synthetic invariance pairs from the *train* split (WER not needed here)
        h_tr, _ = synth_noise_split(t.texts("train"), float(np.mean(synthetic_wers)), cfg.train.seed + 1, compute_wer=False)
        pairs_gold += t.texts("train"); pairs_hyp += h_tr
    # --- two encoders: baseline vs invariant --------------------------------------------------
    variants = {"cnm": replace(cfg, train=replace(cfg.train, asr_weight=0.0, aug_prob=0.0)),
                "cnm+inv": replace(cfg, train=replace(cfg.train, asr_weight=invariance_weight, aug_prob=aug_prob))}
    partial = Path(save_dir) / "regime3.partial.json" if save_dir is not None else None
    for vname, vcfg in variants.items():
        model, feat, _, _ = run_cnm_multitask(train_tasks, vcfg, device, cache_dir,
                                              asr_pairs_texts=(pairs_gold, pairs_hyp) if vname == "cnm+inv" else None,
                                              aug_texts=aug if vname == "cnm+inv" else None, monitor=False)
        for ds_name, per_asr in test_sets.items():
            task = slurp if ds_name == "slurp" else next(t for t in text_tasks if t.name == ds_name)
            if task.kind != "classify":
                continue
            if model.projectors.has(task.name):
                proj = cnm_projector(model, task.name)
            else:  # held-out SLURP: closed-form metric from shots
                z_tr = encode_texts(model.encoder, feat.encode_many(task.texts("train")), device)
                rng = np.random.default_rng(cfg.train.seed)
                idx = sample_shots(task.labels("train"), cfg.fewshot.shots, rng)
                proj = fit_closed_form(z_tr[idx], task.labels("train")[idx], cfg.fewshot.method, cfg.fewshot.rank)
            for asr_name, te in per_asr.items():
                r = _asr_eval_one(model.encoder, feat, task, proj, device, te["gold"], te["hyp"], te["label"], te["wer"],
                                  cfg.fewshot.shots, cfg.train.seed)
                for proto_name, rr in r.items():
                    results.setdefault(ds_name, {}).setdefault(asr_name, {})[f"{vname} ({proto_name} protos)"] = rr
                log.info(f"[ASR:{ds_name}/{asr_name}/{vname}] gold={r['fulltrain']['gold_acc']:.4f} "
                         f"asr={r['fulltrain']['asr']['overall_acc']:.4f} wer={r['fulltrain']['asr']['corpus_mean_wer']:.3f}")
        if partial is not None:
            save_json({"config": cfg.to_dict(), "holdout_slurp": holdout_slurp, "results": results, "stage": vname}, partial)
    if baselines:
        for ds_name, per_asr in test_sets.items():
            task = slurp if ds_name == "slurp" else next(t for t in text_tasks if t.name == ds_name)
            if task.kind != "classify" or (ds_name == "slurp" and holdout_slurp):
                continue  # a held-out SLURP has no gold training labels for the baselines either
            asl_cfg = replace(cfg, train=replace(cfg.train, steps=min(cfg.train.steps, anysimlite_steps))) if anysimlite else None
            rows = _baseline_asr_rows(task, per_asr, potion, asl_cfg, device, cfg.train.seed, cache_dir)
            for asr_name, per_model in rows.items():
                results.setdefault(ds_name, {}).setdefault(asr_name, {}).update(per_model)
    return {"config": cfg.to_dict(), "holdout_slurp": holdout_slurp, "results": results}


# ------------------------------------------------------------------------------------------


def _strip(r: dict) -> dict:
    return {k: v for k, v in r.items() if k not in ("correct_fulltrain",)}


def _short(r: dict) -> str:
    keys = [k for k in ("acc", "f1", "auc", "acc_fulltrain_prototypes", "acc_fulltrain_threshold") if k in r]
    return ", ".join(f"{k}={r[k]:.4f}" for k in keys)
