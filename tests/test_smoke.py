"""Unit + integration tests (CPU, no network): `pytest -q tests/`"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cnm.asr import accuracy_vs_wer, corpus_wer, synth_noise_split, wer  # noqa: E402
from cnm.config import FeatConfig, ModelConfig, smoke_config, with_overrides  # noqa: E402
from cnm.evaluate import bootstrap_ci, cnm_footprint, paired_bootstrap_delta  # noqa: E402
from cnm.features import CHAR_VOCAB, HashedFeaturizer, VocabFeaturizer, collate, tokenize  # noqa: E402
from cnm.fewshot import class_scores, fit_closed_form, pair_threshold, prototypes, sample_shots  # noqa: E402
from cnm.losses import infonce_pair_loss, relational_kd_loss, supcon_loss  # noqa: E402
from cnm.mining import HardBatchSampler, cluster_embeddings, sample_pairs, teacher_embeddings  # noqa: E402
from cnm.models import CNM, AnySimLiteModel  # noqa: E402
from cnm.pipeline import regime1, regime2  # noqa: E402
from cnm.synthetic import make_synthetic_tasks  # noqa: E402
from cnm.tables import md_to_latex, table_regime1, table_regime2  # noqa: E402
from cnm.train import encode_texts, prepare_task_state, train_multitask  # noqa: E402


def test_tokenize_and_hash_determinism():
    assert tokenize("Hello, World! it's 9am") == ["hello", ",", "world", "!", "it's", "9am"]
    f = HashedFeaturizer(FeatConfig(n_buckets=1024, n_hashes=2))
    a, b = f.encode("play jazz music"), f.encode("play jazz music")
    assert np.array_equal(a.word, b.word) and np.array_equal(a.char, b.char)
    assert a.word.shape == (3, f.K) and a.word.min() >= 1 and a.word.max() < 1024
    assert a.char.max() < CHAR_VOCAB and a.char.min() >= 1
    g = HashedFeaturizer(FeatConfig(n_buckets=1024, subword_ngram=3, max_subgrams=4))
    assert g.encode("play").word.shape[1] == g.K == 2 * (1 + 1 + 4)
    assert f.encode("").word.shape[0] == 1 and f.encode("").char.shape[0] == 1  # empty text is safe


def test_vocab_featurizer():
    v = VocabFeaturizer(FeatConfig(), min_freq=1).fit(["a b c", "a b"])
    assert v.n_rows == 5 and v.encode("a z").word.tolist() == [[2], [1]]


def test_collate_and_model_shapes():
    f = HashedFeaturizer(FeatConfig(n_buckets=512))
    items = f.encode_many(["short", "a somewhat longer sentence here", "mid length"])
    b = collate(items)
    assert b["word"].shape[0] == 3 and b["wmask"].sum(1).tolist() == [1, 5, 2]
    cfg = ModelConfig(word_dim=8, lstm_hidden=8, char_filters=4, embed_dim=16, proj_rank=4)
    m = CNM(f.n_rows, cfg)
    m.add_task("t1")
    z = m.embed(b)
    assert z.shape == (3, 16) and torch.allclose(z.norm(dim=1), torch.ones(3), atol=1e-4)
    u = m.project(z, "t1")
    assert u.shape == (3, 4) and torch.allclose(u.norm(dim=1), torch.ones(3), atol=1e-4)
    a = AnySimLiteModel(f.n_rows, cfg)
    assert a.embed(b).shape == (3, 16)


def test_losses_finite_and_sensible():
    torch.manual_seed(0)
    u = torch.nn.functional.normalize(torch.randn(16, 8), dim=1)
    y = torch.arange(16) % 4
    l = supcon_loss(u, y, 0.1)
    assert torch.isfinite(l) and l.item() > 0
    # perfectly clustered embeddings -> lower loss than random
    protos = torch.nn.functional.normalize(torch.randn(4, 8), dim=1)
    u2 = torch.nn.functional.normalize(protos[y] + 0.01 * torch.randn(16, 8), dim=1)
    assert supcon_loss(u2, y, 0.1) < l
    assert supcon_loss(u, torch.arange(16), 0.1).item() == 0.0  # no positives -> ignored
    assert torch.isfinite(relational_kd_loss(u, torch.randn(16, 32)))
    za = torch.randn(8, 8)
    assert infonce_pair_loss(za, za, 0.1) < infonce_pair_loss(za, torch.randn(8, 8), 0.1)


def test_losses_under_fp16_autocast():
    """Regression: under CUDA fp16 autocast the similarity matrix used to be fp16 and masked_fill(-1e9)
    overflowed.  Losses must run with autocast active and return fp32."""
    torch.manual_seed(0)
    u = torch.nn.functional.normalize(torch.randn(16, 8), dim=1)
    y = torch.arange(16) % 4
    for dt in (torch.float16, torch.bfloat16):
        with torch.autocast(device_type="cpu", dtype=dt):
            ls = [supcon_loss(u, y, 0.07), relational_kd_loss(u, torch.randn(16, 32)), infonce_pair_loss(u, u, 0.07)]
        assert all(l.dtype == torch.float32 and torch.isfinite(l) for l in ls)


def test_closed_form_projectors_small_n():
    rng = np.random.default_rng(0)
    d, C, k = 64, 2, 20  # n=40 < d=64: the regime where plain LDA is singular
    means = rng.normal(size=(C, d)) * 1.5
    zs = np.concatenate([means[c] + rng.normal(size=(k, d)) for c in range(C)])
    ys = np.repeat(np.arange(C), k)
    zq = np.concatenate([means[c] + rng.normal(size=(300, d)) for c in range(C)])
    yq = np.repeat(np.arange(C), 300)
    for m, r in [("identity", 64), ("whiten", 64), ("lda", 1), ("whiten_pca", 16)]:
        p = fit_closed_form(zs, ys, m, rank=16)
        assert p.rank == r, (m, p.rank)
        assert np.isfinite(p.W).all()
        pred = class_scores(p.apply(zq), p.apply(zs), ys, C, "prototype").argmax(1)
        assert (pred == yq).mean() > 0.9, m
    for agg in ("mean", "max", "topk"):
        p = fit_closed_form(zs, ys, "whiten", 16)
        pred = class_scores(p.apply(zq), p.apply(zs), ys, C, agg).argmax(1)
        assert (pred == yq).mean() > 0.85, agg


def test_shots_prototypes_threshold():
    y = np.array([0] * 30 + [1] * 5)
    idx = sample_shots(y, 10, np.random.default_rng(0))
    assert (y[idx] == 0).sum() == 10 and (y[idx] == 1).sum() == 5
    P = prototypes(np.eye(4, dtype=np.float32)[[0, 0, 1, 1]], np.array([0, 0, 1, 1]), 3)
    assert P.shape == (3, 4) and P[2].sum() == 0
    sim = np.array([0.9, 0.8, 0.3, 0.1])
    assert 0.3 < pair_threshold(sim, np.array([1, 1, 0, 0])) < 0.8


def test_mining_and_sampler():
    rng = np.random.default_rng(0)
    texts = [f"doc {i} about {'cats' if i % 2 else 'dogs'} number {i % 7}" for i in range(200)]
    emb, method = teacher_embeddings(texts, "tfidf_svd")
    assert method == "tfidf_svd" and emb.shape[0] == 200
    cl = cluster_embeddings(emb, n_clusters=10)
    assert cl.shape == (200,) and len(np.unique(cl)) > 1
    labels = np.array([i % 2 for i in range(200)])
    s = HardBatchSampler(labels, cl, batch_size=32, hard_ratio=0.8, seed=0)
    for _ in range(20):
        idx = s.next_batch()
        assert len(idx) == 32 and len(np.unique(idx)) == 32
        _, counts = np.unique(labels[idx], return_counts=True)
        assert counts.min() >= 8  # binary minority >= B/4
    I, J, Y = sample_pairs(labels, cl, 100, rng)
    assert len(I) == 100 and set(np.unique(Y)) <= {0.0, 1.0}
    assert all(labels[i] == labels[j] for i, j, y in zip(I, J, Y) if y == 1)
    assert all(labels[i] != labels[j] for i, j, y in zip(I, J, Y) if y == 0)


def test_asr_noise_and_wer():
    assert wer("set an alarm", "set an alarm") == 0.0
    assert abs(wer("a b c d", "a b x d") - 0.25) < 1e-9
    texts = ["please play some relaxing jazz music in the living room"] * 200
    hyps, wers = synth_noise_split(texts, 0.25, seed=1)
    cw = corpus_wer(texts, hyps)
    assert 0.12 < cw < 0.45 and len(hyps) == 200 and wers.shape == (200,)
    r = accuracy_vs_wer(np.array([1, 1, 0, 1]), np.array([1, 0, 0, 1]), np.array([0.0, 0.1, 0.3, 0.9]))
    assert r["overall_acc"] == 0.75 and r["bins"]["wer=0"]["n"] == 1 and r["bins"]["wer>0.5"]["acc"] == 1.0


def test_bootstrap_and_footprint():
    c = np.array([1] * 90 + [0] * 10)
    lo, hi = bootstrap_ci(c, n_boot=200)
    assert lo < 0.9 < hi
    d = paired_bootstrap_delta(c, np.roll(c, 5), n_boot=100)
    assert abs(d["delta"]) < 1e-9
    f = HashedFeaturizer(FeatConfig(n_buckets=256))
    m = CNM(f.n_rows, ModelConfig(word_dim=4, lstm_hidden=4, char_filters=2, embed_dim=8, proj_rank=2))
    tasks = make_synthetic_tasks(seed=0, n_train=20, n_val=5, n_test=5)[:2]
    for t in tasks:
        m.add_task(t.name)
    fp = cnm_footprint(m, tasks)
    assert fp["total_bytes"] == fp["encoder_bytes"] + sum(fp["per_task_bytes"].values())


def test_training_end_to_end_tiny():
    torch.manual_seed(0)
    cfg = with_overrides(smoke_config(), train=dict(steps=60, batch_size=32, eval_every=1000, log_every=1000))
    tasks = make_synthetic_tasks(seed=1, n_train=200, n_val=40, n_test=60)[:3]
    f = HashedFeaturizer(cfg.feat)
    states = [prepare_task_state(t, f, cfg, None, 0) for t in tasks]
    model = CNM(f.n_rows, cfg.model)
    hist = train_multitask(model, states, cfg.train, torch.device("cpu"))
    assert hist == [] or np.isfinite(hist[-1]["loss"])
    z = encode_texts(model.encoder, states[0].encoded, torch.device("cpu"))
    assert z.shape == (200, cfg.model.embed_dim) and np.isfinite(z).all()


@pytest.mark.slow
def test_regimes_on_synthetic(tmp_path):
    cfg = with_overrides(smoke_config(), train=dict(steps=80, batch_size=32, eval_every=1000, log_every=1000),
                         fewshot=dict(n_draws=2, shots=8))
    tasks = make_synthetic_tasks(seed=2, n_train=300, n_val=60, n_test=120)
    r1 = regime1(tasks, cfg, torch.device("cpu"), None, baselines=True, latency=False)
    assert set(r1["cnm"]) == {t.name for t in tasks}
    md = table_regime1(r1)
    assert "| syn_intent |" in md and "\\begin{tabular}" in md_to_latex(md.split("\n\n")[0])
    r2 = regime2(tasks, cfg, torch.device("cpu"), None, holdouts=["syn_topic"], anysimlite_shots=False)
    assert "cnm_whiten_pca" in r2["holdout"]["syn_topic"] and "| syn_topic |" in table_regime2(r2)


def test_general_corpus_offline_and_general_kd():
    """v6: general-English distillation stream — corpus from training texts (offline), even group sampling,
    and a few training steps with the extra feature-KD term."""
    from cnm.config import GeneralConfig
    from cnm.corpus import general_corpus, phrases_from_sentences, words_from_texts
    from cnm.train import GeneralKD

    tasks = make_synthetic_tasks(seed=3, n_train=150, n_val=30, n_test=30)[:2]
    texts = [x for t in tasks for x in t.texts("train")]
    gc = GeneralConfig(network=False, n_words=50, n_phrases=40, n_sentences=40, min_words=3, max_words=30, batch_size=12)
    corpus = general_corpus(None, gc, fallback_texts=texts, allow_network=False)
    assert set(corpus.groups) <= {"words", "phrases", "sentences"} and len(corpus) > 20
    assert corpus.sources["words"] == "training-texts"
    assert all(" " not in corpus.texts[i] for i in corpus.groups["words"])  # words are single tokens
    assert len(words_from_texts(texts, 10)) == 10 and len(phrases_from_sentences(["a b c d e f"], 5)) == 5
    feat = HashedFeaturizer(smoke_config().feat)
    cfg = with_overrides(smoke_config(), train=dict(steps=40, batch_size=24, eval_every=1000, log_every=20))
    states = [prepare_task_state(t, feat, cfg, None, 0) for t in tasks]
    tdim = states[0].teacher.shape[1]  # the same teacher space as the task-text KD
    teacher = np.random.default_rng(0).normal(size=(len(corpus), tdim)).astype(np.float16)
    g = GeneralKD(feat.encode_many(corpus.texts), teacher, corpus.groups, weight=1.0, batch_size=12)
    idx = g.sample(np.random.default_rng(0))
    assert len(idx) == 4 * len(corpus.groups) and all(0 <= i < len(corpus) for i in idx)
    model = CNM(feat.n_rows, cfg.model, teacher_dim=tdim)
    hist = train_multitask(model, states, cfg.train, torch.device("cpu"), general=g)
    assert hist and np.isfinite(hist[-1]["loss"]) and "general_kd" in hist[-1] and 0 <= hist[-1]["general_kd"] <= 2
    # without a kd_head the stream is skipped, not fatal
    m2 = CNM(feat.n_rows, cfg.model)
    hist2 = train_multitask(m2, states, cfg.train, torch.device("cpu"), general=g)
    assert hist2 and "general_kd" not in hist2[-1]
    # a teacher of another dimensionality is skipped with a warning, not a crash
    g_bad = GeneralKD(g.encoded, np.zeros((len(corpus), tdim + 3), np.float16), corpus.groups, 1.0, 12)
    hist3 = train_multitask(CNM(feat.n_rows, cfg.model, teacher_dim=tdim), states, cfg.train, torch.device("cpu"), general=g_bad)
    assert hist3 and "general_kd" not in hist3[-1]


def test_wikitext_cleaning():
    from cnm.corpus import _clean_wikitext

    s = _clean_wikitext("The band ' s album ( released in 1999 ) sold 1 @,@ 000 copies , a 20 @-@ year record .")
    assert s == "The band's album (released in 1999) sold 1,000 copies, a 20-year record."


def test_closed_form_word_table_init():
    """v7: least-squares init of the hashed table reproduces (PCA'd) teacher word vectors and leaves padding at 0."""
    from cnm.init import init_word_table_from_teacher, word_rows

    feat = HashedFeaturizer(FeatConfig(n_buckets=2 ** 12))
    words = [f"word{i}" for i in range(300)]
    rng = np.random.default_rng(0)
    teacher = (rng.normal(size=(300, 6)) @ rng.normal(size=(6, 48))).astype(np.float32)  # low-rank targets
    emb = torch.nn.Embedding(feat.n_rows, 16, padding_idx=0)
    torch.nn.init.normal_(emb.weight, std=0.1)
    before = emb.weight.detach().clone()
    st = init_word_table_from_teacher(emb, feat, words, teacher)
    assert st["fit_cosine_mean"] > 0.95 and st["rows_touched"] > 300
    assert torch.all(emb.weight[0] == 0) and not torch.allclose(emb.weight, before)
    r = word_rows(feat, "hello")
    assert r.ndim == 1 and (r > 0).all() and len(r) <= feat.K - feat.cfg.n_hashes  # bigram rows excluded
    # the static path changes the encoder input size but not the output
    cfg = smoke_config().model
    e1 = CNM(feat.n_rows, cfg).encoder
    e2 = AnySimLiteModel(feat.n_rows, cfg).encoder
    assert e1.static_path and not e2.static_path and e1.proj.in_features == e2.proj.in_features + cfg.word_dim
    b = collate(feat.encode_many(["hello world", "a longer sentence here"]))
    assert e1(b).shape == (2, cfg.embed_dim)
