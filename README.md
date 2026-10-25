# One Encoder, Many Nuances: Adding On-Device Text Classification Tasks in Closed Form

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SayanRakshit/cnm/blob/main/CNM_Colab.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Code and results for the paper *One Encoder, Many Nuances: Adding On-Device Text Classification Tasks in Closed Form*
(Sayan Rakshit, 2026; arXiv link to follow).

**CNM** (Conditional Nuance Metrics) is one shared, vocabulary-free tiny text encoder (hashed word channel +
character channel, 1.1 MB in int8) plus a **1 KB low-rank similarity metric per task**. A new task is added from 20
labelled examples per class **in closed form** — no gradient steps. The repository also contains a faithful
reimplementation of **AnySimLite** (Ghosh et al., Interspeech 2026, arXiv:2606.26452), the per-task baseline it
extends, cheap lexical / static-embedding baselines, and an evaluation on real speech (SLURP audio → Whisper →
intent accuracy vs WER). Every number in the paper is produced by one command (`scripts/reproduce_all.py`) on a
free Colab T4.

| | AnySimLite (per-task) | CNM (this repo) |
|---|---|---|
| encoder | one per task, task vocabulary | **one shared**, hashed features, no vocabulary |
| footprint for J tasks | J × ~700 KB (7.96 MB for 8 tasks) | **1.09 MB once + ~1 KB per task** (1.10 MB for 8 tasks) |
| new task | retrain a model | **closed-form metric from 20 shots/class** |
| word knowledge | the task's own training words | **distilled from general English** (40k words + phrases + sentences); hashed table initialised in closed form from the teacher's word vectors |
| speech | not evaluated on ASR output | ASR-invariance loss, accuracy vs WER on SLURP with Whisper transcripts |

## Results

Full tables (Markdown) are in [`results/tables/`](results/tables/); the commands that produced them are in
[`REPRODUCE.md`](REPRODUCE.md).

**Seen tasks** (full training data, 20 exemplars per class at inference; accuracy, F1 for SMS, ROC-AUC for Jigsaw):

| Task | AnySimLite paper | AnySimLite (our per-task) | **CNM shared** | TF-IDF+LR | KB per task: ASL / CNM |
|---|---|---|---|---|---|
| SNIPS | 98.21 | 96.00 | **97.20** | 97.00 | 202 / 1.1 |
| ATIS | 97.62 | **98.89** | 98.77 | 97.05 | 82 / 1.1 |
| SMS Spam (F1) | 97.50 | **98.42** | 97.63 | 96.77 | 184 / 1.0 |
| AG News | 91.12 | 89.58 | 92.32 | **92.33** | 1460 / 1.1 |
| IMDB | 88.68 | 85.25 | 86.91 | **90.45** | 1596 / 1.0 |
| Sentiment140 | 80.22 | 79.61 | 80.42 | **80.52** | 1516 / 1.0 |
| Jigsaw (AUC) | 94.20 | 95.99 | 96.98 | **97.59** | 1626 / 1.1 |
| QQP | **82.77** | 75.14 | 78.53 | 82.44 | 1294 / 1.0 |
| mean (7 classification tasks) | 92.76 | 92.09 | **93.07** | 93.36 | **7960 / 1096 total** |

**Unseen tasks, 20 shots per class** (leave-one-task-out; mean over 10 draws):

| Held-out task | **CNM closed-form** | CNM + LR on shots | TF-IDF+LR @20 | AnySimLite trained on the 20 shots | potion-8M + LR @20 |
|---|---|---|---|---|---|
| SNIPS | 87.2 | 86.8 | **92.3** | 84.9 | 89.4 |
| ATIS | 64.6 | 59.7 | **78.8** | 77.9 | 59.3 |
| SMS Spam | 93.9 | 93.3 | 81.7 | 82.4 | **95.0** |
| AG News | 75.3 | 76.3 | 62.7 | 38.0 | **81.3** |
| IMDB | 66.4 | 67.1 | 67.1 | 55.2 | **78.8** |
| SLURP (91 intents) | 48.8 | 52.9 | 60.6 | 10.8 | **68.5** |
| mean | 72.7 | 72.7 | 73.9 | 58.2 | **78.7** |
| bytes per task | **1.1 K** | 1.1 K | 0.1–2.9 M | 0.1–1.6 M | 2–23 K + 7.5 MB shared |

**What makes task addition work** (2 held-out tasks, 6k steps; closed-form / LR accuracy on AG News): full model
71.9 / 74.5 → without the general-English corpus 48.4 / 47.6, without the closed-form table initialisation 65.2 / 67.1,
without the static path 67.9 / 69.5, with a 16k-row table (0.57 MB) 67.4 / 68.6.

**Real speech** (SLURP, Whisper tiny.en transcripts, corpus WER 43 %): CNM 78.6 on gold → 51.7 on ASR; with the
invariance loss 79.0 → 54.3 (+2.6, better in every WER band); TF-IDF+LR 82.0 → 58.4 (2.9 MB for this one task);
potion-8M+LR 81.7 → 55.4; per-task AnySimLite 54.5 → 33.3.

## Install and test

```bash
pip install -r requirements.txt -r requirements-optional.txt   # optional deps are auto-detected at run time
python scripts/run_smoke.py --real          # ~2 min on CPU: real GitHub-hosted datasets, every stage, asserts, tables
python -m pytest -q tests/                  # 15 unit tests, no network
```

## Reproduce the paper

One command, stage by stage, restart-safe (`REPRODUCE.md` has the per-stage commands, runtimes and what each table is):

```bash
python scripts/reproduce_all.py                         # ≈18 GPU-hours on a T4, everything under results/
python scripts/reproduce_all.py --stages table1,table2  # or any subset of smoke,table1,table2,transcribe,table3,ablations,fs_ablations,tables
python scripts/reproduce_all.py --fast                  # quarter budgets: complete dry run in ≈4 h
```

| table | script | content |
|---|---|---|
| 1 | `run_regime1.py` | full-data protocol on 8 datasets: AnySimLite paper numbers, our per-task reimplementation, the shared CNM encoder, TF-IDF / NB-SVM / potion baselines, footprint, CPU latency |
| 2 | `run_regime2.py` | leave-one-task-out few-shot: the encoder never saw the held-out task; metric from 20 shots/class (closed-form variants and LR), vs TF-IDF / potion / AnySimLite trained on the shots |
| 3 | `transcribe_slurp.py`, `run_regime3.py` | real speech: SLURP intent accuracy on Whisper tiny/base/small transcripts, binned by WER, with vs without the invariance loss, vs TF-IDF / potion / per-task AnySimLite; `--holdout_slurp` = transfer to an unseen task |
| 4 | `run_regime1.py --skip_anysimlite ...`, `collect_ablations.py`, `collect_fewshot_ablations.py` | ablations: metric rank, embedding size, table size, subword n-grams, distillation terms, closed-form init, static path |

## Method

Shared encoder φ(x) ∈ S^{d−1} (d = 64): hashed unigram/bigram/char-3-gram features (32k-row table, 2 hashes each)
→ BiLSTM + attention ‖ mean of the hashed word vectors (static path) ‖ character CNN → dense → L2.
Task t owns W_t ∈ R^{d×r} (r = 16); similarity under t is cos(W_tᵀφ(x), W_tᵀφ(x′)).

* **Seen tasks:** W_t is trained jointly with φ by a task-conditioned supervised contrastive loss on task-homogeneous
  batches whose members mostly share a teacher-embedding cluster (the AnySimLite "hard pair" idea made scalable),
  plus feature-level distillation from MiniLM on the task texts.
* **General vocabulary:** a hashed encoder only knows words it has seen, so every step also distils MiniLM embeddings
  of ≈40k frequent English words (`wordfreq`), ≈120k 2–5-word phrases and ≈120k Wikipedia sentences
  (`wikitext-103`; Brown corpus fallback) — no labels, no text of any evaluation task (`cnm/corpus.py`).
  The word table is initialised in closed form: a hashed word is the sum of the rows it hits, so the Model2Vec
  recipe (store the teacher's vector per word) becomes a sparse least-squares problem `A E ≈ Y`, solved with damped
  LSQR in ~10 s (`cnm/init.py`).
* **Unseen tasks:** W_t is estimated from the shots alone — Ledoit-Wolf-shrunk within-class whitening followed by the
  top-r principal directions (`whiten_pca`; `lda`, `whiten`, `identity` and an LR head are reported too) — and
  classification is nearest prototype.
* **Speech:** an InfoNCE term pulls gold transcripts and their ASR hypotheses together, and ASR hypotheses of
  training utterances are used as extra views.

Common flags (all scripts): `--steps --batch_size --lr --max_train --teacher {auto,minilm,tfidf_svd} --kd_weight
--kd_mode {feature,relational} --no_general --gkd_weight --no_cf_init --no_static_path --n_buckets --embed_dim --rank
--subword_ngram {0,3} --shots --n_draws --seed --preset smoke`.  Regimes 2/3 also accept `--cnm_steps`; regime 2 has
`--resume --potion --setfit`; regime 3 has `--potion --anysimlite --holdout_slurp`.

## Datasets (all public; downloaded and cached under `data_cache/`)

| task | source (tried in order) | split policy |
|---|---|---|
| snips, atis | MiuLab/SlotGated-SLU GitHub mirror (official train/valid/test) | ATIS: 8 coarse classes = 8 most frequent primary intents (AnySimLite setting) |
| sms_spam | GitHub mirror of the UCI TSV → UCI zip → HF `ucirvine/sms_spam` | stratified 80/10/10, seed 0 |
| ag_news | HF `fancyzhx/ag_news` → CharCnn_Keras GitHub mirror | official test; 5 % val carved from train |
| imdb | HF `stanfordnlp/imdb` → Stanford tarball | official test; 5 % val |
| sentiment140 | Stanford zip → HF | 20k held-out test + official 359-item test; train capped at 200k |
| jigsaw | Kaggle CSVs in `data_cache/_raw/jigsaw_raw/` → HF mirrors | 6-label ROC-AUC |
| qqp | HF `nyu-mll/glue` (qqp) | GLUE validation used as test (test labels hidden) |
| slurp | pswietojanski/slurp GitHub (text/metadata); audio from Zenodo via `transcribe_slurp.py` | official train/devel/test |
| general corpus | `wordfreq` top-40k words; `Salesforce/wikitext` (wikitext-103-raw, streamed) → Brown corpus (nltk_data) | distillation only, no labels |

Networks that block Hugging Face / UCI / Stanford still get snips, atis, sms_spam, ag_news, slurp from GitHub
mirrors; the other loaders raise a clear error and are skipped with a warning.

## Layout

```
cnm/
  features.py   hashed (vocabulary-free) + per-task-vocabulary featurizers, char ids, collate
  models.py     Encoder (word BiLSTM-attention || static path || char CNN -> dense -> L2), ProjectorBank, CosineHead, CNM, AnySimLiteModel
  mining.py     teacher embeddings (MiniLM | TF-IDF-SVD), clustering, HardBatchSampler (8:2 hard/random), AnySimLite pair sampler
  corpus.py     general-English distillation corpus (wordfreq words, wikitext/Brown sentences, phrases), cached
  init.py       closed-form (LSQR) initialisation of the hashed word table from teacher word embeddings
  losses.py     SupCon, cosine-BCE, feature KD, relational KD, InfoNCE (ASR invariance)
  train.py      multi-task training loop (+ general-corpus distillation stream), AnySimLite pair training, encoding
  fewshot.py    closed-form projectors (identity | whiten | lda | whiten_pca), LR head, prototypes / exemplar aggregation
  evaluate.py   metrics, bootstrap CIs, footprint accounting, CPU latency
  baselines.py  TF-IDF+LR, NB-SVM, optional Model2Vec/potion and SetFit
  asr.py        text normalisation, WER, synthetic ASR noise, SLURP audio download, faster-whisper transcription
  pipeline.py   regime1 / regime2 / regime3 (partial saves, resume)
  tables.py     Markdown + LaTeX tables, AnySimLite paper numbers
  data.py       loaders + caching;  synthetic.py: smoke-test tasks
scripts/        reproduce_all.py, run_smoke.py, run_regime{1,2,3}.py, transcribe_slurp.py, make_tables.py,
                merge_regime1.py, collect_ablations.py, collect_fewshot_ablations.py
tests/          pytest suite (CPU, no network)
```

## Notes on fairness

* The AnySimLite reimplementation follows the paper (word+char encoder, task vocabulary, labelled pairs
  8:2 intra/inter-cluster, 20 exemplars/class with score aggregation).  Unspecified details (pair loss,
  aggregation, kernel widths, splits) are documented in the code; treat our numbers as a reimplementation.
* Per-task models get 8 000 steps each; the shared encoder gets 32 000 steps for all tasks together
  (half the per-task total); AnySimLite encodes 2× texts per step (pairs).
* Cheap baselines are always reported: several AnySimLite paper numbers are below TF-IDF/NB-SVM.
* Synthetic ASR noise is a development stand-in only; headline speech results use real Whisper transcripts.
* Few-shot numbers are means ± std over 10 random draws of the 20 shots per class.

## Citation

```bibtex
@article{rakshit2026cnm,
  title   = {One Encoder, Many Nuances: Adding On-Device Text Classification Tasks in Closed Form},
  author  = {Rakshit, Sayan},
  journal = {arXiv preprint},
  year    = {2026}
}
```

The history of the method (what failed and why) is in `CHANGELOG.md`.  Licensed under MIT.
