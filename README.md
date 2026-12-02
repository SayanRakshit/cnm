# One Encoder, Many Nuances: Adding On-Device Text Classification Tasks in Closed Form

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SayanRakshit/cnm/blob/main/CNM_Colab.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

<p align="center">
  <img src="CNM_teaser_git.png" width="100%" alt="CNM teaser">
</p>
<b>Eight classifiers, one encoder.</b> AnySimLite ships a separate model per task — 7,960 KB for eight tasks, and every new task means a new vocabulary, a new training run and another model on the device.
CNM keeps a single frozen 1.1 MB encoder and gives each task a 1 KB <i>lens</i>: 1,096 KB for all eight (7× smaller), higher average accuracy (93.1 vs 92.1), and a brand-new task is added from just 20 examples per class in closed form — zero gradient steps, zero forgetting.
</em></p>

Code and results for *One Encoder, Many Nuances: Adding On-Device Text Classification Tasks in Closed Form*
(Sayan Rakshit, 2026). Paper: [arXiv:2612.00445](https://arxiv.org/abs/2612.00445).

**CNM** (Conditional Nuance Metrics) is one shared, vocabulary-free tiny text encoder (hashed word features +
character CNN, 1.11 M parameters = 1,087 KB at one byte per weight) plus a **1 KB low-rank similarity metric per
task**. A new task is added from 20 labelled examples per class **in closed form** (whitening + PCA), with no
gradient steps. The repository also contains a reimplementation of the per-task baseline it extends,
**AnySimLite** (Ghosh et al., Interspeech 2026, https://arxiv.org/abs/2606.26452), TF-IDF / NB-SVM / potion baselines, and an
evaluation on real speech (SLURP audio → Whisper → intent accuracy vs. WER).

Every number in the paper is produced by one command on a free Colab T4:

```bash
python scripts/reproduce_all.py            # all tables, ≈15–20 GPU-hours; restart-safe
python scripts/reproduce_all.py --stages table1,table2   # any subset of smoke,table1,table2,transcribe,table3,ablations,fs_ablations,tables
python scripts/reproduce_all.py --fast     # quarter budgets, a complete dry run in ≈4 h
```

## Results

Full tables are in [`results/tables/`](results/tables/). Accuracies are measured with fp32 weights; storage
figures count one byte per weight (8-bit). TF-IDF storage is an estimate from the fitted vocabulary size.

**Seen tasks** — full training data, 20 exemplars per class at inference (accuracy; SMS = accuracy / F1;
Jigsaw = ROC-AUC):

| Task | AnySimLite paper | AnySimLite (ours, per task) | **CNM shared** | TF-IDF+LR | KB per task: ASL / CNM |
|---|---|---|---|---|---|
| SNIPS | 98.21 | 96.00 | **97.20** | 97.00 | 202 / 1.1 |
| ATIS | 97.62 | **98.89** | 98.77 | 97.05 | 82 / 1.1 |
| SMS Spam | **99.28** / 97.50 | **99.28** / 98.42 | 98.92 / 97.63 | 98.56 / 96.77 | 184 / 1.0 |
| AG News | 91.12 | 89.58 | 92.32 | **92.33** | 1460 / 1.1 |
| IMDB | 88.68 | 85.25 | 86.91 | **90.45** | 1596 / 1.0 |
| Sentiment140 | 80.22 | 79.61 | 80.42 | **80.52** | 1516 / 1.0 |
| Jigsaw (AUC) | 94.20 | 95.99 | 96.98 | **97.59** | 1626 / 1.1 |
| QQP | **82.77** | 75.14 | 78.53 | 82.44 | 1294 / 1.0 |
| mean (7 classification tasks) | 92.76 | 92.09 | **93.07** | 93.36 | **7960 / 1096 total** |

**Unseen tasks, 20 shots per class** — leave-one-task-out, the encoder never saw the held-out task
(mean over 10 draws):

| Held-out task | **CNM closed-form** | CNM + LR on shots | TF-IDF+LR @20 | AnySimLite trained on the 20 shots | potion-8M + LR @20 |
|---|---|---|---|---|---|
| SNIPS | 87.2 | 86.8 | **92.3** | 84.9 | 89.4 |
| ATIS | 64.6 | 59.7 | **78.8** | 77.9 | 59.3 |
| SMS Spam | 93.9 | 93.3 | 81.7 | 82.4 | **95.0** |
| AG News | 75.3 | 76.3 | 62.7 | 38.0 | **81.3** |
| IMDB | 66.4 | 67.1 | 67.1 | 55.2 | **78.8** |
| SLURP (91 intents)* | 48.8 | 52.9 | 60.6 | 10.8 | **68.5** |
| mean | 72.7 | 72.7 | 73.9 | 58.2 | **78.7** |
| bytes per task | **1.1 K** | 0.1–5.9 K | ≤0.6 M | ≈0.1 M | 0.3–23 K + 7.5 MB shared |

\* SLURP uses the un-reduced whitening variant (rank 64, ≈10 KB); rank-16 whiten-PCA gives 43.3.

**Real speech** — SLURP, Whisper tiny.en transcripts, mean utterance WER 43 %: CNM 78.6 on gold → 51.7 on ASR;
with the invariance loss 79.0 → 54.3 (+2.6, better in every WER band); TF-IDF+LR 82.0 → 58.4; potion-8M+LR
81.7 → 55.4; per-task AnySimLite 54.5 → 33.3.

## Install and test

```bash
pip install -r requirements.txt -r requirements-optional.txt   # optional deps are auto-detected at run time
python scripts/run_smoke.py --real   # ~2 min on CPU: real datasets, every stage, asserts, tables
python -m pytest -q tests/           # unit tests, no network
```

## Layout

```
cnm/          the package: features, models, mining, corpus, init, losses, train, fewshot, evaluate,
              baselines, asr, pipeline (regime 1/2/3), tables, data, synthetic
scripts/      reproduce_all.py, run_smoke.py, run_regime{1,2,3}.py, transcribe_slurp.py,
              make_tables.py, collect_ablations.py, collect_fewshot_ablations.py
results/      tables/*.md — the tables in the paper
tests/        pytest suite (CPU, no network)
CNM_Colab.ipynb   the same pipeline as a notebook
```

Datasets are public and downloaded automatically into `data_cache/` (SNIPS, ATIS, SMS Spam, AG News, IMDB,
Sentiment140, Jigsaw, QQP, SLURP; split details in the paper's Appendix C). Jigsaw needs the Kaggle CSVs in
`data_cache/_raw/jigsaw_raw/` if the Hugging Face mirrors are unreachable.

## Citation

```bibtex
@misc{rakshit2026cnm,
  title         = {One Encoder, Many Nuances: Adding On-Device Text Classification Tasks in Closed Form},
  author        = {Rakshit, Sayan},
  year          = {2026},
  eprint        = {2612.00445},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2612.00445}
}
```

Licensed under MIT.
