# Table 1 — seen tasks, full training data (20 exemplars per class at inference)

| Task | Metric | AnySimLite (paper) | AnySimLite (ours, per-task) | CNM shared (20-shot protos) | CNM shared (full-train protos) | TF-IDF+LR | NB-SVM | Per-task bytes: ASL / CNM |
|---|---|---|---|---|---|---|---|---|
| snips | acc | 98.21 | 96.03 / 96.00 ± 0.00 | 97.21 / 97.20 ± 0.07 | 97.14 | 97.04 / 97.00 | 97.04 / 97.00 | 202 KB / 1136 B |
| atis | acc | 97.62 | 94.13 / 98.89 ± 0.00 | 93.03 / 98.77 ± 0.00 | 98.77 | 76.11 / 97.05 | 76.11 / 97.05 | 82.1 KB / 1152 B |
| sms_spam | f1/acc | 97.50 / 99.28 | 98.42 / 99.28 ± 0.00 | 97.63 / 98.92 ± 0.00 | 98.92 | 96.77 / 98.56 | 98.02 / 99.10 | 184 KB / 1056 B |
| ag_news | acc | 91.12 | 89.59 / 89.58 ± 0.01 | 92.32 / 92.32 ± 0.05 | 92.34 | 92.32 / 92.33 | 92.32 / 92.33 | 1460 KB / 1088 B |
| imdb | f1/acc | 88.68 / 88.68 | 85.24 / 85.25 ± 0.00 | 86.91 / 86.91 ± 0.03 | 86.88 | 90.45 / 90.45 | 90.04 / 90.04 | 1596 KB / 1056 B |
| sentiment140 | f1/acc | 80.17 / 80.22 | 79.61 / 79.61 ± 0.01 | 80.40 / 80.42 ± 0.29 | 80.58 | 80.51 / 80.52 | 80.43 / 80.44 | 1516 KB / 1056 B |
| jigsaw | roc-auc | 94.2 | 95.99 ± 0.01 | 96.98 ± 0.00 | – | 97.59 | 97.16 | 1626 KB / 1120 B |
| qqp | f1/acc | 82.96 / 82.77 | 72.29 / 75.14 | 74.27 / 78.53 | 80.01 | 75.35 / 82.44 | 75.35 / 82.44 | 1294 KB / 1024 B |

**Total on-device footprint for J=8 tasks (int8):** AnySimLite per-task models = 7960 KB; CNM = 1087 KB shared encoder + 8.5 KB task metrics/prototypes = **1096 KB**.

Cheap-baseline anchors from the literature: ag_news: n-gram TF-IDF 92.4 / fastText 92.5 (Zhang et al. 2015; Joulin et al. 2017); imdb: NBSVM-bigram 91.22 (Wang & Manning 2012)
