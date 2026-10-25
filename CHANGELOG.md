# Method history (what failed and why)

The versions below are the development history of this repository; the released code is the last one.
They are kept because the paper's few-shot ablation follows the same sequence.

| version | change | leave-one-task-out, 20 shots/class (SNIPS / AG News) |
|---|---|---|
| v1–v4 | shared hashed encoder, task-conditioned SupCon on hard batches, *relational* distillation (cosine-matrix MSE, weight 0.5) | 71.8 / 33.1 |
| v5 | *feature-level* distillation (linear head into the MiniLM space, weight 2.0) | 78.5 / 42.8 |
| v6 | general-English distillation corpus (40k words + 120k phrases + 120k Wikipedia sentences), char-3-gram hashing on by default | 83.3 / 59.9 |
| v7 | closed-form (LSQR) initialisation of the word table from teacher word vectors, static mean-word-vector path, 32k-row table | 84.4 / 71.9 (LR on shots 84.0 / 74.5) |
| v8 | no model change: feature cache, partial saves + `--resume`, `merge_regime1.py`, `reproduce_all.py` | – |

References at the same 20 shots/class: TF-IDF+LR 92.5 / 62.1, potion-base-8M+LR 89.4 / 81.3 (≈7× the encoder size).

Diagnosis that led from v5 to v6/v7: a hashed encoder has embedding rows only for features that occur in its
training texts, so a *new topic* task's words are meaningless at test time — even with all 115k AG News training
texts as prototypes the v5 encoder reached only 58 %.  Distilling a general vocabulary (as Model2Vec does for a
static table) removes the ceiling; initialising the table in closed form and letting word vectors reach the output
directly makes the 6k-step budget sufficient.

Infrastructure fixes along the way: fp16 overflow in the SupCon mask (losses now run in fp32 under autocast);
Jigsaw test split merged by id (the mirror concatenates text and label rows); Whisper normaliser applied only
inside WER; Drive symlink handling in the notebook.
