"""CNM — Conditional Nuance Metrics.

One shared, vocabulary-free tiny encoder (hashed word channel + character channel,
following the AnySimLite word+char design) plus a low-rank *per-task* similarity
metric.  Extends AnySimLite (Ghosh et al., 2026, arXiv:2606.26452) with:

  1. a single shared encoder for all tasks (footprint ~1 encoder + a few KB/task
     instead of J x 700 KB),
  2. closed-form (gradient-free) task addition from 20 shots per class,
  3. ASR-invariant training and evaluation on real spoken data (SLURP).
"""

__version__ = "0.1.0"
