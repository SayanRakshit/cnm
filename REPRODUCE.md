# Reproducing every number

All commands run from the repository root.  Every stage writes JSON under `results/` as soon as it finishes
(`*.partial.json` while running), so an interrupted run is resumed by re-running the same command.
Runtimes are for a Colab T4; the shared encoder trains at ≈0.06 s/step.

## 0. Environment (Colab: cells 1–4 of `CNM_Colab.ipynb`)

```bash
pip install -r requirements.txt -r requirements-optional.txt
python scripts/run_smoke.py --real && python -m pytest -q tests/        # ~3 min on CPU
```
Keep `data_cache/`, `results/` and `asr/` on persistent storage (the notebook links them to Google Drive).

## 1. One command

```bash
python scripts/reproduce_all.py            # all stages below, ≈18 h
python scripts/reproduce_all.py --fast     # quarter budgets, ≈4 h, for checking the pipeline
```

## 2. Stage by stage

| stage | command | time | output |
|---|---|---|---|
| Table 1 | `python scripts/run_regime1.py --tasks snips,atis,sms_spam,ag_news,imdb,sentiment140,jigsaw,qqp --steps 8000 --cnm_steps 32000 --potion --out results` | ≈2 h | `results/regime1.json`, `results/tables/regime1.*` |
| Table 2 | `python scripts/run_regime2.py --tasks snips,atis,sms_spam,ag_news,imdb,sentiment140,jigsaw,slurp --holdouts snips,atis,sms_spam,ag_news,imdb,slurp --steps 32000 --n_draws 10 --potion --resume --out results` | ≈4 h | `results/regime2.json` |
| transcripts | `python scripts/transcribe_slurp.py --sizes tiny.en,base.en,small.en --train_max 6000 --out asr` (add `--tar <path>` if `slurp_real.tar.gz` is already downloaded) | ≈3–4 h | `asr/whisper-*/{train,test}.jsonl` |
| Table 3 | `python scripts/run_regime3.py --tasks snips,atis,sms_spam,ag_news --transcripts asr/whisper-tiny.en,asr/whisper-base.en,asr/whisper-small.en --steps 32000 --potion --anysimlite --out results` and the same with `--holdout_slurp --out results/holdout_slurp` | ≈2.5 h | `results/regime3.json` |
| Table 4 (seen tasks) | for each ablation: `python scripts/run_regime1.py --tasks <8 tasks> --skip_anysimlite --no_baselines --cnm_steps 32000 <flags> --out results/abl_<name>` with flags `--rank 4`, `--rank 64`, `--embed_dim 32`, `--n_buckets 16384`, `--subword_ngram 0`, `--kd_weight 0`, `--kd_mode relational --kd_weight 0.5`, `--no_general`, `--no_cf_init`, `--no_static_path`; then `python scripts/collect_ablations.py results results/abl_*` | ≈40 min each | `results/abl_*/regime1.json` |
| Table 4 (few-shot) | `python scripts/run_regime2.py --tasks <8 tasks> --holdouts snips,ag_news --steps 6000 --n_draws 5 --no_anysimlite_shots <flags> --out results/abl_fs_<name>` for `--no_general`, `--no_cf_init`, `--no_static_path`, `--n_buckets 16384`, `--subword_ngram 0`, the combined earlier-version rows `--n_buckets 16384 --no_cf_init --no_static_path` and `--n_buckets 16384 --no_cf_init --no_static_path --no_general --subword_ngram 0` (+ one run without flags); then `python scripts/collect_fewshot_ablations.py results/abl_fs_*` | ≈17 min each | `results/abl_fs_*/regime2.json` |
| tables | `python scripts/make_tables.py --out results` | seconds | `results/tables/*.md`, `*.tex` |

## 3. What the numbers mean

* `a / b ± s` in a cell = macro-F1 / accuracy ± std over shot draws (accuracy only for single-metric tasks; AUC for Jigsaw).
* Table 1 "20-shot protos" = 20 exemplars per class as prototypes (the AnySimLite inference protocol);
  "full-train protos" = all training items as prototypes (upper reference).
* Table 2 columns: closed-form `whiten_pca` (main), `identity` (raw prototypes), `lda`, `whiten`, LR on the shots;
  references at the same 20 shots/class: TF-IDF+LR, AnySimLite trained on the shots only, potion-8M+LR, SetFit (optional).
* Table 3: accuracy on gold transcripts vs ASR transcripts, overall and per WER bin, for the shared encoder with and
  without the invariance loss, and for TF-IDF+LR / potion+LR / per-task AnySimLite trained on gold text.
* Footprints are int8 bytes: encoder parameters once + per task (d × r metric + C × r prototypes).

## 4. What differs from a fresh run

* The seen-task ablation table in the paper's appendix was run on an earlier configuration of the shared encoder
  (`--kd_mode relational --kd_weight 0.5 --n_buckets 16384 --subword_ngram 0 --no_general --no_cf_init --no_static_path`
  as the base, plus one ablation flag each); `reproduce_all.py --stages ablations` runs the same ablations on the
  final model instead, so its numbers will differ from that appendix table (and are the ones to prefer).
* The per-task AnySimLite models of Table 1 were trained with an earlier package version; the per-task model code
  is unchanged since, so a fresh run reproduces that column up to GPU nondeterminism.

## 5. Hardware and software

Colab T4 (16 GB), PyTorch ≥ 2.3, fp16 autocast for training with losses in fp32.  Seeds are fixed (`--seed 0`);
GPU nondeterminism gives ±0.3 points between repeated runs of the same command.  Teacher: `sentence-transformers/all-MiniLM-L6-v2`
(TF-IDF-SVD fallback when unavailable, used by the CPU smoke test only).
