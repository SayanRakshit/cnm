"""Builds CNM_Colab.ipynb (run once; the notebook is also shipped pre-built)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"},
               "accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"}}
cells = []
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells.append(md("""# CNM — One Encoder, Many Nuances (Colab)

One shared vocabulary-free tiny encoder + a 1 KB low-rank metric per task; new tasks added in closed form from
20 shots/class; real-speech robustness on SLURP/Whisper.  Extension of **AnySimLite** (arXiv:2606.26452).

**Runtime → Change runtime type → T4 GPU.**  Cells 1–4 set things up (install, code, Drive, smoke test).  Cell 5 reproduces
every table of the paper in one go (≈18 h, restart-safe); the cells after it run the same stages one at a time.
`REPRODUCE.md` in the repository documents each command, its runtime and its output."""))

cells.append(code("""#@title 1. Install dependencies (≈2 min)
!nvidia-smi -L || echo "no GPU — training will be slow"
%pip install -q jiwer datasets sentence-transformers model2vec faster-whisper whisper-normalizer wordfreq
# optional (SetFit baseline, heavier):  %pip install -q setfit
import torch; print("torch", torch.__version__, "cuda", torch.cuda.is_available())"""))

cells.append(code("""#@title 2. Get the code (GitHub clone, a zip on Drive, or upload cnm_project.zip when prompted)
GIT_URL = ""        #@param {type:"string"}
ZIP_ON_DRIVE = ""   #@param {type:"string"}
import glob, os
from pathlib import Path
if GIT_URL:
    !rm -rf /content/cnm_unzipped && git clone -q "{GIT_URL}" /content/cnm_unzipped/cnm_project
else:
    if ZIP_ON_DRIVE:
        from google.colab import drive; drive.mount('/content/drive')
        zip_path = ZIP_ON_DRIVE
    else:
        zips = glob.glob('/content/cnm_*.zip')
        if not zips:
            from google.colab import files
            os.chdir('/content')
            up = files.upload()                       # choose cnm_project.zip
            zips = [f"/content/{f}" for f in up if f.endswith('.zip')]
        zip_path = max(zips, key=os.path.getmtime)    # newest upload wins
    print("using zip:", zip_path)
    !rm -rf /content/cnm_unzipped && mkdir -p /content/cnm_unzipped && unzip -q -o "{zip_path}" -d /content/cnm_unzipped
root = next(p.parent for p in Path('/content/cnm_unzipped').rglob('setup.py'))   # works whether or not the zip has a top folder
print("project root:", root)
%cd {root}
!ls"""))

cells.append(code("""#@title 3. (optional) Keep datasets / results / transcripts on Google Drive — run BEFORE the smoke test
USE_DRIVE = True  #@param {type:"boolean"}
DRIVE_BASE = "/content/drive/MyDrive/cnm_runs"  #@param {type:"string"}
import os, shutil
from pathlib import Path
NAMES = ['data_cache', 'results', 'asr']
if USE_DRIVE:
    from google.colab import drive; drive.mount('/content/drive')
    assert Path('/content/drive/MyDrive').is_dir(), "Drive is not mounted — not creating links"
    base = Path(DRIVE_BASE)
    for name in NAMES:
        (base / name).mkdir(parents=True, exist_ok=True)
        p = Path(name)
        if p.is_symlink() or p.is_file():
            p.unlink()
        elif p.is_dir():                        # a local folder exists already (e.g. the smoke test ran first)
            for child in p.iterdir():
                dest = base / name / child.name
                if dest.exists():               # Drive already has it -> the Drive copy wins, drop the local one
                    shutil.rmtree(child) if child.is_dir() else child.unlink()
                else:                           # not on Drive yet -> move it there
                    shutil.move(str(child), str(dest))
            shutil.rmtree(p)
        os.symlink(base / name, p)
    # tidy: an older version of this cell could nest a dataset cache inside itself (data_cache/atis/atis)
    for child in (base / 'data_cache').iterdir():
        nested = child / child.name
        if nested.is_dir() and (nested / 'meta.json').exists():
            shutil.rmtree(nested); print('removed duplicate', nested)
    !ls -la
else:
    for name in NAMES:                          # no dangling Drive links from an earlier session (they break saving)
        p = Path(name)
        if p.is_symlink() and not p.exists():
            p.unlink(); print('removed dangling link', name)"""))

cells.append(code("""#@title 4. Smoke test (every component, real GitHub-hosted datasets, asserts) + unit tests
!python scripts/run_smoke.py --real --steps 200
!python -m pytest -q tests/"""))

cells.append(code("""#@title 5. Reproduce every table (≈18 h on a T4; re-run the same cell after a disconnect — finished stages are skipped)
STAGES = "smoke,table1,table2,transcribe,table3,ablations,fs_ablations,tables"  #@param {type:"string"}
FAST = False  #@param {type:"boolean"}
!python scripts/reproduce_all.py --stages {STAGES} {"--fast" if FAST else ""} --out results"""))

cells.append(md("""---
## The same stages one at a time
### Regime 1 — full-data per-task protocol (Table 1)
Per-task AnySimLite reimplementation vs the shared CNM encoder (20 exemplars/class at inference, 5 draws),
TF-IDF / NB-SVM / potion baselines, footprint and latency.  ≈2–3 h on a T4 for all 8 datasets
(≈1 h per-task models, ≈1 h shared encoder at the equal-total-budget default, ≈20 min baselines;
lower `--max_train` or `--cnm_steps` to go faster).
If Jigsaw's Hugging Face mirrors are unavailable, put the Kaggle `train.csv` (+`test.csv`, `test_labels.csv`)
into `data_cache/_raw/jigsaw_raw/`; otherwise it is skipped with a warning."""))

cells.append(code("""# --steps = per-task AnySimLite budget (8 models); --cnm_steps = the shared encoder's budget (default --steps x number of tasks)
!python scripts/run_regime1.py --tasks snips,atis,sms_spam,ag_news,imdb,sentiment140,jigsaw,qqp --steps 8000 --cnm_steps 32000 --potion --out results"""))

cells.append(md("""### Regime 2 — leave-one-task-out, 20 shots/class, closed-form metric (Table 2)
Each held-out task retrains the shared encoder on the other tasks (≈40 min each at 32k steps on a T4; `--resume`
skips holdouts already finished in `<out>/regime2.partial.json`).  Add `--setfit` for the SetFit baseline (`pip install setfit`)."""))

cells.append(code("""!python scripts/run_regime2.py --tasks snips,atis,sms_spam,ag_news,imdb,sentiment140,jigsaw,slurp --holdouts snips,atis,sms_spam,ag_news,imdb,slurp --steps 32000 --n_draws 10 --potion --resume --out results"""))

cells.append(md("""### Regime 3 — real speech: SLURP audio → Whisper → accuracy vs WER (Table 3)
`transcribe_slurp.py` downloads `slurp_real.tar.gz` from Zenodo (~4 GB; pass `--tar <path>` to reuse a copy on Drive), extracts the
needed recordings and transcribes the test set (≈13k files) + 6k training recordings per Whisper size (≈45–90 min per size on a T4)."""))

cells.append(code("""!python scripts/transcribe_slurp.py --sizes tiny.en,base.en,small.en --train_max 6000 --out asr"""))

cells.append(code("""# --steps = the shared encoder's budget; --potion adds potion-8M+LR, --anysimlite the per-task AnySimLite model (6000 steps per dataset)
!python scripts/run_regime3.py --tasks snips,atis,sms_spam,ag_news --transcripts asr/whisper-tiny.en,asr/whisper-base.en,asr/whisper-small.en --steps 32000 --potion --anysimlite --out results
# robustness transfer to an unseen task (SLURP labels never used; invariance pairs unlabelled):
!python scripts/run_regime3.py --tasks snips,atis,sms_spam,ag_news --transcripts asr/whisper-tiny.en,asr/whisper-base.en,asr/whisper-small.en --steps 32000 --holdout_slurp --out results/holdout_slurp"""))

cells.append(md("""### Ablations (Table 4)
Write every extra run under `results/…` (`--out results/abl_rank4`) so it survives a runtime restart.
```
--subword_ngram 3          hashed char-3-grams per word (ASR robustness)
--rank 4 / 8 / 32          task-metric rank
--embed_dim 32 / 128       shared embedding size
--kd_weight 0              no distillation on task texts
--kd_mode relational       the weak cosine-matrix distillation (v1-v4 default) instead of feature-level
--no_general               no general-English corpus (v1-v5); --gkd_weight 1 / 4 to vary its weight
--no_cf_init               random word table instead of the closed-form (LSQR) init from teacher word vectors (v7)
--no_static_path           encoder without the potion-style mean-word-vector path (v6 design)
--n_buckets 16384          the 0.57 MB table (default 32768 ≈ 1.1 MB)
--subword_ngram 0          no char-3-grams per word (pre-v6 featurizer)
--teacher tfidf_svd        lexical teacher instead of MiniLM
```"""))

cells.append(code("""#@title Few-shot ablations (2 held-out tasks, 6000 steps; one run per switch) + table
BASE = "python scripts/run_regime2.py --tasks snips,atis,sms_spam,ag_news,imdb,sentiment140,jigsaw,slurp --holdouts snips,ag_news --steps 6000 --n_draws 5 --no_anysimlite_shots --potion"
for name, flags in [("full", ""), ("nogeneral", "--no_general"), ("noinit", "--no_cf_init"), ("nostatic", "--no_static_path"),
                    ("buckets16k", "--n_buckets 16384"), ("subword0", "--subword_ngram 0")]:
    !{BASE} {flags} --out results/abl_fs_{name}
!python scripts/collect_fewshot_ablations.py results/abl_fs_*"""))

cells.append(code("""#@title Seen-task ablations (shared encoder only, 32k steps; one run per switch) + table
BASE = "python scripts/run_regime1.py --tasks snips,atis,sms_spam,ag_news,imdb,sentiment140,jigsaw,qqp --skip_anysimlite --no_baselines --cnm_steps 32000"
for name, flags in [("rank4", "--rank 4"), ("rank64", "--rank 64"), ("d32", "--embed_dim 32"), ("buckets16k", "--n_buckets 16384"),
                    ("subword0", "--subword_ngram 0"), ("nokd", "--kd_weight 0"), ("kd_relational", "--kd_mode relational --kd_weight 0.5"),
                    ("nogeneral", "--no_general"), ("noinit", "--no_cf_init"), ("nostatic", "--no_static_path")]:
    !{BASE} {flags} --out results/abl_{name}"""))

cells.append(code("""#@title Ablation summary (main run + every abl_* folder)
!python scripts/collect_ablations.py results results/abl_*"""))

cells.append(code("""#@title Tables (Markdown + LaTeX in results/tables/)
!python scripts/make_tables.py --out results
from IPython.display import Markdown, display
from pathlib import Path
for p in sorted(Path('results/tables').glob('*.md')):
    display(Markdown(f"### {p.stem}\\n\\n" + p.read_text()))"""))

nb.cells = cells
nbf.validate(nb)
nbf.write(nb, "CNM_Colab.ipynb")
print("wrote CNM_Colab.ipynb with", len(cells), "cells")
