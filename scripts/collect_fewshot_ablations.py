#!/usr/bin/env python
"""One table over several regime-2 result folders (few-shot ablations):

    python scripts/collect_fewshot_ablations.py results/abl_fs_*

Rows = runs (labelled by the switches that differ from the default), columns = held-out tasks
(closed-form whiten_pca accuracy and LR-on-shots accuracy), plus the TF-IDF / potion references once.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cnm.tables import _fmt, _md  # noqa: E402
from cnm.utils import load_json  # noqa: E402


def label(c: dict, name: str) -> str:
    g, m, f, t = c.get("general", {}), c["model"], c["feat"], c["train"]
    bits = []
    if not g.get("enabled", True) or g.get("weight", 1) <= 0:
        bits.append("no general corpus")
    if not g.get("closed_form_init", True):
        bits.append("no closed-form init")
    if not m.get("static_path", True):
        bits.append("no static path")
    if f["n_buckets"] != 2 ** 15:
        bits.append(f"{f['n_buckets'] // 1024}k rows")
    if f["subword_ngram"] == 0:
        bits.append("no subword n-grams")
    if t.get("kd_weight", 0) == 0:
        bits.append("no task KD")
    if m["proj_rank"] != 16:
        bits.append(f"rank {m['proj_rank']}")
    if m["embed_dim"] != 64:
        bits.append(f"d={m['embed_dim']}")
    return f"{name}: " + (", ".join(bits) if bits else "full model")


def main():
    dirs = [d for d in sys.argv[1:] if "*" not in d] or sorted(str(p) for p in Path("results").glob("abl_fs_*"))
    runs = []
    for d in dirs:
        p = Path(d) / "regime2.json"
        if not p.exists():
            p = Path(d) / "regime2.partial.json"
        if not p.exists():
            print(f"skip {d}: no regime2 json")
            continue
        runs.append((Path(d).name, load_json(p)))
    if not runs:
        raise SystemExit("nothing to collect")
    tasks = sorted({t for _, r in runs for t in r["holdout"]})
    header = ["run"] + [f"{t} (closed-form / LR)" for t in tasks]
    rows = []
    for name, r in runs:
        cells = []
        for t in tasks:
            h = r["holdout"].get(t)
            if not h:
                cells.append("–")
                continue
            a = h.get("cnm_whiten_pca", {}).get("acc")
            b = h.get("cnm_lr", {}).get("acc")
            cells.append(f"{_fmt(a)} / {_fmt(b)}")
        rows.append([label(r["config"], name)] + cells)
    ref = []
    for t in tasks:
        h = next((r["holdout"][t] for _, r in runs if t in r["holdout"]), {})
        ref.append(f"TF-IDF {_fmt(h.get('tfidf_shots', {}).get('acc'))} / potion {_fmt(h.get('potion_shots', {}).get('acc'))}")
    rows.append(["references @ same shots"] + ref)
    print(_md(header, rows))


if __name__ == "__main__":
    main()
