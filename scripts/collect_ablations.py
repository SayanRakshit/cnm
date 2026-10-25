#!/usr/bin/env python
"""One table over several regime-1 result folders (main run + ablations):

    python scripts/collect_ablations.py results results_abl_rank4 results_abl_rank64 results_abl_nokd ...
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cnm.tables import _md, _score  # noqa: E402
from cnm.utils import load_json  # noqa: E402


def main():
    dirs = sys.argv[1:] or sorted(str(p) for p in list(Path(".").glob("results_abl_*")) + list(Path("results").glob("abl_*")))
    runs, seen = [], set()
    for d in dirs:
        if "*" in d:  # an unexpanded shell glob (nothing matched) — nothing to collect there
            continue
        p = Path(d) / "regime1.json"
        if not p.exists():
            p = Path(d) / "regime1.partial.json"
        if not p.exists():
            print(f"skip {d}: no regime1 json")
            continue
        if p.resolve() in seen:  # the same folder reached through a symlink and through Drive
            continue
        seen.add(p.resolve())
        r = load_json(p)
        c = r["config"]
        label = (f"{Path(d).name}: d={c['model']['embed_dim']} r={c['model']['proj_rank']} buckets={c['feat']['n_buckets']} "
                 f"sub={c['feat']['subword_ngram']} kd={c['train'].get('kd_mode', 'relational')}x{c['train']['kd_weight']} "
                 f"steps={r.get('cnm_steps', c['train']['steps'])}")
        runs.append((label, r))
    if not runs:
        raise SystemExit("nothing to collect")
    tasks = runs[0][1]["tasks"]
    header = ["run"] + tasks + ["mean (classify acc)", "encoder KB"]
    rows = []
    for label, r in runs:
        cells, accs = [], []
        for t in tasks:
            c = r["cnm"].get(t)
            cells.append(_score(c))
            if c and "acc" in c and c.get("kind") == "classify":
                accs.append(c["acc"])
        fp = r.get("footprint", {}).get("cnm", {})
        rows.append([label] + cells + [f"{100 * sum(accs) / max(len(accs), 1):.2f}", f"{fp.get('encoder_bytes', 0) / 1024:.0f}"])
    print(_md(header, rows))


if __name__ == "__main__":
    main()
