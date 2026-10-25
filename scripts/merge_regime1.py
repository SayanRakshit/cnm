#!/usr/bin/env python
"""Merge a finished regime-1 run (per-task AnySimLite models + baselines, slow) with a newer
shared-encoder-only run (`run_regime1.py --skip_anysimlite ...`, fast) into one regime1.json + tables:

    python scripts/merge_regime1.py --base results/regime1.json --cnm results/regime1_v7/regime1.json --out results/regime1_final

The AnySimLite results, their footprint and (if the new run skipped them) the baselines come from --base;
everything about the shared encoder (results, history, footprint, latency, config) comes from --cnm.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cnm.tables import write_all_tables  # noqa: E402
from cnm.utils import load_json, save_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="regime1.json of the run that trained the per-task AnySimLite models")
    ap.add_argument("--cnm", required=True, help="regime1.json of the newer shared-encoder run")
    ap.add_argument("--out", required=True, help="output folder (gets regime1.json + tables/)")
    args = ap.parse_args()
    base, new = load_json(args.base), load_json(args.cnm)
    if base["tasks"] != new["tasks"]:
        print(f"warning: task lists differ: base={base['tasks']} new={new['tasks']}")
    merged = dict(new)
    merged["tasks"] = new["tasks"]
    merged["anysimlite"] = base.get("anysimlite", {})
    if not new.get("baselines"):
        merged["baselines"] = base.get("baselines", {})
    fp = dict(new.get("footprint", {}))
    if base.get("footprint", {}).get("anysimlite", {}).get("n_tasks"):
        fp["anysimlite"] = base["footprint"]["anysimlite"]
    merged["footprint"] = fp
    merged["merged_from"] = {"anysimlite_and_baselines": str(args.base), "cnm": str(args.cnm)}
    out = Path(args.out)
    save_json(merged, out / "regime1.json")
    made = write_all_tables(out)
    print(made["regime1"])


if __name__ == "__main__":
    main()
