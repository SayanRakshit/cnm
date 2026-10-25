#!/usr/bin/env python
"""Regenerate Markdown + LaTeX tables from results/*.json:  python scripts/make_tables.py --out results"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cnm.tables import write_all_tables  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    made = write_all_tables(args.out)
    for name, md in made.items():
        print(f"\n### {name}\n\n{md}\n")
    print(f"tables written to {Path(args.out) / 'tables'}")


if __name__ == "__main__":
    main()
