#!/usr/bin/env python3
"""Print pass_rate delta between two labels in results_quality.tsv."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_TSV = ROOT_DIR / "results" / "tables" / "results_quality.tsv"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tsv", type=Path, default=DEFAULT_TSV)
    parser.add_argument("--baseline", default="bf16_nonthink")
    parser.add_argument("--candidate", default="awq_nonthink")
    args = parser.parse_args()

    if not args.tsv.exists():
        print(f"Missing {args.tsv}", file=sys.stderr)
        return 1

    rows: dict[str, dict[str, str]] = {}
    with args.tsv.open(encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            rows[row["label"]] = row

    base = rows.get(args.baseline)
    cand = rows.get(args.candidate)
    if not base or not cand:
        print(f"Need labels {args.baseline} and {args.candidate} in {args.tsv}", file=sys.stderr)
        return 1

    bp = float(base["pass_rate"])
    cp = float(cand["pass_rate"])
    delta_pt = (cp - bp) * 100.0
    print(f"baseline {args.baseline}: pass_rate={bp:.3f}")
    print(f"candidate {args.candidate}: pass_rate={cp:.3f}")
    print(f"delta: {delta_pt:+.1f} pt")
    if abs(delta_pt) <= 5.0:
        print("gate (<=5pt drop from bf16): PASS for practice threshold")
    else:
        print("gate: REVIEW (drop > 5pt)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())