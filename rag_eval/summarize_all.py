"""
Print a unified comparison of N result files (one column per file).

Usage:
    uv run python rag_eval/summarize_all.py rag_eval/results/baseline.json \
        rag_eval/results/exp_003_rrf.json \
        rag_eval/results/exp_003_dbsf.json \
        rag_eval/results/exp_003_weighted_07.json \
        rag_eval/results/exp_003_weighted_085.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

METRICS = ["accuracy", "precision", "recall", "mrr", "map"]
K_VALUES = [1, 3, 5]
SUITES = ["core", "summary"]


def _fmt(v):
    if v is None:
        return "    -    "
    return f"{v:9.4f}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()

    runs = []
    for p in args.files:
        with p.open() as f:
            data = json.load(f)
        runs.append(
            {
                "label": data.get("label") or p.stem,
                "n": data.get("queries_run", {}),
                "metrics": data.get("metrics", {}),
                "fail": data.get("failure_count", 0),
            }
        )

    label_w = max(11, max(len(r["label"]) for r in runs))

    # Header
    header = f"{'metric':<10}" + "".join(f"  {r['label']:>{label_w}}" for r in runs)
    bar = "-" * len(header)
    n_line = f"{'queries':<10}" + "".join(
        f"  {(str(r['n'].get('core', '?'))+'/'+str(r['n'].get('summary', '?'))):>{label_w}}" for r in runs
    )
    fail_line = f"{'failed':<10}" + "".join(f"  {str(r['fail']):>{label_w}}" for r in runs)

    for suite in SUITES:
        for k in K_VALUES:
            key = f"k={k}"
            print()
            print(f"=== {suite} / {key} ===")
            print(n_line)
            print(fail_line)
            print(bar)
            print(header)
            print(bar)
            for metric in METRICS:
                row = f"{metric:<10}"
                vals = []
                for r in runs:
                    m = r["metrics"].get(suite, {}).get(key, {})
                    v = m.get(metric)
                    vals.append(v)
                # Highlight the best across runs (max)
                numeric = [v for v in vals if isinstance(v, (int, float))]
                best = max(numeric) if numeric else None
                for v in vals:
                    cell = _fmt(v)
                    marker = " *" if (v == best and v is not None) else "  "
                    row += f" {marker}{cell:>{label_w - 2}}"
                print(row)
    return 0


if __name__ == "__main__":
    sys.exit(main())
