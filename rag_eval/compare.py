"""
Side-by-side comparison of two run_eval.py result files.

Usage:
    uv run python rag_eval/compare.py rag_eval/results/baseline.json rag_eval/results/exp_003_hybrid.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

METRICS = ["accuracy", "precision", "recall", "mrr", "map"]
K_VALUES = [1, 3, 5]
SUITES = ["core", "summary"]


def _fmt(v: float) -> str:
    return f"{v:.4f}"


def _delta_fmt(d: float) -> str:
    sign = "+" if d > 0 else ""
    return f"{sign}{d:.4f}"


def _load(path: Path) -> dict:
    with path.open() as f:
        return json.load(f)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("experiment", type=Path)
    args = parser.parse_args()

    base = _load(args.baseline)
    exp = _load(args.experiment)

    base_label = base.get("label", "baseline")
    exp_label = exp.get("label", "experiment")

    print()
    print(f"  {base_label}: {args.baseline}")
    print(f"  {exp_label}: {args.experiment}")
    print()
    print(f"  queries_run base={base.get('queries_run')}  exp={exp.get('queries_run')}")
    print(f"  failures   base={base.get('failure_count')}  exp={exp.get('failure_count')}")
    print()

    header = f"{'metric':<14}{base_label:>14}{exp_label:>14}{'Δ':>14}"
    bar = "-" * len(header)

    for suite in SUITES:
        base_suite = base.get("metrics", {}).get(suite, {})
        exp_suite = exp.get("metrics", {}).get(suite, {})
        if not base_suite and not exp_suite:
            continue
        for k in K_VALUES:
            key = f"k={k}"
            base_m = base_suite.get(key)
            exp_m = exp_suite.get(key)
            if not base_m and not exp_m:
                continue
            base_n = base_m.get("n") if base_m else "-"
            exp_n = exp_m.get("n") if exp_m else "-"
            print(f"{suite} / {key}    n_base={base_n}  n_exp={exp_n}")
            print(bar)
            print(header)
            print(bar)
            for metric in METRICS:
                bv = base_m.get(metric) if base_m else None
                ev = exp_m.get(metric) if exp_m else None
                if bv is None and ev is None:
                    continue
                d = (ev - bv) if (bv is not None and ev is not None) else 0.0
                row = (
                    f"{metric:<14}"
                    f"{_fmt(bv) if bv is not None else '-':>14}"
                    f"{_fmt(ev) if ev is not None else '-':>14}"
                    f"{_delta_fmt(d) if (bv is not None and ev is not None) else '-':>14}"
                )
                print(row)
            print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
