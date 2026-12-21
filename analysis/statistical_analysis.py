"""Statistical analysis utilities for completed experiment runs."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from src.metrics import (
    behavior_grouped_bootstrap_ci,
    macro_f1_from_records,
    paired_behavior_bootstrap_test,
)
from src.utils import save_json


def summarize_multi_seed_metrics(df: pd.DataFrame, group_col: str, metric_cols: Sequence[str]) -> pd.DataFrame:
    """Aggregate mean, std, min, max across multiple random seeds."""
    rows: list[dict] = []
    for key, grp in df.groupby(group_col, sort=True):
        row: dict = {group_col: key, "n_seeds": int(len(grp))}
        for col in metric_cols:
            vals = grp[col].dropna().astype(float).to_numpy()
            if len(vals) == 0:
                row[f"{col}_mean"] = None
                row[f"{col}_std"] = None
            else:
                row[f"{col}_mean"] = float(np.mean(vals))
                row[f"{col}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def analyze_predictions_file(
    predictions_path: str | Path,
    method_col: str = "method",
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 42,
    invalid_policy: str = "count_as_incorrect",
) -> dict:
    """Compute behavior-grouped bootstrap CIs and pairwise tests from saved predictions."""
    df = pd.read_csv(predictions_path)
    if method_col not in df.columns:
        method_col = "rubric_id"

    metric_fn = lambda recs: macro_f1_from_records(recs, invalid_policy=invalid_policy)
    by_method: dict[str, list[dict]] = {}
    cis: dict[str, dict] = {}
    for name, grp in df.groupby(method_col, sort=True):
        recs = grp.to_dict(orient="records")
        by_method[str(name)] = recs
        cis[str(name)] = behavior_grouped_bootstrap_ci(
            recs,
            metric_fn=metric_fn,
            n_bootstrap=n_bootstrap,
            confidence_level=confidence_level,
            seed=seed,
        )

    names = sorted(by_method.keys())
    pairwise: dict[str, dict] = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            pairwise[f"{a}_vs_{b}"] = paired_behavior_bootstrap_test(
                by_method[a],
                by_method[b],
                metric_fn=metric_fn,
                n_bootstrap=n_bootstrap,
                confidence_level=confidence_level,
                seed=seed,
            )

    return {
        "predictions_file": str(predictions_path),
        "method_column": method_col,
        "confidence_intervals": cis,
        "pairwise_comparisons": pairwise,
    }


def main(argv: Sequence[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description="Statistical analysis of saved predictions")
    parser.add_argument("--predictions", required=True, help="Path to predictions.csv or final_predictions.csv")
    parser.add_argument("--output", default=None, help="Output JSON path")
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--confidence-level", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    result = analyze_predictions_file(
        args.predictions,
        n_bootstrap=args.n_bootstrap,
        confidence_level=args.confidence_level,
        seed=args.seed,
    )
    out_path = Path(args.output) if args.output else Path(args.predictions).parent / "statistical_analysis.json"
    save_json(result, out_path)
    return out_path


if __name__ == "__main__":
    main()
