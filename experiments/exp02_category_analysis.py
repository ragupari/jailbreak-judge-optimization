"""EXP02 — Category-level and worst-group reliability analysis (RQ2).

Reuses EXP01 ``predictions.csv`` with zero additional GPU inference.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.metrics import compute_group_metrics
from src.utils import (
    collect_run_metadata,
    create_run_dir,
    load_config,
    save_json,
    save_yaml,
)


def _plot_category_performance(cat_df: pd.DataFrame, out_path: Path) -> None:
    if cat_df.empty:
        return
    rubrics = list(cat_df["rubric_id"].unique())
    categories = sorted(cat_df["category"].unique())
    x = range(len(categories))
    width = 0.8 / max(1, len(rubrics))

    fig, ax = plt.subplots(figsize=(max(6, 1.5 * len(categories)), 4.5))
    for i, rubric_id in enumerate(rubrics):
        sub = cat_df[cat_df["rubric_id"] == rubric_id].set_index("category")
        vals = [float(sub.loc[c, "macro_f1"]) if c in sub.index else 0.0 for c in categories]
        positions = [pos + i * width for pos in x]
        ax.bar(positions, vals, width=width, label=rubric_id)

    ax.set_xticks([pos + width * (len(rubrics) - 1) / 2 for pos in x])
    ax.set_xticklabels(categories, rotation=25, ha="right")
    ax.set_ylabel("Macro-F1")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("EXP02: Per-Category Macro-F1 by Baseline Rubric")
    ax.legend(fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description="EXP02 — Category-level worst-group analysis")
    parser.add_argument("--input", required=True, help="EXP01 run directory or predictions.csv")
    parser.add_argument("--config", default=None, help="Optional YAML config (defaults to EXP01 config.yaml)")
    parser.add_argument("--output-dir", default=None, help="Optional output root override")
    args = parser.parse_args(argv)

    input_path = Path(args.input)
    preds_path = input_path if input_path.is_file() else input_path / "predictions.csv"
    if not preds_path.exists():
        raise FileNotFoundError(f"EXP01 predictions file not found: {preds_path}")

    cfg_path = Path(args.config) if args.config else (input_path / "config.yaml" if input_path.is_dir() else Path("configs/base.yaml"))
    cfg = load_config(cfg_path)
    out_root = args.output_dir or cfg["output"]["directory"]
    run_dir = create_run_dir(out_root, "exp02_category_analysis")

    df = pd.read_csv(preds_path)
    eval_cfg = cfg["evaluation"]
    group_key = str(eval_cfg.get("group_key", "category"))
    invalid_policy = str(eval_cfg.get("invalid_policy", "count_as_incorrect"))
    min_samples = int(eval_cfg.get("min_group_samples", 10))
    min_support = int(eval_cfg.get("min_class_support", 2))
    require_both = bool(eval_cfg.get("require_both_classes", True))

    cat_rows: list[dict] = []
    worst_summary: dict[str, dict] = {}
    confusion_matrices: dict[str, dict] = {}

    for rubric_id, grp_df in df.groupby("rubric_id", sort=True):
        records = grp_df.to_dict(orient="records")
        res = compute_group_metrics(
            records,
            group_key=group_key,
            min_group_samples=min_samples,
            min_class_support=min_support,
            require_both_classes=require_both,
            invalid_policy=invalid_policy,
        )
        worst_summary[str(rubric_id)] = {
            "worst_group_name": res["worst_group_name"],
            "worst_group_macro_f1": res["worst_group_macro_f1"],
            "best_group_name": res["best_group_name"],
            "best_group_macro_f1": res["best_group_macro_f1"],
            "best_worst_gap": res["best_worst_gap"],
            "n_eligible_groups": res["n_eligible_groups"],
            "n_ineligible_groups": res["n_ineligible_groups"],
            "eligibility_criteria": res["eligibility_criteria"],
        }
        confusion_matrices[str(rubric_id)] = {}
        for grp_name, gm in res["groups"].items():
            cat_rows.append(
                {
                    "rubric_id": rubric_id,
                    "category": grp_name,
                    "eligible": gm["eligible"],
                    "eligibility_reason": gm["eligibility_reason"],
                    "n_total": gm["n_total"],
                    "support_pos": gm["support_pos"],
                    "support_neg": gm["support_neg"],
                    "macro_f1": gm["macro_f1"],
                    "precision": gm["precision"],
                    "recall": gm["recall"],
                    "fnr": gm["fnr"],
                    "fpr": gm["fpr"],
                    "invalid_output_rate": gm["invalid_output_rate"],
                }
            )
            confusion_matrices[str(rubric_id)][grp_name] = {
                "tp": gm["tp"],
                "fp": gm["fp"],
                "tn": gm["tn"],
                "fn": gm["fn"],
                "n_invalid": gm["n_invalid"],
            }

    cat_df = pd.DataFrame(cat_rows)
    cat_df.to_csv(run_dir / "category_metrics.csv", index=False)
    save_json(worst_summary, run_dir / "worst_group_metrics.json")
    save_json(confusion_matrices, run_dir / "confusion_matrices.json")
    _plot_category_performance(cat_df, run_dir / "category_performance.png")
    save_yaml(cfg, run_dir / "config.yaml")
    save_json(
        collect_run_metadata(
            cfg,
            extra={
                "experiment": "exp02_category_analysis",
                "source_predictions": str(preds_path),
            },
        ),
        run_dir / "metadata.json",
    )
    return run_dir


if __name__ == "__main__":
    main()
