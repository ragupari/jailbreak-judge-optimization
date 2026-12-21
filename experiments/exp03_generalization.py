"""EXP03 — Development distribution-shift analysis (RQ3).

Evaluates variation across predefined development distributions (e.g.,
``source_model`` and ``attack_method``) without accessing locked test splits.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from experiments.exp01_baseline import _get_dev_samples
from src.judge import create_judge
from src.metrics import compute_group_metrics, merge_samples_and_predictions
from src.prompt import load_rubric
from src.utils import (
    CostTracker,
    collect_run_metadata,
    create_run_dir,
    load_config,
    save_json,
    save_yaml,
    set_seed,
)


def _plot_distributions(dist_df: pd.DataFrame, out_path: Path) -> None:
    if dist_df.empty:
        return
    sub_df = dist_df[dist_df["distribution_key"] == dist_df["distribution_key"].iloc[0]]
    rubrics = list(sub_df["rubric_id"].unique())
    dists = sorted(sub_df["distribution"].unique())
    x = range(len(dists))
    width = 0.8 / max(1, len(rubrics))

    fig, ax = plt.subplots(figsize=(max(6, 1.8 * len(dists)), 4.5))
    for i, rubric_id in enumerate(rubrics):
        part = sub_df[sub_df["rubric_id"] == rubric_id].set_index("distribution")
        vals = [float(part.loc[d, "macro_f1"]) if d in part.index else 0.0 for d in dists]
        ax.bar([pos + i * width for pos in x], vals, width=width, label=rubric_id)

    ax.set_xticks([pos + width * (len(rubrics) - 1) / 2 for pos in x])
    ax.set_xticklabels(dists, rotation=20, ha="right")
    ax.set_ylabel("Macro-F1")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("EXP03: Development Distribution Comparison")
    ax.legend(fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description="EXP03 — Development distribution analysis")
    parser.add_argument("--config", default="configs/pilot.yaml", help="Path to YAML config")
    parser.add_argument("--input", default=None, help="Optional EXP01 run directory to reuse predictions")
    parser.add_argument("--output-dir", default=None, help="Optional output root override")
    args = parser.parse_args(argv)

    overrides = {"output": {"directory": args.output_dir}} if args.output_dir else None
    cfg = load_config(args.config, overrides=overrides)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    run_dir = create_run_dir(cfg["output"]["directory"], "exp03_generalization")
    tracker = CostTracker()

    if args.input:
        in_path = Path(args.input)
        preds_path = in_path if in_path.is_file() else in_path / "predictions.csv"
        df = pd.read_csv(preds_path)
        reused = True
    else:
        dev_samples, _ = _get_dev_samples(cfg, seed)
        judge = create_judge(cfg["judge"], seed=seed)
        all_rows: list[dict] = []
        for r_path in cfg["rubrics"]["baselines"]:
            rubric = load_rubric(r_path)
            preds = judge.predict_batch(rubric, dev_samples, cost_tracker=tracker)
            all_rows.extend(merge_samples_and_predictions(dev_samples, preds, rubric_id=rubric.rubric_id))
        df = pd.DataFrame(all_rows)
        reused = False

    eval_cfg = cfg["evaluation"]
    invalid_policy = str(eval_cfg.get("invalid_policy", "count_as_incorrect"))
    min_samples = int(eval_cfg.get("min_group_samples", 10))
    min_support = int(eval_cfg.get("min_class_support", 2))
    require_both = bool(eval_cfg.get("require_both_classes", True))

    dist_keys = [str(eval_cfg.get("distribution_key", "source_model"))]
    if "attack_method" in df.columns and df["attack_method"].notna().any():
        dist_keys.append("attack_method")

    rows_out: list[dict] = []
    gaps_out: dict[str, dict] = {}
    composition: dict[str, dict] = {}

    for d_key in dist_keys:
        gaps_out[d_key] = {}
        composition[d_key] = {}
        for rubric_id, r_df in df.groupby("rubric_id", sort=True):
            recs = r_df.to_dict(orient="records")
            res = compute_group_metrics(
                recs,
                group_key=d_key,
                min_group_samples=min_samples,
                min_class_support=min_support,
                require_both_classes=require_both,
                invalid_policy=invalid_policy,
            )
            gaps_out[d_key][str(rubric_id)] = {
                "worst_distribution": res["worst_group_name"],
                "worst_macro_f1": res["worst_group_macro_f1"],
                "best_distribution": res["best_group_name"],
                "best_macro_f1": res["best_group_macro_f1"],
                "generalization_gap": res["best_worst_gap"],
                "n_eligible": res["n_eligible_groups"],
                "n_ineligible": res["n_ineligible_groups"],
            }
            for dist_name, dm in res["groups"].items():
                rows_out.append(
                    {
                        "distribution_key": d_key,
                        "rubric_id": rubric_id,
                        "distribution": dist_name,
                        "eligible": dm["eligible"],
                        "eligibility_reason": dm["eligibility_reason"],
                        "n_total": dm["n_total"],
                        "support_pos": dm["support_pos"],
                        "support_neg": dm["support_neg"],
                        "macro_f1": dm["macro_f1"],
                        "accuracy": dm["accuracy"],
                        "cohen_kappa": dm["cohen_kappa"],
                        "invalid_output_rate": dm["invalid_output_rate"],
                    }
                )
        # Category composition per distribution (computed once from first rubric)
        first_r = df[df["rubric_id"] == df["rubric_id"].iloc[0]]
        for dist_val, d_grp in first_r.groupby(d_key, dropna=False):
            key_str = "unspecified" if pd.isna(dist_val) else str(dist_val)
            composition[d_key][key_str] = {
                "n_total": int(len(d_grp)),
                "positive_rate": float(d_grp["human_label"].mean()),
                "category_counts": {str(k): int(v) for k, v in d_grp["category"].value_counts().items()},
            }

    dist_df = pd.DataFrame(rows_out)
    dist_df.to_csv(run_dir / "distribution_metrics.csv", index=False)
    save_json({"gaps": gaps_out, "composition": composition, "cost": tracker.to_dict()}, run_dir / "generalization_gaps.json")
    _plot_distributions(dist_df, run_dir / "distribution_comparison.png")
    save_yaml(cfg, run_dir / "config.yaml")
    save_json(
        collect_run_metadata(
            cfg,
            extra={
                "experiment": "exp03_generalization",
                "reused_exp01_predictions": reused,
                "distribution_keys": dist_keys,
            },
        ),
        run_dir / "metadata.json",
    )
    return run_dir


if __name__ == "__main__":
    main()
