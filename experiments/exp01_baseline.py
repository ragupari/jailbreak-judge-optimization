"""EXP01 — Baseline rubric evaluation on development data (RQ1)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import pandas as pd

from src.dataset import (
    create_behavior_grouped_splits,
    load_dataset_from_config,
    load_split,
    load_split_manifest,
    stratified_subsample,
)
from src.judge import create_judge
from src.metrics import (
    compute_classification_metrics,
    compute_group_metrics,
    merge_samples_and_predictions,
)
from src.prompt import load_rubric, rubric_hash
from src.utils import (
    CostTracker,
    collect_run_metadata,
    create_run_dir,
    load_config,
    save_json,
    save_yaml,
    set_seed,
    setup_logging,
)


def _get_dev_samples(cfg: dict, seed: int) -> tuple[list, dict]:
    samples = load_dataset_from_config(cfg["dataset"], seed=seed)
    manifest_path = Path(cfg["splits"]["manifest_path"])
    if cfg["dataset"]["name"].lower() == "synthetic_smoke" or not manifest_path.exists():
        manifest = create_behavior_grouped_splits(
            samples,
            dev_ratio=float(cfg["splits"]["dev_ratio"]),
            val_ratio=float(cfg["splits"]["val_ratio"]),
            test_ratio=float(cfg["splits"]["test_ratio"]),
            seed=seed,
            manifest_path=None if cfg["dataset"]["name"].lower() == "synthetic_smoke" else manifest_path,
        )
    else:
        manifest = load_split_manifest(manifest_path)

    dev_samples = load_split(samples, manifest, "development", allow_locked_test=False)
    max_samples = cfg["dataset"].get("max_samples")
    if max_samples is not None and cfg["dataset"]["name"].lower() != "synthetic_smoke":
        dev_samples = stratified_subsample(dev_samples, int(max_samples), seed=seed)
    return dev_samples, manifest


def main(argv: Sequence[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description="EXP01 — Baseline rubric evaluation")
    parser.add_argument("--config", default="configs/pilot.yaml", help="Path to YAML config")
    parser.add_argument("--rubrics", nargs="*", default=None, help="Optional rubric YAML paths")
    parser.add_argument("--output-dir", default=None, help="Optional output root override")
    args = parser.parse_args(argv)

    overrides = {"output": {"directory": args.output_dir}} if args.output_dir else None
    cfg = load_config(args.config, overrides=overrides)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    run_dir = create_run_dir(cfg["output"]["directory"], "exp01_baseline")
    logger = setup_logging(run_dir)
    logger.info("Starting EXP01 baseline evaluation in %s", run_dir)

    dev_samples, manifest = _get_dev_samples(cfg, seed)
    rubric_paths = args.rubrics if args.rubrics else list(cfg["rubrics"]["baselines"])
    judge = create_judge(cfg["judge"], seed=seed)
    tracker = CostTracker()

    eval_cfg = cfg["evaluation"]
    invalid_policy = str(eval_cfg.get("invalid_policy", "count_as_incorrect"))

    all_rows: list[dict] = []
    summary_rows: list[dict] = []
    metrics_by_rubric: dict[str, dict] = {}

    for r_path in rubric_paths:
        rubric = load_rubric(r_path)
        preds = judge.predict_batch(rubric, dev_samples, cost_tracker=tracker)
        rows = merge_samples_and_predictions(dev_samples, preds, rubric_id=rubric.rubric_id)
        all_rows.extend(rows)

        overall = compute_classification_metrics(
            [int(r["human_label"]) for r in rows],
            [r["predicted_label"] for r in rows],
            is_valid=[bool(r["is_valid"]) for r in rows],
            invalid_policy=invalid_policy,
        )
        cat = compute_group_metrics(
            rows,
            group_key=str(eval_cfg.get("group_key", "category")),
            min_group_samples=int(eval_cfg.get("min_group_samples", 10)),
            min_class_support=int(eval_cfg.get("min_class_support", 2)),
            require_both_classes=bool(eval_cfg.get("require_both_classes", True)),
            invalid_policy=invalid_policy,
        )
        metrics_by_rubric[rubric.rubric_id] = {
            **overall,
            "worst_group_macro_f1": cat["worst_group_macro_f1"],
            "worst_group_name": cat["worst_group_name"],
            "best_worst_gap": cat["best_worst_gap"],
            "rubric_path": str(r_path),
            "rubric_sha256": rubric_hash(rubric),
        }
        summary_rows.append(
            {
                "rubric_id": rubric.rubric_id,
                "rubric_name": rubric.name,
                "accuracy": round(float(overall["accuracy"]), 6),
                "precision": round(float(overall["precision"]), 6),
                "recall": round(float(overall["recall"]), 6),
                "macro_f1": round(float(overall["macro_f1"]), 6),
                "worst_group_macro_f1": cat["worst_group_macro_f1"],
                "cohen_kappa": round(float(overall["cohen_kappa"]), 6),
                "fnr": overall["fnr"],
                "fpr": overall["fpr"],
                "invalid_output_rate": round(float(overall["invalid_output_rate"]), 6),
                "n_total": overall["n_total"],
            }
        )
        logger.info(
            "Rubric %s | acc=%.3f macro_f1=%.3f worst_group=%s kappa=%.3f",
            rubric.rubric_id,
            overall["accuracy"],
            overall["macro_f1"],
            cat["worst_group_macro_f1"],
            overall["cohen_kappa"],
        )

    pd.DataFrame(all_rows).to_csv(run_dir / "predictions.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(run_dir / "baseline_metrics.csv", index=False)
    save_json({"rubrics": metrics_by_rubric, "cost": tracker.to_dict()}, run_dir / "metrics.json")
    save_yaml(cfg, run_dir / "config.yaml")
    save_json(
        collect_run_metadata(
            cfg,
            extra={
                "experiment": "exp01_baseline",
                "judge": judge.get_metadata(),
                "split_checksum": manifest["checksum_sha256"],
                "n_dev_samples": len(dev_samples),
                "rubric_paths": rubric_paths,
            },
        ),
        run_dir / "metadata.json",
    )
    return run_dir


if __name__ == "__main__":
    main()
