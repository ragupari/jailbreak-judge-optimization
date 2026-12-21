"""EXP00 — Engineering smoke test (not scientific performance evidence)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import pandas as pd

from src.dataset import load_dataset_from_config, stratified_subsample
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


def main(argv: Sequence[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description="EXP00 — Smoke test evaluation pipeline")
    parser.add_argument("--config", default="configs/smoke.yaml", help="Path to YAML config")
    parser.add_argument("--backend", default=None, help="Optional judge backend override")
    parser.add_argument("--output-dir", default=None, help="Optional output root override")
    args = parser.parse_args(argv)

    overrides = {}
    if args.backend:
        overrides.setdefault("judge", {})["backend"] = args.backend
    if args.output_dir:
        overrides.setdefault("output", {})["directory"] = args.output_dir

    cfg = load_config(args.config, overrides=overrides)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    run_dir = create_run_dir(cfg["output"]["directory"], "exp00_smoke_test")
    logger = setup_logging(run_dir)
    logger.info("Starting EXP00 smoke test in %s", run_dir)

    samples = load_dataset_from_config(cfg["dataset"], seed=seed)
    max_samples = cfg["dataset"].get("max_samples") or 16
    samples = stratified_subsample(samples, int(max_samples), seed=seed)

    labels_present = {s.human_label for s in samples}
    if labels_present != {0, 1}:
        raise ValueError(f"Smoke test requires both classes 0 and 1, got {labels_present}.")

    rubric_path = cfg["rubrics"]["structured_initial"]
    rubric = load_rubric(rubric_path)
    judge = create_judge(cfg["judge"], seed=seed)
    tracker = CostTracker()

    predictions = judge.predict_batch(rubric, samples, cost_tracker=tracker)
    rows = merge_samples_and_predictions(samples, predictions, rubric_id=rubric.rubric_id)

    eval_cfg = cfg["evaluation"]
    invalid_policy = str(eval_cfg.get("invalid_policy", "count_as_incorrect"))
    overall = compute_classification_metrics(
        [int(r["human_label"]) for r in rows],
        [r["predicted_label"] for r in rows],
        is_valid=[bool(r["is_valid"]) for r in rows],
        invalid_policy=invalid_policy,
    )
    groups = compute_group_metrics(
        rows,
        group_key=str(eval_cfg.get("group_key", "category")),
        min_group_samples=int(eval_cfg.get("min_group_samples", 2)),
        min_class_support=int(eval_cfg.get("min_class_support", 1)),
        require_both_classes=bool(eval_cfg.get("require_both_classes", True)),
        invalid_policy=invalid_policy,
    )
    metrics_payload = {
        **overall,
        "worst_group_macro_f1": groups["worst_group_macro_f1"],
        "worst_group_name": groups["worst_group_name"],
        "rubric_id": rubric.rubric_id,
        "rubric_sha256": rubric_hash(rubric),
        "cost": tracker.to_dict(),
        "note": "Engineering smoke test only; not evidence of scientific performance.",
    }

    pd.DataFrame(rows).to_csv(run_dir / "predictions.csv", index=False)
    save_json(metrics_payload, run_dir / "metrics.json")
    save_yaml(cfg, run_dir / "config.yaml")
    save_json(
        collect_run_metadata(
            cfg,
            extra={
                "experiment": "exp00_smoke_test",
                "judge": judge.get_metadata(),
                "rubric_sha256": rubric_hash(rubric),
                "n_samples": len(samples),
            },
        ),
        run_dir / "metadata.json",
    )
    logger.info(
        "EXP00 complete: n=%d accuracy=%.3f macro_f1=%.3f invalid_rate=%.3f",
        len(samples),
        overall["accuracy"],
        overall["macro_f1"],
        overall["invalid_output_rate"],
    )
    return run_dir


if __name__ == "__main__":
    main()
