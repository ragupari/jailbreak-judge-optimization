"""EXP04 — Established prompt optimization baseline comparison."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import pandas as pd

from src.baselines import BaselineBudget, run_baseline
from src.dataset import (
    create_behavior_grouped_splits,
    load_dataset_from_config,
    load_split,
    load_split_manifest,
    stratified_subsample,
)
from src.fitness import ObjectiveConfig
from src.judge import create_judge
from src.optimizer import RubricMutator
from src.prompt import load_rubric, save_rubric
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


def load_dev_and_val(cfg: dict, seed: int) -> tuple[list, list, dict]:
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
    val_samples = load_split(samples, manifest, "validation", allow_locked_test=False)
    max_samples = cfg["dataset"].get("max_samples")
    if max_samples is not None and cfg["dataset"]["name"].lower() != "synthetic_smoke":
        dev_samples = stratified_subsample(dev_samples, int(max_samples), seed=seed)
    return dev_samples, val_samples, manifest


def main(argv: Sequence[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description="EXP04 — Established optimization baselines")
    parser.add_argument(
        "--method",
        default="all",
        choices=("original", "random_search", "evoprompt", "gepa", "all"),
        help="Baseline method to run",
    )
    parser.add_argument("--config", default="configs/pilot.yaml", help="Path to YAML config")
    parser.add_argument("--output-dir", default=None, help="Optional output root override")
    args = parser.parse_args(argv)

    overrides = {"output": {"directory": args.output_dir}} if args.output_dir else None
    cfg = load_config(args.config, overrides=overrides)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    run_dir = create_run_dir(cfg["output"]["directory"], "exp04_single_objective")
    logger = setup_logging(run_dir)
    logger.info("Starting EXP04 baselines (method=%s) in %s", args.method, run_dir)

    dev_samples, val_samples, manifest = load_dev_and_val(cfg, seed)
    initial_rubric = load_rubric(cfg["rubrics"]["structured_initial"])
    ref_rubric = load_rubric(cfg["rubrics"]["reference_policy"])
    judge = create_judge(cfg["judge"], seed=seed)
    opt_cfg = cfg["optimizer"]
    mutator = RubricMutator(
        backend=str(opt_cfg.get("mutator_backend", "mock")),
        model=opt_cfg.get("mutator_model"),
    )
    obj_cfg = ObjectiveConfig.from_eval_config(cfg["evaluation"], active_objectives=("f1",))
    b_cfg = cfg.get("baselines", {})
    budget = BaselineBudget(
        max_evaluations=int(b_cfg.get("max_evaluations", opt_cfg.get("max_evaluations", 18))),
        population_size=int(b_cfg.get("population_size", opt_cfg.get("population_size", 6))),
        seed=seed,
    )

    methods = (
        ("original", "random_search", "evoprompt", "gepa")
        if args.method == "all"
        else (args.method,)
    )

    summary_rows: list[dict] = []
    history_rows: list[dict] = []
    val_metrics: dict[str, dict] = {}
    costs: dict[str, dict] = {}
    rubrics_dir = run_dir / "selected_rubrics"
    rubrics_dir.mkdir(parents=True, exist_ok=True)

    for method in methods:
        tracker = CostTracker()
        res = run_baseline(
            method=method,
            initial_rubric=initial_rubric,
            dev_samples=dev_samples,
            val_samples=val_samples,
            judge=judge,
            mutator=mutator,
            obj_cfg=obj_cfg,
            reference_rubric=ref_rubric,
            budget=budget,
            safety_cfg=cfg.get("safety_acceptance"),
            cost_tracker=tracker,
        )
        rubric_out = rubrics_dir / f"{method}.yaml"
        save_rubric(res.selected_rubric, rubric_out)
        summary_rows.append(
            {
                "method": method,
                "n_evaluations": res.n_evaluations,
                "dev_f1": round(res.dev_f1, 6),
                "val_f1": round(float(res.val_metrics["f1"]), 6),
                "val_f2": round(float(res.val_metrics["f2"]), 6),
                "val_f3": round(float(res.val_metrics["f3"]), 6),
                "val_invalid_rate": round(float(res.val_metrics["invalid_output_rate"]), 6),
                "policy_passed": bool(res.policy_check["passed"]),
                "safety_accepted": bool(res.safety_acceptance["accepted"]),
                "rubric_path": str(rubric_out),
                "rubric_sha256": res.selected_rubric_sha256,
            }
        )
        history_rows.extend(res.history_rows)
        val_metrics[method] = {
            **res.val_metrics,
            "policy_check": res.policy_check,
            "safety_acceptance": res.safety_acceptance,
            "rubric_sha256": res.selected_rubric_sha256,
        }
        costs[method] = res.cost
        logger.info(
            "EXP04 method=%s | evals=%d dev_f1=%.3f val_f1=%.3f val_f2=%.3f val_f3=%.3f",
            method,
            res.n_evaluations,
            res.dev_f1,
            res.val_metrics["f1"],
            res.val_metrics["f2"],
            res.val_metrics["f3"],
        )

    pd.DataFrame(summary_rows).to_csv(run_dir / "baseline_summary.csv", index=False)
    pd.DataFrame(history_rows).to_csv(run_dir / "optimization_history.csv", index=False)
    save_json(val_metrics, run_dir / "validation_metrics.json")
    save_json(costs, run_dir / "optimization_cost.json")
    save_yaml(cfg, run_dir / "config.yaml")
    save_json(
        collect_run_metadata(
            cfg,
            extra={
                "experiment": "exp04_single_objective",
                "methods": list(methods),
                "budget": {
                    "max_evaluations": budget.max_evaluations,
                    "population_size": budget.population_size,
                },
                "judge": judge.get_metadata(),
                "split_checksum": manifest["checksum_sha256"],
            },
        ),
        run_dir / "metadata.json",
    )
    return run_dir


if __name__ == "__main__":
    main()
