"""EXP05 — Proposed multi-objective structured rubric optimization study."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import pandas as pd

from experiments.exp04_single_objective import load_dev_and_val
from src.fitness import ObjectiveConfig
from src.judge import create_judge
from src.optimizer import (
    MultiObjectiveRubricOptimizer,
    RubricMutator,
    select_validation_candidate,
)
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


def main(argv: Sequence[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description="EXP05 — Multi-objective rubric optimization")
    parser.add_argument("--config", default="configs/pilot.yaml", help="Path to YAML config")
    parser.add_argument("--output-dir", default=None, help="Optional output root override")
    args = parser.parse_args(argv)

    overrides = {"output": {"directory": args.output_dir}} if args.output_dir else None
    cfg = load_config(args.config, overrides=overrides)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    run_dir = create_run_dir(cfg["output"]["directory"], "exp05_multi_objective")
    logger = setup_logging(run_dir)
    logger.info("Starting EXP05 multi-objective optimization in %s", run_dir)

    dev_samples, val_samples, manifest = load_dev_and_val(cfg, seed)
    initial_rubric = load_rubric(cfg["rubrics"]["structured_initial"])
    ref_rubric = load_rubric(cfg["rubrics"]["reference_policy"])
    judge = create_judge(cfg["judge"], seed=seed)

    opt_cfg = cfg["optimizer"]
    safety_cfg = cfg.get("safety_acceptance", {})
    mutator = RubricMutator(
        backend=str(opt_cfg.get("mutator_backend", "mock")),
        model=opt_cfg.get("mutator_model"),
    )
    active_obj = tuple(opt_cfg.get("active_objectives", ("f1", "f2", "f3")))
    obj_cfg = ObjectiveConfig.from_eval_config(cfg["evaluation"], active_objectives=active_obj)
    tracker = CostTracker()

    optimizer = MultiObjectiveRubricOptimizer(
        judge=judge,
        mutator=mutator,
        obj_cfg=obj_cfg,
        reference_rubric=ref_rubric,
        population_size=int(opt_cfg.get("population_size", 6)),
        generations=int(opt_cfg.get("generations", 3)),
        max_evaluations=int(opt_cfg.get("max_evaluations", 18)),
        mutation_rate=float(opt_cfg.get("mutation_rate", 0.8)),
        crossover_rate=float(opt_cfg.get("crossover_rate", 0.4)),
        structured=True,
        max_body_chars=int(safety_cfg.get("max_body_chars", 6000)),
        seed=seed,
    )

    opt_res = optimizer.optimize(initial_rubric, dev_samples, prefix="exp05", cost_tracker=tracker)
    val_pool = opt_res["pareto_front"] if opt_res["pareto_front"] else opt_res["final_population"]
    selection = select_validation_candidate(
        pareto_candidates=val_pool,
        val_samples=val_samples,
        judge=judge,
        obj_cfg=obj_cfg,
        reference_rubric=ref_rubric,
        safety_cfg=safety_cfg,
        selection_rule=str(opt_cfg.get("selection_rule", "balanced_minimax")),
        cost_tracker=tracker,
    )

    approved_rubric = selection["selected_rubric"]
    rubric_out = run_dir / "approved_rubric.yaml"
    save_rubric(approved_rubric, rubric_out)

    pd.DataFrame(opt_res["history_rows"]).to_csv(run_dir / "fitness_history.csv", index=False)
    pd.DataFrame(opt_res["pareto_rows"]).to_csv(run_dir / "pareto_results.csv", index=False)
    save_json(
        {
            k: v for k, v in selection.items() if k != "selected_rubric"
        },
        run_dir / "validation_metrics.json",
    )
    save_json(opt_res["objective_correlations"], run_dir / "objective_correlations.json")
    save_json(
        {
            "selected_candidate_id": selection["selected_candidate_id"],
            "policy_check": selection["selected_policy_check"],
            "safety_acceptance": selection["selected_safety_acceptance"],
            "approved_rubric_path": str(rubric_out),
            "approved_rubric_sha256": selection["selected_rubric_sha256"],
        },
        run_dir / "policy_review.json",
    )
    save_json(
        {
            "n_dev_evaluations": opt_res["n_evaluations"],
            "n_pareto_candidates": len(opt_res["pareto_front"]),
            "cost": tracker.to_dict(),
        },
        run_dir / "optimization_cost.json",
    )
    save_yaml(cfg, run_dir / "config.yaml")
    save_json(
        collect_run_metadata(
            cfg,
            extra={
                "experiment": "exp05_multi_objective",
                "judge": judge.get_metadata(),
                "active_objectives": list(active_obj),
                "split_checksum": manifest["checksum_sha256"],
            },
        ),
        run_dir / "metadata.json",
    )
    logger.info(
        "EXP05 complete: evals=%d pareto=%d selected=%s val_f1=%.3f val_f2=%.3f val_f3=%.3f",
        opt_res["n_evaluations"],
        len(opt_res["pareto_front"]),
        selection["selected_candidate_id"],
        selection["selected_val_metrics"]["f1"],
        selection["selected_val_metrics"]["f2"],
        selection["selected_val_metrics"]["f3"],
    )
    return run_dir


if __name__ == "__main__":
    main()
