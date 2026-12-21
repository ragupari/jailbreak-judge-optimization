"""EXP06 — Controlled ablation study over variants A-F (Section 10)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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

# Exact Section 10 ablation matrix
ABLATION_VARIANTS: tuple[dict, ...] = (
    {
        "variant": "A_aggregate_whole",
        "label": "A: Aggregate-only comparison",
        "objectives": ("f1",),
        "structured": False,
        "selection_rule": "f1_only",
    },
    {
        "variant": "B_criterion_only",
        "label": "B: Criterion-level only",
        "objectives": ("f1",),
        "structured": True,
        "selection_rule": "f1_only",
    },
    {
        "variant": "C_worst_group",
        "label": "C: Worst-group aware",
        "objectives": ("f1", "f2"),
        "structured": True,
        "selection_rule": "balanced_minimax",
    },
    {
        "variant": "D_distribution",
        "label": "D: Distribution aware",
        "objectives": ("f1", "f3"),
        "structured": True,
        "selection_rule": "balanced_minimax",
    },
    {
        "variant": "E_whole_mo",
        "label": "E: Whole-rubric multi-objective",
        "objectives": ("f1", "f2", "f3"),
        "structured": False,
        "selection_rule": "balanced_minimax",
    },
    {
        "variant": "F_proposed_full",
        "label": "F: Proposed full method",
        "objectives": ("f1", "f2", "f3"),
        "structured": True,
        "selection_rule": "balanced_minimax",
    },
)


def _plot_ablation(df: pd.DataFrame, out_path: Path) -> None:
    if df.empty:
        return
    labels = list(df["variant"])
    x = range(len(labels))
    width = 0.25
    fig, ax = plt.subplots(figsize=(max(8, 1.6 * len(labels)), 4.8))
    ax.bar([p - width for p in x], df["val_f1"], width=width, label="Overall Macro-F1 (f1)")
    ax.bar(x, df["val_f2"], width=width, label="Worst-Group Macro-F1 (f2)")
    ax.bar([p + width for p in x], df["val_f3"], width=width, label="Worst-Dist Macro-F1 (f3)")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Validation Macro-F1")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("EXP06: Ablation Comparison (Variants A-F)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description="EXP06 — Controlled ablation study (A-F)")
    parser.add_argument("--config", default="configs/full.yaml", help="Path to YAML config")
    parser.add_argument("--output-dir", default=None, help="Optional output root override")
    args = parser.parse_args(argv)

    overrides = {"output": {"directory": args.output_dir}} if args.output_dir else None
    cfg = load_config(args.config, overrides=overrides)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    run_dir = create_run_dir(cfg["output"]["directory"], "exp06_ablation")
    logger = setup_logging(run_dir)
    logger.info("Starting EXP06 ablation study in %s", run_dir)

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

    rubrics_dir = run_dir / "selected_rubrics"
    rubrics_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    costs: dict[str, dict] = {}

    for spec in ABLATION_VARIANTS:
        v_name = spec["variant"]
        tracker = CostTracker()
        obj_cfg = ObjectiveConfig.from_eval_config(cfg["evaluation"], active_objectives=spec["objectives"])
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
            structured=bool(spec["structured"]),
            max_body_chars=int(safety_cfg.get("max_body_chars", 6000)),
            seed=seed,
        )
        res = optimizer.optimize(initial_rubric, dev_samples, prefix=v_name, cost_tracker=tracker)
        pool = res["pareto_front"] if res["pareto_front"] else res["final_population"]
        sel = select_validation_candidate(
            pareto_candidates=pool,
            val_samples=val_samples,
            judge=judge,
            obj_cfg=obj_cfg,
            reference_rubric=ref_rubric,
            safety_cfg=safety_cfg,
            selection_rule=str(spec["selection_rule"]),
            cost_tracker=tracker,
        )
        r_out = rubrics_dir / f"{v_name}.yaml"
        save_rubric(sel["selected_rubric"], r_out)
        val_m = sel["selected_val_metrics"]
        rows.append(
            {
                "variant": v_name,
                "label": spec["label"],
                "objectives": "+".join(spec["objectives"]),
                "structured_criteria": bool(spec["structured"]),
                "n_evaluations": res["n_evaluations"],
                "n_pareto": len(res["pareto_front"]),
                "val_f1": round(float(val_m["f1"]), 6),
                "val_f2": round(float(val_m["f2"]), 6),
                "val_f3": round(float(val_m["f3"]), 6),
                "val_invalid_rate": round(float(val_m["invalid_output_rate"]), 6),
                "policy_passed": bool(sel["selected_policy_check"]["passed"]),
                "safety_accepted": bool(sel["selected_safety_acceptance"]["accepted"]),
                "rubric_path": str(r_out),
                "rubric_sha256": sel["selected_rubric_sha256"],
            }
        )
        costs[v_name] = tracker.to_dict()
        logger.info(
            "EXP06 %s | evals=%d val_f1=%.3f val_f2=%.3f val_f3=%.3f",
            v_name,
            res["n_evaluations"],
            val_m["f1"],
            val_m["f2"],
            val_m["f3"],
        )

    ab_df = pd.DataFrame(rows)
    ab_df.to_csv(run_dir / "ablation_metrics.csv", index=False)
    save_json(costs, run_dir / "ablation_cost.json")
    _plot_ablation(ab_df, run_dir / "ablation_comparison.png")
    save_yaml(cfg, run_dir / "config.yaml")
    save_json(
        collect_run_metadata(
            cfg,
            extra={
                "experiment": "exp06_ablation",
                "judge": judge.get_metadata(),
                "split_checksum": manifest["checksum_sha256"],
            },
        ),
        run_dir / "metadata.json",
    )
    return run_dir


if __name__ == "__main__":
    main()
