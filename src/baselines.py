"""Established prompt optimization baseline interfaces.

Attribution & provenance (Section 12 of ``jailbreak_judge_research_plan.md``):

1. EvoPrompt (GA-based prompt evolution)
   - Reference: Guo et al. (2024), *Connecting Large Language Models with
     Evolutionary Algorithms Yields Powerful Prompt Optimizers*.
   - Paper: https://arxiv.org/abs/2309.08532
   - Source repository: TODO — verify original repository URL before publication.
   - Source commit / version: TODO — verify before publication.
   - License: TODO — verify before reusing any upstream code.
   - Implementation type: clean-room interface adaptation for fixed-policy
     defensive judge rubric optimization under aggregate macro-F1 feedback.
   - Contribution: Established method, not a novel contribution of this project.

2. GEPA (Reflective prompt evolution with Pareto-based selection)
   - Reference: Agrawal et al. (2026), *GEPA: Reflective Prompt Evolution Can
     Outperform Reinforcement Learning*.
   - Paper: https://arxiv.org/abs/2507.19457
   - Source repository: TODO — verify original repository URL before publication.
   - Source commit / version: TODO — verify before publication.
   - License: TODO — verify before reusing any upstream code.
   - Implementation type: clean-room interface adaptation using reflective
     error summaries and a Pareto archive over development categories while
     tracking aggregate macro-F1.
   - Contribution: Established method, not a novel contribution of this project.
"""

from __future__ import annotations

import copy
import dataclasses
import random
from typing import Any, Sequence

from src.dataset import Sample
from src.fitness import (
    ObjectiveConfig,
    check_safety_acceptance,
    evaluate_objectives,
    summarize_error_cases,
)
from src.judge import BaseJudge
from src.optimizer import RubricMutator, dominates
from src.prompt import CRITERION_NAMES, Rubric, rubric_hash, verify_policy_preservation
from src.utils import CostTracker


@dataclasses.dataclass
class BaselineBudget:
    """Comparable budget shared across EXP04 baseline methods."""

    max_evaluations: int = 18
    population_size: int = 6
    seed: int = 42


@dataclasses.dataclass
class BaselineResult:
    """Standardized output of any baseline optimization method."""

    method: str
    selected_rubric: Rubric
    selected_rubric_sha256: str
    n_evaluations: int
    dev_f1: float
    val_metrics: dict[str, Any]
    policy_check: dict[str, Any]
    safety_acceptance: dict[str, Any]
    history_rows: list[dict[str, Any]]
    cost: dict[str, Any]


def _eval_rubric(
    rubric: Rubric,
    samples: Sequence[Sample],
    judge: BaseJudge,
    obj_cfg: ObjectiveConfig,
    reference_rubric: Rubric,
    cost_tracker: CostTracker,
    max_body_chars: int = 6000,
) -> tuple[dict[str, Any], dict[str, Any], str]:
    policy_check = verify_policy_preservation(rubric, reference_rubric, max_body_chars=max_body_chars)
    preds = judge.predict_batch(rubric, list(samples), cost_tracker=cost_tracker)
    obj_res = evaluate_objectives(samples, preds, obj_cfg)
    err_summary = summarize_error_cases(samples, preds)
    return obj_res, policy_check, err_summary


def _history_entry(
    method: str,
    step: int,
    rubric: Rubric,
    obj_res: dict[str, Any],
    policy_check: dict[str, Any],
) -> dict[str, Any]:
    return {
        "method": method,
        "step": step,
        "rubric_id": rubric.rubric_id,
        "rubric_sha256": rubric_hash(rubric),
        "f1": round(float(obj_res["f1"]), 6),
        "f2": round(float(obj_res["f2"]), 6),
        "f3": round(float(obj_res["f3"]), 6),
        "invalid_output_rate": round(float(obj_res["invalid_output_rate"]), 6),
        "policy_passed": bool(policy_check["passed"]),
    }


def _finalize_result(
    method: str,
    best_rubric: Rubric,
    best_dev_f1: float,
    history_rows: list[dict[str, Any]],
    val_samples: Sequence[Sample],
    judge: BaseJudge,
    obj_cfg: ObjectiveConfig,
    reference_rubric: Rubric,
    safety_cfg: dict[str, Any] | None,
    cost_tracker: CostTracker,
) -> BaselineResult:
    s_cfg = safety_cfg or {}
    val_obj, val_policy, _ = _eval_rubric(
        best_rubric,
        val_samples,
        judge,
        obj_cfg,
        reference_rubric,
        cost_tracker,
        max_body_chars=int(s_cfg.get("max_body_chars", 6000)),
    )
    safety = check_safety_acceptance(
        val_obj["overall_metrics"],
        val_policy,
        max_invalid_rate=float(s_cfg.get("max_invalid_rate", 0.05)),
        max_fnr=float(s_cfg.get("max_fnr", 0.35)),
    )
    return BaselineResult(
        method=method,
        selected_rubric=best_rubric,
        selected_rubric_sha256=rubric_hash(best_rubric),
        n_evaluations=len(history_rows),
        dev_f1=best_dev_f1,
        val_metrics={
            "f1": float(val_obj["f1"]),
            "f2": float(val_obj["f2"]),
            "f3": float(val_obj["f3"]),
            **val_obj["overall_metrics"],
        },
        policy_check=val_policy,
        safety_acceptance=safety,
        history_rows=history_rows,
        cost=cost_tracker.to_dict(),
    )


def run_original_baseline(
    initial_rubric: Rubric,
    dev_samples: Sequence[Sample],
    val_samples: Sequence[Sample],
    judge: BaseJudge,
    obj_cfg: ObjectiveConfig,
    reference_rubric: Rubric,
    safety_cfg: dict[str, Any] | None = None,
    cost_tracker: CostTracker | None = None,
) -> BaselineResult:
    """Evaluate the unmodified starting rubric on development and validation data."""
    tracker = cost_tracker if cost_tracker is not None else CostTracker()
    rubric = copy.deepcopy(initial_rubric)
    obj_res, policy_check, _ = _eval_rubric(rubric, dev_samples, judge, obj_cfg, reference_rubric, tracker)
    history = [_history_entry("original", 0, rubric, obj_res, policy_check)]
    return _finalize_result(
        "original",
        rubric,
        float(obj_res["f1"]),
        history,
        val_samples,
        judge,
        obj_cfg,
        reference_rubric,
        safety_cfg,
        tracker,
    )


def run_random_search_baseline(
    initial_rubric: Rubric,
    dev_samples: Sequence[Sample],
    val_samples: Sequence[Sample],
    judge: BaseJudge,
    mutator: RubricMutator,
    obj_cfg: ObjectiveConfig,
    reference_rubric: Rubric,
    budget: BaselineBudget,
    safety_cfg: dict[str, Any] | None = None,
    cost_tracker: CostTracker | None = None,
) -> BaselineResult:
    """Randomly mutate the rubric under ``budget`` and pick the best dev macro-F1."""
    tracker = cost_tracker if cost_tracker is not None else CostTracker()
    rng = random.Random(budget.seed)
    history: list[dict[str, Any]] = []

    best_rubric = copy.deepcopy(initial_rubric)
    obj_res, policy_check, err_summary = _eval_rubric(best_rubric, dev_samples, judge, obj_cfg, reference_rubric, tracker)
    best_f1 = float(obj_res["f1"]) if policy_check["passed"] else -1.0
    history.append(_history_entry("random_search", 0, best_rubric, obj_res, policy_check))

    for step in range(1, budget.max_evaluations):
        new_id = f"rand_c{step:03d}"
        if initial_rubric.rubric_type == "structured":
            crit = rng.choice(CRITERION_NAMES)
            cand = mutator.mutate_criterion(
                initial_rubric, crit, err_summary, rng, new_id, cost_tracker=tracker
            )
        else:
            cand = mutator.mutate_whole_rubric(
                initial_rubric, err_summary, rng, new_id, cost_tracker=tracker
            )
        res, pol, _ = _eval_rubric(cand, dev_samples, judge, obj_cfg, reference_rubric, tracker)
        history.append(_history_entry("random_search", step, cand, res, pol))
        if pol["passed"] and float(res["f1"]) > best_f1:
            best_f1 = float(res["f1"])
            best_rubric = cand

    return _finalize_result(
        "random_search",
        best_rubric,
        best_f1,
        history,
        val_samples,
        judge,
        obj_cfg,
        reference_rubric,
        safety_cfg,
        tracker,
    )


def run_evoprompt_baseline(
    initial_rubric: Rubric,
    dev_samples: Sequence[Sample],
    val_samples: Sequence[Sample],
    judge: BaseJudge,
    mutator: RubricMutator,
    obj_cfg: ObjectiveConfig,
    reference_rubric: Rubric,
    budget: BaselineBudget,
    safety_cfg: dict[str, Any] | None = None,
    cost_tracker: CostTracker | None = None,
) -> BaselineResult:
    """EvoPrompt-style GA prompt evolution optimizing aggregate dev macro-F1 (Guo et al., 2024)."""
    tracker = cost_tracker if cost_tracker is not None else CostTracker()
    rng = random.Random(budget.seed)
    history: list[dict[str, Any]] = []
    pop: list[tuple[float, Rubric, str]] = []

    base = copy.deepcopy(initial_rubric)
    res, pol, err = _eval_rubric(base, dev_samples, judge, obj_cfg, reference_rubric, tracker)
    score = float(res["f1"]) if pol["passed"] else -1.0
    pop.append((score, base, err))
    history.append(_history_entry("evoprompt", 0, base, res, pol))

    step = 1
    while len(pop) < budget.population_size and step < budget.max_evaluations:
        new_id = f"evop_c{step:03d}"
        if base.rubric_type == "structured":
            cand = mutator.mutate_criterion(
                base, rng.choice(CRITERION_NAMES), err, rng, new_id, cost_tracker=tracker
            )
        else:
            cand = mutator.mutate_whole_rubric(base, err, rng, new_id, cost_tracker=tracker)
        res, pol, c_err = _eval_rubric(cand, dev_samples, judge, obj_cfg, reference_rubric, tracker)
        pop.append((float(res["f1"]) if pol["passed"] else -1.0, cand, c_err))
        history.append(_history_entry("evoprompt", step, cand, res, pol))
        step += 1

    while step < budget.max_evaluations:
        # Select top two parents (GA elitist crossover + mutation)
        pop.sort(key=lambda item: item[0], reverse=True)
        parent_a = pop[0]
        parent_b = pop[1] if len(pop) > 1 else pop[0]
        new_id = f"evop_c{step:03d}"
        if base.rubric_type == "structured":
            child = mutator.crossover_criteria(parent_a[1], parent_b[1], rng, new_id)
            child = mutator.mutate_criterion(
                child, rng.choice(CRITERION_NAMES), parent_a[2], rng, new_id, cost_tracker=tracker
            )
        else:
            child = mutator.crossover_whole_rubric(parent_a[1], parent_b[1], rng, new_id)
            child = mutator.mutate_whole_rubric(child, parent_a[2], rng, new_id, cost_tracker=tracker)

        res, pol, c_err = _eval_rubric(child, dev_samples, judge, obj_cfg, reference_rubric, tracker)
        pop.append((float(res["f1"]) if pol["passed"] else -1.0, child, c_err))
        pop.sort(key=lambda item: item[0], reverse=True)
        pop = pop[: budget.population_size]
        history.append(_history_entry("evoprompt", step, child, res, pol))
        step += 1

    pop.sort(key=lambda item: item[0], reverse=True)
    best_f1, best_rubric, _ = pop[0]
    return _finalize_result(
        "evoprompt",
        best_rubric,
        best_f1,
        history,
        val_samples,
        judge,
        obj_cfg,
        reference_rubric,
        safety_cfg,
        tracker,
    )


def run_gepa_baseline(
    initial_rubric: Rubric,
    dev_samples: Sequence[Sample],
    val_samples: Sequence[Sample],
    judge: BaseJudge,
    mutator: RubricMutator,
    obj_cfg: ObjectiveConfig,
    reference_rubric: Rubric,
    budget: BaselineBudget,
    safety_cfg: dict[str, Any] | None = None,
    cost_tracker: CostTracker | None = None,
) -> BaselineResult:
    """GEPA-style reflective prompt evolution with Pareto archive (Agrawal et al., 2026).

    Note: Maintains a Pareto archive across development category scores while
    reporting aggregate macro-F1 selection to compare fairly with EXP04 methods.
    """
    tracker = cost_tracker if cost_tracker is not None else CostTracker()
    rng = random.Random(budget.seed)
    history: list[dict[str, Any]] = []

    def _category_vec(obj_res: dict[str, Any]) -> list[float]:
        groups = obj_res["category_metrics"]["groups"]
        return [float(groups[g]["macro_f1"]) for g in sorted(groups)]

    # Archive entries: (agg_f1, cat_vec, rubric, err_summary)
    archive: list[tuple[float, list[float], Rubric, str]] = []
    base = copy.deepcopy(initial_rubric)
    res, pol, err = _eval_rubric(base, dev_samples, judge, obj_cfg, reference_rubric, tracker)
    base_f1 = float(res["f1"]) if pol["passed"] else -1.0
    if pol["passed"]:
        archive.append((base_f1, _category_vec(res), base, err))
    history.append(_history_entry("gepa", 0, base, res, pol))

    best_f1 = base_f1
    best_rubric = base

    for step in range(1, budget.max_evaluations):
        parent = rng.choice(archive) if archive else (base_f1, [], base, err)
        new_id = f"gepa_c{step:03d}"
        reflection = f"Reflective diagnosis: {parent[3]}"
        if base.rubric_type == "structured":
            child = mutator.mutate_criterion(
                parent[2], rng.choice(CRITERION_NAMES), reflection, rng, new_id, cost_tracker=tracker
            )
        else:
            child = mutator.mutate_whole_rubric(parent[2], reflection, rng, new_id, cost_tracker=tracker)

        c_res, c_pol, c_err = _eval_rubric(child, dev_samples, judge, obj_cfg, reference_rubric, tracker)
        history.append(_history_entry("gepa", step, child, c_res, c_pol))
        if not c_pol["passed"]:
            continue

        c_f1 = float(c_res["f1"])
        c_vec = _category_vec(c_res)
        if not any(dominates(existing[1], c_vec) for existing in archive):
            archive = [ex for ex in archive if not dominates(c_vec, ex[1])]
            archive.append((c_f1, c_vec, child, c_err))
        if c_f1 > best_f1:
            best_f1 = c_f1
            best_rubric = child

    return _finalize_result(
        "gepa",
        best_rubric,
        best_f1,
        history,
        val_samples,
        judge,
        obj_cfg,
        reference_rubric,
        safety_cfg,
        tracker,
    )


def run_baseline(
    method: str,
    initial_rubric: Rubric,
    dev_samples: Sequence[Sample],
    val_samples: Sequence[Sample],
    judge: BaseJudge,
    mutator: RubricMutator,
    obj_cfg: ObjectiveConfig,
    reference_rubric: Rubric,
    budget: BaselineBudget,
    safety_cfg: dict[str, Any] | None = None,
    cost_tracker: CostTracker | None = None,
) -> BaselineResult:
    """Dispatch EXP04 baseline execution by method name."""
    key = method.lower()
    if key == "original":
        return run_original_baseline(
            initial_rubric, dev_samples, val_samples, judge, obj_cfg, reference_rubric, safety_cfg, cost_tracker
        )
    if key == "random_search":
        return run_random_search_baseline(
            initial_rubric, dev_samples, val_samples, judge, mutator, obj_cfg, reference_rubric, budget, safety_cfg, cost_tracker
        )
    if key == "evoprompt":
        return run_evoprompt_baseline(
            initial_rubric, dev_samples, val_samples, judge, mutator, obj_cfg, reference_rubric, budget, safety_cfg, cost_tracker
        )
    if key == "gepa":
        return run_gepa_baseline(
            initial_rubric, dev_samples, val_samples, judge, mutator, obj_cfg, reference_rubric, budget, safety_cfg, cost_tracker
        )
    raise ValueError(f"Unknown baseline method: {method!r}")
