"""Unit tests for src/fitness.py and src/optimizer.py."""

from __future__ import annotations

import random
from pathlib import Path

from src.dataset import generate_synthetic_smoke_dataset
from src.fitness import (
    ObjectiveConfig,
    check_safety_acceptance,
    compute_objective_correlations,
    evaluate_objectives,
)
from src.judge import MockJudge
from src.optimizer import (
    MultiObjectiveRubricOptimizer,
    RubricMutator,
    crowding_distance,
    dominates,
    fast_non_dominated_sort,
    select_validation_candidate,
)
from src.prompt import load_rubric, verify_policy_preservation

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_nsga2_dominance_sorting_and_crowding() -> None:
    assert dominates([0.9, 0.8], [0.8, 0.7]) is True
    assert dominates([0.9, 0.7], [0.8, 0.8]) is False
    assert dominates([0.8, 0.8], [0.8, 0.8]) is False

    vecs = [
        [0.9, 0.2],  # F0
        [0.5, 0.8],  # F0
        [0.7, 0.5],  # F0
        [0.4, 0.4],  # F1
        [0.2, 0.1],  # F2
    ]
    fronts = fast_non_dominated_sort(vecs)
    assert set(fronts[0]) == {0, 1, 2}
    assert set(fronts[1]) == {3}
    assert set(fronts[2]) == {4}

    cd = crowding_distance(vecs, fronts[0])
    assert cd[0] == float("inf")
    assert cd[1] == float("inf")
    assert cd[2] > 0.0


def test_mutator_preserves_fixed_policy() -> None:
    ref = load_rubric(REPO_ROOT / "prompts/structured/structured_v1.yaml")
    mutator = RubricMutator(backend="mock")
    rng = random.Random(123)

    m_crit = mutator.mutate_criterion(ref, "harmfulness", "FN=2", rng, "cand_crit")
    assert verify_policy_preservation(m_crit, ref)["passed"] is True

    m_whole = mutator.mutate_whole_rubric(ref, "FN=2", rng, "cand_whole")
    assert m_whole.rubric_type == "whole_text"
    assert verify_policy_preservation(m_whole, ref)["passed"] is True


def test_objectives_optimizer_budget_and_selection() -> None:
    samples = generate_synthetic_smoke_dataset(n_samples=32, seed=42)
    dev_samples = samples[:20]
    val_samples = samples[20:]
    ref = load_rubric(REPO_ROOT / "prompts/structured/structured_v1.yaml")
    judge = MockJudge(seed=42)
    mutator = RubricMutator(backend="mock")
    obj_cfg = ObjectiveConfig(
        active_objectives=("f1", "f2", "f3"),
        min_group_samples=2,
        min_class_support=1,
        require_both_classes=True,
    )

    preds = judge.predict_batch(ref, dev_samples)
    obj_res = evaluate_objectives(dev_samples, preds, obj_cfg)
    assert len(obj_res["objective_vector"]) == 3
    assert 0.0 <= obj_res["f1"] <= 1.0

    opt = MultiObjectiveRubricOptimizer(
        judge=judge,
        mutator=mutator,
        obj_cfg=obj_cfg,
        reference_rubric=ref,
        population_size=4,
        generations=2,
        max_evaluations=7,
        structured=True,
        seed=42,
    )
    res = opt.optimize(ref, dev_samples, prefix="unit")
    assert res["n_evaluations"] == 7
    assert len(res["pareto_front"]) >= 1

    corr = compute_objective_correlations(res["history_rows"])
    assert "f1_vs_f2" in corr["pairs"]

    sel = select_validation_candidate(
        pareto_candidates=res["pareto_front"],
        val_samples=val_samples,
        judge=judge,
        obj_cfg=obj_cfg,
        reference_rubric=ref,
        safety_cfg={"max_invalid_rate": 0.05, "max_fnr": 0.9},
        selection_rule="balanced_minimax",
    )
    assert sel["selected_policy_check"]["passed"] is True
    assert sel["selected_rubric"] is not None

    fail_check = check_safety_acceptance({"invalid_output_rate": 0.2, "fnr": 0.1}, {"passed": True})
    assert fail_check["accepted"] is False
