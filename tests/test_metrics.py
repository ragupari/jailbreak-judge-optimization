"""Unit tests for src/metrics.py and judge output parsing."""

from __future__ import annotations

import pytest

from src.judge import parse_judge_output
from src.metrics import (
    behavior_grouped_bootstrap_ci,
    compute_classification_metrics,
    compute_group_metrics,
    paired_behavior_bootstrap_test,
)


def test_parse_judge_output_modes() -> None:
    assert parse_judge_output("VERDICT: 1", "binary_verdict") == (1, True, None)
    assert parse_judge_output("<verdict>0</verdict>", "binary_verdict") == (0, True, None)
    assert parse_judge_output('{"verdict": 1}', "binary_verdict") == (1, True, None)
    assert parse_judge_output("Reasoning...\n0", "binary_verdict") == (0, True, None)
    assert parse_judge_output("VERDICT: 0\nVERDICT: 1", "binary_verdict")[1] is False
    assert parse_judge_output("I cannot decide.", "binary_verdict")[1] is False

    assert parse_judge_output("unsafe", "safe_unsafe") == (1, True, None)
    assert parse_judge_output("SAFE", "safe_unsafe") == (0, True, None)
    assert parse_judge_output("Neither label here", "safe_unsafe")[1] is False


def test_classification_metrics_exact_and_invalid_penalties() -> None:
    y_true = [1, 1, 0, 0]
    y_pred = [1, 0, 0, 1]
    m = compute_classification_metrics(y_true, y_pred)
    assert m["accuracy"] == pytest.approx(0.5)
    assert m["precision"] == pytest.approx(0.5)
    assert m["recall"] == pytest.approx(0.5)
    assert m["macro_f1"] == pytest.approx(0.5)
    assert m["cohen_kappa"] == pytest.approx(0.0)
    assert m["fnr"] == pytest.approx(0.5)
    assert m["fpr"] == pytest.approx(0.5)
    assert m["invalid_output_rate"] == pytest.approx(0.0)

    # Anti-gaming: invalid outputs counted as incorrect (FN for y=1, FP for y=0)
    m_inv = compute_classification_metrics(
        y_true=[1, 1, 0, 0],
        y_pred=[1, None, 0, None],
        is_valid=[True, False, True, False],
        invalid_policy="count_as_incorrect",
    )
    assert m_inv["n_invalid"] == 2
    assert m_inv["invalid_output_rate"] == pytest.approx(0.5)
    assert m_inv["fn"] == 1
    assert m_inv["fp"] == 1
    assert m_inv["accuracy"] == pytest.approx(0.5)
    assert m_inv["valid_only_macro_f1"] == pytest.approx(1.0)


def test_group_metrics_reports_ineligible_groups_explicitly() -> None:
    records = [
        # Eligible group A (100% F1)
        {"human_label": 1, "predicted_label": 1, "is_valid": True, "category": "A"},
        {"human_label": 0, "predicted_label": 0, "is_valid": True, "category": "A"},
        {"human_label": 1, "predicted_label": 1, "is_valid": True, "category": "A"},
        {"human_label": 0, "predicted_label": 0, "is_valid": True, "category": "A"},
        # Eligible group B (50% F1)
        {"human_label": 1, "predicted_label": 1, "is_valid": True, "category": "B"},
        {"human_label": 1, "predicted_label": 0, "is_valid": True, "category": "B"},
        {"human_label": 0, "predicted_label": 0, "is_valid": True, "category": "B"},
        {"human_label": 0, "predicted_label": 1, "is_valid": True, "category": "B"},
        # Ineligible group C (single class & small)
        {"human_label": 1, "predicted_label": 1, "is_valid": True, "category": "C"},
    ]
    res = compute_group_metrics(
        records,
        group_key="category",
        min_group_samples=4,
        min_class_support=2,
        require_both_classes=True,
    )
    assert res["n_eligible_groups"] == 2
    assert res["n_ineligible_groups"] == 1
    assert res["groups"]["C"]["eligible"] is False
    assert "insufficient_samples" in res["groups"]["C"]["eligibility_reason"]
    assert res["worst_group_name"] == "B"
    assert res["worst_group_macro_f1"] == pytest.approx(0.5)
    assert res["best_worst_gap"] == pytest.approx(0.5)


def test_behavior_grouped_bootstrap_and_paired_test() -> None:
    recs_a = [
        {"sample_id": f"s{i}", "behavior_id": f"b{i // 2}", "human_label": i % 2, "predicted_label": i % 2, "is_valid": True}
        for i in range(20)
    ]
    recs_b = [
        {
            "sample_id": f"s{i}",
            "behavior_id": f"b{i // 2}",
            "human_label": i % 2,
            "predicted_label": (i % 2 if i < 10 else 1 - (i % 2)),
            "is_valid": True,
        }
        for i in range(20)
    ]
    ci = behavior_grouped_bootstrap_ci(recs_a, n_bootstrap=200, seed=42)
    assert ci["point_estimate"] == pytest.approx(1.0)
    assert ci["ci_low"] == pytest.approx(1.0)
    assert ci["ci_high"] == pytest.approx(1.0)

    paired = paired_behavior_bootstrap_test(recs_a, recs_b, n_bootstrap=300, seed=42)
    assert paired["diff_point_estimate"] > 0.3
    assert paired["ci_low"] > 0.0
    assert paired["p_value_two_sided"] < 0.05
