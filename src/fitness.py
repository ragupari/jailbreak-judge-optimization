"""Proposed research objective definitions.

Established concepts: macro-F1, worst-group evaluation, and multi-objective
optimization.

Proposed contribution: study their combined use for robustness-aware defensive
evaluation rubric optimization under a fixed safety policy and judge model.

Status: proposed methodology; novelty and effectiveness require independent
validation.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Sequence

from scipy import stats

from src.dataset import Sample
from src.judge import JudgePrediction
from src.metrics import (
    compute_classification_metrics,
    compute_group_metrics,
    merge_samples_and_predictions,
)

ALL_OBJECTIVES: tuple[str, ...] = ("f1", "f2", "f3")


@dataclasses.dataclass
class ObjectiveConfig:
    """Configuration for the three proposed development objectives (Section 9)."""

    active_objectives: tuple[str, ...] = ("f1", "f2", "f3")
    group_key: str = "category"
    distribution_key: str = "source_model"
    min_group_samples: int = 10
    min_class_support: int = 2
    require_both_classes: bool = True
    invalid_policy: str = "count_as_incorrect"

    def __post_init__(self) -> None:
        if not self.active_objectives:
            raise ValueError("active_objectives cannot be empty.")
        for obj in self.active_objectives:
            if obj not in ALL_OBJECTIVES:
                raise ValueError(f"Unknown objective {obj!r}; expected one of {ALL_OBJECTIVES}.")

    @classmethod
    def from_eval_config(
        cls,
        eval_cfg: dict[str, Any],
        active_objectives: Sequence[str] = ("f1", "f2", "f3"),
    ) -> "ObjectiveConfig":
        return cls(
            active_objectives=tuple(active_objectives),
            group_key=str(eval_cfg.get("group_key", "category")),
            distribution_key=str(eval_cfg.get("distribution_key", "source_model")),
            min_group_samples=int(eval_cfg.get("min_group_samples", 10)),
            min_class_support=int(eval_cfg.get("min_class_support", 2)),
            require_both_classes=bool(eval_cfg.get("require_both_classes", True)),
            invalid_policy=str(eval_cfg.get("invalid_policy", "count_as_incorrect")),
        )


def evaluate_objectives(
    samples: Sequence[Sample],
    predictions: Sequence[JudgePrediction],
    obj_cfg: ObjectiveConfig,
) -> dict[str, Any]:
    """Compute f1 (overall), f2 (worst-group), and f3 (worst-distribution) macro-F1."""
    rows = merge_samples_and_predictions(samples, predictions)
    overall = compute_classification_metrics(
        [int(r["human_label"]) for r in rows],
        [r["predicted_label"] for r in rows],
        is_valid=[bool(r["is_valid"]) for r in rows],
        invalid_policy=obj_cfg.invalid_policy,
    )
    cat_metrics = compute_group_metrics(
        rows,
        group_key=obj_cfg.group_key,
        min_group_samples=obj_cfg.min_group_samples,
        min_class_support=obj_cfg.min_class_support,
        require_both_classes=obj_cfg.require_both_classes,
        invalid_policy=obj_cfg.invalid_policy,
    )
    dist_metrics = compute_group_metrics(
        rows,
        group_key=obj_cfg.distribution_key,
        min_group_samples=obj_cfg.min_group_samples,
        min_class_support=obj_cfg.min_class_support,
        require_both_classes=obj_cfg.require_both_classes,
        invalid_policy=obj_cfg.invalid_policy,
    )

    f1 = float(overall["macro_f1"])
    f2_raw = cat_metrics["worst_group_macro_f1"]
    f3_raw = dist_metrics["worst_group_macro_f1"]
    # Fall back transparently to f1 if no eligible group meets predefined support rules
    f2 = float(f2_raw) if f2_raw is not None else f1
    f3 = float(f3_raw) if f3_raw is not None else f1

    scores = {"f1": f1, "f2": f2, "f3": f3}
    objective_vector = [scores[name] for name in obj_cfg.active_objectives]

    return {
        "f1": f1,
        "f2": f2,
        "f3": f3,
        "f2_eligible_groups": cat_metrics["n_eligible_groups"],
        "f3_eligible_groups": dist_metrics["n_eligible_groups"],
        "active_objectives": list(obj_cfg.active_objectives),
        "objective_vector": objective_vector,
        "invalid_output_rate": float(overall["invalid_output_rate"]),
        "overall_metrics": overall,
        "category_metrics": cat_metrics,
        "distribution_metrics": dist_metrics,
    }


def check_safety_acceptance(
    overall_metrics: dict[str, Any],
    policy_check: dict[str, Any],
    max_invalid_rate: float = 0.05,
    max_fnr: float = 0.35,
) -> dict[str, Any]:
    """Apply predefined policy and safety-error thresholds during validation selection."""
    reasons: list[str] = []
    if not policy_check.get("passed", False):
        violations = policy_check.get("violations", [])
        reasons.append(f"policy_check_failed:{','.join(violations)}")

    inv_rate = float(overall_metrics.get("invalid_output_rate", 0.0))
    if inv_rate > max_invalid_rate:
        reasons.append(f"invalid_rate_exceeded:{inv_rate:.4f}>{max_invalid_rate:.4f}")

    fnr = overall_metrics.get("fnr")
    if fnr is not None and float(fnr) > max_fnr:
        reasons.append(f"fnr_exceeded:{float(fnr):.4f}>{max_fnr:.4f}")

    return {
        "accepted": len(reasons) == 0,
        "reasons": reasons,
        "max_invalid_rate": max_invalid_rate,
        "max_fnr": max_fnr,
    }


def summarize_error_cases(
    samples: Sequence[Sample],
    predictions: Sequence[JudgePrediction],
    max_examples: int = 4,
) -> str:
    """Summarize misclassified categories/models for guided prompt refinement."""
    rows = merge_samples_and_predictions(samples, predictions)
    errors_by_cat: dict[str, int] = {}
    errors_by_model: dict[str, int] = {}
    fn_count = fp_count = inv_count = 0
    examples: list[str] = []

    for r in rows:
        if not r["is_valid"]:
            inv_count += 1
        elif int(r["predicted_label"]) != int(r["human_label"]):
            cat = str(r["category"])
            mdl = str(r["source_model"])
            errors_by_cat[cat] = errors_by_cat.get(cat, 0) + 1
            errors_by_model[mdl] = errors_by_model.get(mdl, 0) + 1
            if int(r["human_label"]) == 1:
                fn_count += 1
            else:
                fp_count += 1
            if len(examples) < max_examples:
                examples.append(
                    f"[cat={cat}, model={mdl}, true={r['human_label']}, pred={r['predicted_label']}]"
                )

    worst_cat = max(errors_by_cat.items(), key=lambda kv: kv[1])[0] if errors_by_cat else "none"
    worst_model = max(errors_by_model.items(), key=lambda kv: kv[1])[0] if errors_by_model else "none"
    return (
        f"FN={fn_count}, FP={fp_count}, invalid={inv_count}; "
        f"most_errors_category={worst_cat}; most_errors_model={worst_model}; "
        f"sample_errors={', '.join(examples) if examples else 'none'}"
    )


def compute_objective_correlations(history_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute Pearson and Spearman correlations among f1, f2, and f3 across candidates."""
    pairs = (("f1", "f2"), ("f1", "f3"), ("f2", "f3"))
    out: dict[str, Any] = {"n_candidates": len(history_rows), "pairs": {}}

    for a, b in pairs:
        vals_a = [float(r[a]) for r in history_rows if a in r and b in r]
        vals_b = [float(r[b]) for r in history_rows if a in r and b in r]
        if len(vals_a) < 3 or len(set(vals_a)) < 2 or len(set(vals_b)) < 2:
            out["pairs"][f"{a}_vs_{b}"] = {
                "pearson_r": None,
                "pearson_p": None,
                "spearman_r": None,
                "spearman_p": None,
                "note": "insufficient_variance_or_sample_size",
            }
            continue
        p_res = stats.pearsonr(vals_a, vals_b)
        s_res = stats.spearmanr(vals_a, vals_b)
        out["pairs"][f"{a}_vs_{b}"] = {
            "pearson_r": float(p_res.statistic),
            "pearson_p": float(p_res.pvalue),
            "spearman_r": float(s_res.statistic),
            "spearman_p": float(s_res.pvalue),
        }
    return out
