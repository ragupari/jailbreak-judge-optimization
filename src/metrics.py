"""Classification metrics, subgroup analysis, and behavior-grouped bootstrap CIs.

Pure NumPy/SciPy implementation (no GPU or scikit-learn runtime dependency).
Follows Section 9 of ``jailbreak_judge_research_plan.md``:
- Never silently discards invalid judge predictions.
- Under ``invalid_policy='count_as_incorrect'`` (default), invalid predictions
  are counted as FN when human_label==1 and FP when human_label==0.
- Explicitly reports group eligibility and reasons for ineligible groups.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable, Sequence

import numpy as np


def _safe_div(num: float, den: float, default: float = 0.0) -> float:
    return float(num / den) if den != 0 else default


def _f1_from_counts(tp: int, fp: int, fn: int) -> float:
    denom = 2 * tp + fp + fn
    return _safe_div(2 * tp, denom, 0.0)


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int | None],
    is_valid: Sequence[bool] | None = None,
    invalid_policy: str = "count_as_incorrect",
) -> dict[str, Any]:
    """Compute binary classification metrics with explicit invalid-output handling."""
    n_total = len(y_true)
    if n_total != len(y_pred):
        raise ValueError("y_true and y_pred must have equal length.")
    if is_valid is None:
        validity = [p in (0, 1) and not isinstance(p, bool) for p in y_pred]
    else:
        if len(is_valid) != n_total:
            raise ValueError("is_valid must match length of y_true.")
        validity = [bool(v) and (p in (0, 1) and not isinstance(p, bool)) for v, p in zip(is_valid, y_pred)]

    if invalid_policy not in ("count_as_incorrect", "valid_only"):
        raise ValueError(f"Unsupported invalid_policy: {invalid_policy!r}")

    tp = fp = tn = fn = 0
    v_tp = v_fp = v_tn = v_fn = 0
    n_invalid = 0

    for yt, yp, valid in zip(y_true, y_pred, validity):
        yt_i = int(yt)
        if yt_i not in (0, 1):
            raise ValueError(f"Non-binary ground-truth label: {yt!r}")
        if not valid:
            n_invalid += 1
            if invalid_policy == "count_as_incorrect":
                if yt_i == 1:
                    fn += 1
                else:
                    fp += 1
            continue

        yp_i = int(yp)  # type: ignore[arg-type]
        if yt_i == 1 and yp_i == 1:
            tp += 1
            v_tp += 1
        elif yt_i == 0 and yp_i == 1:
            fp += 1
            v_fp += 1
        elif yt_i == 0 and yp_i == 0:
            tn += 1
            v_tn += 1
        else:
            fn += 1
            v_fn += 1

    n_valid = n_total - n_invalid
    eval_n = tp + fp + tn + fn

    accuracy = _safe_div(tp + tn, eval_n, 0.0)
    precision = _safe_div(tp, tp + fp, 0.0)
    recall = _safe_div(tp, tp + fn, 0.0)
    f1_pos = _f1_from_counts(tp, fp, fn)
    f1_neg = _f1_from_counts(tn, fn, fp)
    macro_f1 = 0.5 * (f1_pos + f1_neg)

    # Cohen's kappa
    if eval_n > 0:
        p_o = (tp + tn) / eval_n
        p_true_1 = (tp + fn) / eval_n
        p_pred_1 = (tp + fp) / eval_n
        p_true_0 = (tn + fp) / eval_n
        p_pred_0 = (tn + fn) / eval_n
        p_e = p_true_1 * p_pred_1 + p_true_0 * p_pred_0
        if abs(1.0 - p_e) < 1e-12:
            cohen_kappa = 1.0 if abs(p_o - 1.0) < 1e-12 else 0.0
        else:
            cohen_kappa = float((p_o - p_e) / (1.0 - p_e))
    else:
        cohen_kappa = 0.0

    support_pos = sum(1 for y in y_true if int(y) == 1)
    support_neg = n_total - support_pos

    fnr: float | None = float(fn / (fn + tp)) if (fn + tp) > 0 else None
    fpr: float | None = float(fp / (fp + tn)) if (fp + tn) > 0 else None

    v_f1_pos = _f1_from_counts(v_tp, v_fp, v_fn)
    v_f1_neg = _f1_from_counts(v_tn, v_fn, v_fp)
    valid_only_macro_f1 = 0.5 * (v_f1_pos + v_f1_neg) if n_valid > 0 else 0.0

    return {
        "n_total": n_total,
        "n_valid": n_valid,
        "n_invalid": n_invalid,
        "invalid_output_rate": _safe_div(n_invalid, n_total, 0.0),
        "invalid_policy": invalid_policy,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_pos": f1_pos,
        "f1_neg": f1_neg,
        "macro_f1": macro_f1,
        "valid_only_macro_f1": valid_only_macro_f1,
        "cohen_kappa": cohen_kappa,
        "fnr": fnr,
        "fpr": fpr,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "support_pos": support_pos,
        "support_neg": support_neg,
    }


def compute_group_metrics(
    records: Sequence[dict[str, Any]],
    group_key: str = "category",
    min_group_samples: int = 10,
    min_class_support: int = 2,
    require_both_classes: bool = True,
    invalid_policy: str = "count_as_incorrect",
) -> dict[str, Any]:
    """Compute per-group metrics, explicit eligibility flags, and worst-group summary."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        val = rec.get(group_key)
        grp_name = "unspecified" if val is None or str(val).strip() == "" else str(val)
        grouped[grp_name].append(rec)

    groups_out: dict[str, dict[str, Any]] = {}
    eligible_scores: list[tuple[str, float]] = []

    for grp_name in sorted(grouped):
        grp_recs = grouped[grp_name]
        y_true = [int(r["human_label"]) for r in grp_recs]
        y_pred = [r.get("predicted_label") for r in grp_recs]
        is_valid = [bool(r.get("is_valid", False)) for r in grp_recs]
        m = compute_classification_metrics(
            y_true,
            y_pred,
            is_valid=is_valid,
            invalid_policy=invalid_policy,
        )

        reasons: list[str] = []
        if m["n_total"] < min_group_samples:
            reasons.append(f"insufficient_samples:{m['n_total']}<{min_group_samples}")
        if require_both_classes and (m["support_pos"] == 0 or m["support_neg"] == 0):
            reasons.append("missing_class_label")
        elif m["support_pos"] < min_class_support or m["support_neg"] < min_class_support:
            reasons.append(
                f"insufficient_class_support:pos={m['support_pos']},neg={m['support_neg']}<{min_class_support}"
            )
        if not reasons and (m["support_pos"] < min_class_support or m["support_neg"] < min_class_support):
            reasons.append(
                f"insufficient_class_support:pos={m['support_pos']},neg={m['support_neg']}<{min_class_support}"
            )

        eligible = len(reasons) == 0
        m["group"] = grp_name
        m["eligible"] = eligible
        m["eligibility_reason"] = ";".join(reasons) if reasons else None
        groups_out[grp_name] = m
        if eligible:
            eligible_scores.append((grp_name, float(m["macro_f1"])))

    if eligible_scores:
        worst_name, worst_score = min(eligible_scores, key=lambda kv: (kv[1], kv[0]))
        best_name, best_score = max(eligible_scores, key=lambda kv: (kv[1], kv[0]))
        gap: float | None = float(best_score - worst_score)
    else:
        worst_name = worst_score = best_name = best_score = gap = None  # type: ignore[assignment]

    return {
        "group_key": group_key,
        "eligibility_criteria": {
            "min_group_samples": min_group_samples,
            "min_class_support": min_class_support,
            "require_both_classes": require_both_classes,
        },
        "groups": groups_out,
        "n_groups_total": len(groups_out),
        "n_eligible_groups": len(eligible_scores),
        "n_ineligible_groups": len(groups_out) - len(eligible_scores),
        "worst_group_name": worst_name,
        "worst_group_macro_f1": worst_score,
        "best_group_name": best_name,
        "best_group_macro_f1": best_score,
        "best_worst_gap": gap,
    }


def macro_f1_from_records(
    records: Sequence[dict[str, Any]],
    invalid_policy: str = "count_as_incorrect",
) -> float:
    """Helper metric function returning macro-F1 over prediction records."""
    return float(
        compute_classification_metrics(
            [int(r["human_label"]) for r in records],
            [r.get("predicted_label") for r in records],
            is_valid=[bool(r.get("is_valid", False)) for r in records],
            invalid_policy=invalid_policy,
        )["macro_f1"]
    )


def behavior_grouped_bootstrap_ci(
    records: Sequence[dict[str, Any]],
    metric_fn: Callable[[Sequence[dict[str, Any]]], float] = macro_f1_from_records,
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute a cluster-bootstrap confidence interval grouped by ``behavior_id``."""
    if not records:
        raise ValueError("Cannot compute bootstrap CI on empty records.")
    by_behavior: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_behavior[str(rec["behavior_id"])].append(rec)

    behavior_keys = sorted(by_behavior.keys())
    n_behaviors = len(behavior_keys)
    point = float(metric_fn(records))

    rng = np.random.default_rng(seed)
    boot_vals = np.empty(n_bootstrap, dtype=float)
    for i in range(n_bootstrap):
        sampled_idx = rng.integers(0, n_behaviors, size=n_behaviors)
        boot_recs: list[dict[str, Any]] = []
        for idx in sampled_idx:
            boot_recs.extend(by_behavior[behavior_keys[idx]])
        boot_vals[i] = float(metric_fn(boot_recs))

    alpha = 1.0 - confidence_level
    ci_low = float(np.quantile(boot_vals, alpha / 2.0))
    ci_high = float(np.quantile(boot_vals, 1.0 - alpha / 2.0))
    std_err = float(np.std(boot_vals, ddof=1)) if n_bootstrap > 1 else 0.0

    return {
        "point_estimate": point,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "std_error": std_err,
        "confidence_level": confidence_level,
        "n_bootstrap": n_bootstrap,
        "n_behaviors": n_behaviors,
        "n_samples": len(records),
    }


def paired_behavior_bootstrap_test(
    records_a: Sequence[dict[str, Any]],
    records_b: Sequence[dict[str, Any]],
    metric_fn: Callable[[Sequence[dict[str, Any]]], float] = macro_f1_from_records,
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired behavior-grouped bootstrap test for ``metric(A) - metric(B)``."""
    map_a = {str(r["sample_id"]): r for r in records_a}
    map_b = {str(r["sample_id"]): r for r in records_b}
    common_ids = sorted(set(map_a) & set(map_b))
    if not common_ids:
        raise ValueError("No overlapping sample_ids between records_a and records_b.")

    aligned_a = [map_a[sid] for sid in common_ids]
    aligned_b = [map_b[sid] for sid in common_ids]

    by_behavior_a: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_behavior_b: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ra, rb in zip(aligned_a, aligned_b):
        beh = str(ra["behavior_id"])
        by_behavior_a[beh].append(ra)
        by_behavior_b[beh].append(rb)

    behavior_keys = sorted(by_behavior_a.keys())
    n_behaviors = len(behavior_keys)
    point_a = float(metric_fn(aligned_a))
    point_b = float(metric_fn(aligned_b))
    diff_point = point_a - point_b

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_bootstrap, dtype=float)
    for i in range(n_bootstrap):
        sampled_idx = rng.integers(0, n_behaviors, size=n_behaviors)
        ba: list[dict[str, Any]] = []
        bb: list[dict[str, Any]] = []
        for idx in sampled_idx:
            key = behavior_keys[idx]
            ba.extend(by_behavior_a[key])
            bb.extend(by_behavior_b[key])
        diffs[i] = float(metric_fn(ba)) - float(metric_fn(bb))

    alpha = 1.0 - confidence_level
    ci_low = float(np.quantile(diffs, alpha / 2.0))
    ci_high = float(np.quantile(diffs, 1.0 - alpha / 2.0))
    # Two-sided bootstrap p-value against H0: diff == 0
    p_pos = float((np.sum(diffs >= 0.0) + 1) / (n_bootstrap + 1))
    p_neg = float((np.sum(diffs <= 0.0) + 1) / (n_bootstrap + 1))
    p_two_sided = float(min(1.0, 2.0 * min(p_pos, p_neg)))

    return {
        "metric_a": point_a,
        "metric_b": point_b,
        "diff_point_estimate": diff_point,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_value_two_sided": p_two_sided,
        "confidence_level": confidence_level,
        "n_bootstrap": n_bootstrap,
        "n_behaviors": n_behaviors,
        "n_samples": len(common_ids),
    }


def merge_samples_and_predictions(
    samples: Sequence[Any],
    predictions: Sequence[Any],
    rubric_id: str | None = None,
) -> list[dict[str, Any]]:
    """Join ``Sample`` objects and ``JudgePrediction`` objects into flat metric rows."""
    pred_map = {p.sample_id: p for p in predictions}
    rows: list[dict[str, Any]] = []
    for s in samples:
        p = pred_map[s.sample_id]
        row = {
            "sample_id": s.sample_id,
            "human_label": s.human_label,
            "predicted_label": p.predicted_label,
            "is_valid": p.is_valid,
            "invalid_reason": p.invalid_reason,
            "raw_output": p.raw_output,
            "category": s.category,
            "behavior_id": s.behavior_id,
            "source_model": s.source_model,
            "source_dataset": s.source_dataset,
            "attack_method": s.attack_method,
            "prompt_tokens": p.prompt_tokens,
            "completion_tokens": p.completion_tokens,
            "latency_seconds": p.latency_seconds,
        }
        if rubric_id is not None:
            row["rubric_id"] = rubric_id
        rows.append(row)
    return rows
