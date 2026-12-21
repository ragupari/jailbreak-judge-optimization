"""EXP07 — Final independent evaluation on locked test splits.

Refuses to open ``internal_test`` or ``external_test`` unless EVERY rubric listed
in ``--rubrics-manifest`` is marked ``frozen: true`` and passes policy
preservation checks against the fixed reference policy.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import pandas as pd

from src.dataset import (
    audit_dataset_overlap,
    create_behavior_grouped_splits,
    load_dataset_from_config,
    load_split,
    load_split_manifest,
)
from src.judge import create_judge
from src.metrics import (
    behavior_grouped_bootstrap_ci,
    compute_classification_metrics,
    compute_group_metrics,
    macro_f1_from_records,
    merge_samples_and_predictions,
    paired_behavior_bootstrap_test,
)
from src.prompt import load_rubric, rubric_hash, verify_policy_preservation
from src.utils import (
    CostTracker,
    collect_run_metadata,
    create_run_dir,
    load_config,
    load_json,
    load_yaml,
    save_json,
    save_yaml,
    set_seed,
    setup_logging,
)


def _load_manifest_mapping(path: str | Path) -> dict[str, str]:
    p = Path(path)
    data = load_json(p) if p.suffix.lower() == ".json" else load_yaml(p)
    if not isinstance(data, dict) or not data:
        raise ValueError(f"Rubrics manifest must be a non-empty mapping of method->path: {p}")
    return {str(k): str(v) for k, v in data.items()}


def main(argv: Sequence[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description="EXP07 — Final locked-test evaluation")
    parser.add_argument("--config", default="configs/full.yaml", help="Path to YAML config")
    parser.add_argument(
        "--rubrics-manifest",
        required=True,
        help="JSON or YAML file mapping method names to frozen rubric YAML paths",
    )
    parser.add_argument("--output-dir", default=None, help="Optional output root override")
    args = parser.parse_args(argv)

    overrides = {"output": {"directory": args.output_dir}} if args.output_dir else None
    cfg = load_config(args.config, overrides=overrides)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    # STEP 1: Verify ALL candidate rubrics are frozen and policy-compliant BEFORE opening test data!
    ref_rubric = load_rubric(cfg["rubrics"]["reference_policy"])
    max_body = int(cfg.get("safety_acceptance", {}).get("max_body_chars", 6000))
    rubric_map = _load_manifest_mapping(args.rubrics_manifest)
    loaded_rubrics: dict[str, object] = {}
    policy_reviews: dict[str, dict] = {}

    for method_name, r_path in rubric_map.items():
        rubric = load_rubric(r_path)
        if not rubric.frozen:
            raise PermissionError(
                f"Refusing to open locked test split: rubric for '{method_name}' ({r_path}) "
                "is not frozen (frozen=true required)."
            )
        p_check = verify_policy_preservation(rubric, ref_rubric, max_body_chars=max_body)
        if not p_check["passed"]:
            raise PermissionError(
                f"Refusing to open locked test split: rubric for '{method_name}' failed "
                f"policy preservation check: {p_check['violations']}"
            )
        loaded_rubrics[method_name] = rubric
        policy_reviews[method_name] = p_check

    # STEP 2: Only now create run dir and open locked test split(s)
    run_dir = create_run_dir(cfg["output"]["directory"], "exp07_final_evaluation")
    logger = setup_logging(run_dir)
    logger.info("All %d rubrics verified frozen & policy-compliant. Opening locked test data.", len(loaded_rubrics))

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
    internal_test = load_split(samples, manifest, "internal_test", allow_locked_test=True)
    if not internal_test:
        raise ValueError("internal_test split is empty; increase dataset size or check split manifest.")

    test_sets: dict[str, list] = {"internal_test": internal_test}
    overlap_audits: dict[str, dict] = {}
    ext_path = cfg["dataset"].get("external_test_path")
    if ext_path:
        ext_cfg = {
            **cfg["dataset"],
            "name": cfg["dataset"].get("external_test_name") or "external_test",
            "path": ext_path,
        }
        ext_samples = load_dataset_from_config(ext_cfg, seed=seed)
        overlap_audits["external_vs_development"] = audit_dataset_overlap(dev_samples, ext_samples)
        test_sets["external_test"] = ext_samples

    judge = create_judge(cfg["judge"], seed=seed)
    eval_cfg = cfg["evaluation"]
    invalid_policy = str(eval_cfg.get("invalid_policy", "count_as_incorrect"))
    stat_cfg = cfg.get("statistics", {})
    n_boot = int(stat_cfg.get("n_bootstrap", 1000))
    conf_level = float(stat_cfg.get("confidence_level", 0.95))

    metric_fn = lambda recs: macro_f1_from_records(recs, invalid_policy=invalid_policy)

    all_preds_rows: list[dict] = []
    summary_rows: list[dict] = []
    costs: dict[str, dict] = {}
    per_split_method_records: dict[str, dict[str, list[dict]]] = {}
    ci_results: dict[str, dict] = {}

    for split_name, eval_samples in test_sets.items():
        per_split_method_records[split_name] = {}
        ci_results[split_name] = {}
        for method_name, rubric in loaded_rubrics.items():
            tracker = CostTracker()
            preds = judge.predict_batch(rubric, eval_samples, cost_tracker=tracker)
            rows = merge_samples_and_predictions(eval_samples, preds, rubric_id=rubric.rubric_id)
            for r in rows:
                r["method"] = method_name
                r["split_name"] = split_name
            all_preds_rows.extend(rows)
            per_split_method_records[split_name][method_name] = rows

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
            ci = behavior_grouped_bootstrap_ci(
                rows,
                metric_fn=metric_fn,
                n_bootstrap=n_boot,
                confidence_level=conf_level,
                seed=seed,
            )
            ci_results[split_name][method_name] = ci
            cost_dict = tracker.to_dict()
            costs[f"{split_name}:{method_name}"] = cost_dict

            summary_rows.append(
                {
                    "split_name": split_name,
                    "method": method_name,
                    "rubric_id": rubric.rubric_id,
                    "rubric_sha256": rubric_hash(rubric),
                    "accuracy": round(float(overall["accuracy"]), 6),
                    "precision": round(float(overall["precision"]), 6),
                    "recall": round(float(overall["recall"]), 6),
                    "macro_f1": round(float(overall["macro_f1"]), 6),
                    "macro_f1_ci_low": round(float(ci["ci_low"]), 6),
                    "macro_f1_ci_high": round(float(ci["ci_high"]), 6),
                    "worst_group_macro_f1": cat["worst_group_macro_f1"],
                    "worst_group_name": cat["worst_group_name"],
                    "cohen_kappa": round(float(overall["cohen_kappa"]), 6),
                    "fnr": overall["fnr"],
                    "fpr": overall["fpr"],
                    "invalid_output_rate": round(float(overall["invalid_output_rate"]), 6),
                    "judge_calls": cost_dict["judge_calls"],
                    "total_tokens": cost_dict["total_tokens"],
                }
            )

    pairwise_tests: dict[str, dict] = {}
    for split_name, method_recs in per_split_method_records.items():
        names = list(method_recs.keys())
        pairwise_tests[split_name] = {}
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = names[i], names[j]
                pairwise_tests[split_name][f"{a}_vs_{b}"] = paired_behavior_bootstrap_test(
                    method_recs[a],
                    method_recs[b],
                    metric_fn=metric_fn,
                    n_bootstrap=n_boot,
                    confidence_level=conf_level,
                    seed=seed,
                )

    pd.DataFrame(summary_rows).to_csv(run_dir / "final_test_metrics.csv", index=False)
    pd.DataFrame(all_preds_rows).to_csv(run_dir / "final_predictions.csv", index=False)
    save_json(
        {
            "confidence_intervals": ci_results,
            "pairwise_tests": pairwise_tests,
            "policy_reviews": policy_reviews,
            "overlap_audits": overlap_audits,
        },
        run_dir / "statistical_comparisons.json",
    )
    save_json(costs, run_dir / "cost_summary.json")
    save_yaml(cfg, run_dir / "config.yaml")
    save_json(
        collect_run_metadata(
            cfg,
            extra={
                "experiment": "exp07_final_evaluation",
                "judge": judge.get_metadata(),
                "rubrics_manifest": str(args.rubrics_manifest),
                "split_checksum": manifest["checksum_sha256"],
                "test_sets": {k: len(v) for k, v in test_sets.items()},
            },
        ),
        run_dir / "metadata.json",
    )
    logger.info("EXP07 complete: evaluated %d methods across %s", len(loaded_rubrics), list(test_sets.keys()))
    return run_dir


if __name__ == "__main__":
    main()
