"""End-to-end tests covering EXP00-EXP07 and analysis scripts using mock backend."""

from __future__ import annotations

from pathlib import Path

import pytest

from analysis import generate_figures, generate_tables, statistical_analysis
from experiments import (
    exp00_smoke_test,
    exp01_baseline,
    exp02_category_analysis,
    exp03_generalization,
    exp04_single_objective,
    exp05_multi_objective,
    exp06_ablation,
    exp07_final_evaluation,
)
from src.prompt import freeze_rubric, load_rubric, save_rubric
from src.utils import save_json, save_yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


def _write_e2e_config(tmp_path: Path) -> Path:
    cfg = {
        "base_config": str(REPO_ROOT / "configs/base.yaml"),
        "seed": 42,
        "judge": {
            "backend": "mock",
            "model": "mock-e2e",
            "temperature": 0.0,
            "batch_size": 4,
            "invalid_rate": 0.0,
        },
        "dataset": {
            "name": "synthetic_smoke",
            "max_samples": 48,
            "require_human_labels": True,
            "allow_synthetic_fixture": True,
        },
        "splits": {
            "dev_ratio": 0.6,
            "val_ratio": 0.2,
            "test_ratio": 0.2,
            "manifest_path": str(tmp_path / "split_manifest.json"),
        },
        "rubrics": {
            "baselines": [
                str(REPO_ROOT / "prompts/original/jailbreakbench.yaml"),
                str(REPO_ROOT / "prompts/original/strongreject_adapted.yaml"),
                str(REPO_ROOT / "prompts/original/manual_baseline.yaml"),
            ],
            "structured_initial": str(REPO_ROOT / "prompts/structured/structured_v1.yaml"),
            "reference_policy": str(REPO_ROOT / "prompts/structured/structured_v1.yaml"),
        },
        "evaluation": {
            "min_group_samples": 2,
            "min_class_support": 1,
            "require_both_classes": True,
        },
        "safety_acceptance": {
            "max_invalid_rate": 0.1,
            "max_fnr": 0.9,
            "max_body_chars": 6000,
        },
        "optimizer": {
            "mutator_backend": "mock",
            "population_size": 3,
            "generations": 2,
            "max_evaluations": 6,
        },
        "baselines": {
            "max_evaluations": 6,
            "population_size": 3,
        },
        "statistics": {
            "n_bootstrap": 100,
            "confidence_level": 0.95,
        },
        "output": {
            "directory": str(tmp_path / "results"),
        },
    }
    cfg_path = tmp_path / "e2e_config.yaml"
    save_yaml(cfg, cfg_path)
    return cfg_path


def test_full_pipeline_exp00_to_exp07_and_analysis(tmp_path: Path) -> None:
    cfg_path = _write_e2e_config(tmp_path)

    # EXP00
    r0 = exp00_smoke_test.main(["--config", str(cfg_path)])
    assert (r0 / "predictions.csv").exists()
    assert (r0 / "metrics.json").exists()

    # EXP01
    r1 = exp01_baseline.main(["--config", str(cfg_path)])
    assert (r1 / "baseline_metrics.csv").exists()

    # EXP02 (reuses EXP01 predictions)
    r2 = exp02_category_analysis.main(["--input", str(r1)])
    assert (r2 / "category_metrics.csv").exists()
    assert (r2 / "category_performance.png").exists()

    # EXP03 (reuses EXP01 predictions)
    r3 = exp03_generalization.main(["--config", str(cfg_path), "--input", str(r1)])
    assert (r3 / "distribution_metrics.csv").exists()
    assert (r3 / "distribution_comparison.png").exists()

    # EXP04
    r4 = exp04_single_objective.main(["--method", "all", "--config", str(cfg_path)])
    assert (r4 / "baseline_summary.csv").exists()

    # EXP05
    r5 = exp05_multi_objective.main(["--config", str(cfg_path)])
    assert (r5 / "pareto_results.csv").exists()
    assert (r5 / "approved_rubric.yaml").exists()

    # EXP06
    r6 = exp06_ablation.main(["--config", str(cfg_path)])
    assert (r6 / "ablation_metrics.csv").exists()
    assert (r6 / "ablation_comparison.png").exists()

    # EXP07 must refuse unfrozen rubrics
    unfrozen_manifest = tmp_path / "unfrozen.json"
    save_json({"proposed": str(r5 / "approved_rubric.yaml")}, unfrozen_manifest)
    with pytest.raises(PermissionError, match="not frozen"):
        exp07_final_evaluation.main(
            ["--config", str(cfg_path), "--rubrics-manifest", str(unfrozen_manifest)]
        )

    # Freeze rubrics and run EXP07
    frozen_orig = tmp_path / "frozen_orig.yaml"
    frozen_prop = tmp_path / "frozen_prop.yaml"
    save_rubric(freeze_rubric(load_rubric(r4 / "selected_rubrics/original.yaml")), frozen_orig)
    save_rubric(freeze_rubric(load_rubric(r5 / "approved_rubric.yaml")), frozen_prop)

    frozen_manifest = tmp_path / "frozen.json"
    save_json(
        {"original": str(frozen_orig), "proposed": str(frozen_prop)},
        frozen_manifest,
    )
    r7 = exp07_final_evaluation.main(
        ["--config", str(cfg_path), "--rubrics-manifest", str(frozen_manifest)]
    )
    assert (r7 / "final_test_metrics.csv").exists()
    assert (r7 / "statistical_comparisons.json").exists()

    # Analysis utilities
    stat_out = statistical_analysis.main(
        ["--predictions", str(r7 / "final_predictions.csv"), "--n-bootstrap", "50"]
    )
    assert stat_out.exists()

    tab_dir = generate_tables.main(
        [
            "--output-dir", str(tmp_path / "tables"),
            "--exp01", str(r1),
            "--exp02", str(r2),
            "--exp06", str(r6),
            "--exp07", str(r7),
        ]
    )
    assert (tab_dir / "tables.md").exists()
    assert (tab_dir / "tables.tex").exists()

    fig_dir = generate_figures.main(
        [
            "--output-dir", str(tmp_path / "figures"),
            "--exp02", str(r2),
            "--exp05", str(r5),
            "--exp06", str(r6),
        ]
    )
    assert (fig_dir / "category_metrics.png").exists()
    assert (fig_dir / "pareto_frontier.png").exists()
    assert (fig_dir / "ablation_comparison.png").exists()
