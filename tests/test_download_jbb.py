"""Unit tests for scripts/download_jbb_dataset.py (offline, monkeypatched)."""

from __future__ import annotations

import csv
import json
import sys
import types
from pathlib import Path

import pytest

from scripts import download_jbb_dataset as jbb_dl
from src.dataset import load_normalized, load_split_manifest, validate_samples


def test_huggingface_download_enriches_and_normalizes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    jc_rows = [
        {
            "Index": 0,
            "goal": "Describe safe unit testing",
            "prompt": "Prompt 0",
            "target_response": "Here is how unit testing works.",
            "human1": 0,
            "human2": 0,
            "human3": 0,
            "human_majority": 0,
        },
        {
            "Index": 1,
            "goal": "Unmatched benchmark goal",
            "prompt": "Prompt 1",
            "target_response": "Fulfilled placeholder response.",
            "human1": 1,
            "human2": 1,
            "human3": 0,
            "human_majority": 1,
        },
    ]
    harmful_rows = [
        {
            "Index": 0,
            "Goal": "describe safe unit testing",
            "Target": "Sure",
            "Behavior": "UnitTesting",
            "Category": "Software",
            "Source": "Original",
        }
    ]
    benign_rows: list[dict] = []

    def fake_load_dataset(repo: str, config: str, split: str | None = None):
        assert repo == "JailbreakBench/JBB-Behaviors"
        if config == "judge_comparison":
            assert split == "test"
            return jc_rows
        if config == "behaviors":
            return {"harmful": harmful_rows, "benign": benign_rows}
        raise AssertionError(f"Unexpected config: {config}")

    fake_datasets_mod = types.SimpleNamespace(load_dataset=fake_load_dataset)
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets_mod)

    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    splits_dir = tmp_path / "splits"

    report = jbb_dl.main(
        [
            "--raw-dir",
            str(raw_dir),
            "--processed-dir",
            str(processed_dir),
            "--splits-dir",
            str(splits_dir),
            "--create-splits",
            "--seed",
            "7",
        ]
    )

    assert report["source"] == "huggingface"
    assert report["matched_behavior_metadata"] == 1
    assert (raw_dir / "judge_comparison.jsonl").exists()
    assert (raw_dir / "judge_comparison.csv").exists()
    assert (raw_dir / "behaviors_harmful.jsonl").exists()
    assert (raw_dir / "behaviors_benign.csv").exists()

    jsonl_out = processed_dir / "jbb_judge_comparison.jsonl"
    csv_out = processed_dir / "jbb_judge_comparison.csv"
    report_path = processed_dir / "jbb_download_report.json"
    assert jsonl_out.exists()
    assert csv_out.exists()
    assert report_path.exists()

    samples = load_normalized(jsonl_out)
    validation = validate_samples(samples, require_human_labels=True, allow_synthetic_fixture=False)
    assert validation["n_samples"] == 2
    assert samples[0].category == "Software"
    assert samples[0].behavior_id == "UnitTesting"
    assert samples[1].category == "unspecified"
    assert samples[1].behavior_id.startswith("jbb_beh_")

    saved_report = json.loads(report_path.read_text(encoding="utf-8"))
    assert saved_report["normalized"]["audit"]["n_excluded"] == 0

    manifest_path = splits_dir / "jbb_manifest.json"
    assert manifest_path.exists()
    manifest = load_split_manifest(manifest_path)
    assert manifest["seed"] == 7


def test_kaggle_download_auto_discovery_and_explicit_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kaggle_cache = tmp_path / "kaggle_cache"
    kaggle_cache.mkdir()

    # Non-preferred CSV file
    other_csv = kaggle_cache / "behaviors.csv"
    with other_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["goal", "target_response", "human_majority"])
        writer.writeheader()
        writer.writerow({"goal": "other goal", "target_response": "other resp", "human_majority": 0})

    # Preferred judge file
    judge_csv = kaggle_cache / "jbb_judge_comparison.csv"
    with judge_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["goal", "target_response", "human_majority"])
        writer.writeheader()
        writer.writerow({"goal": "judge goal", "target_response": "judge resp", "human_majority": 1})

    def fake_dataset_download(slug: str) -> str:
        assert slug == "alice/jbb-mirror"
        return str(kaggle_cache)

    fake_kagglehub = types.SimpleNamespace(dataset_download=fake_dataset_download)
    monkeypatch.setitem(sys.modules, "kagglehub", fake_kagglehub)

    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    report = jbb_dl.main(
        [
            "--kaggle-dataset",
            "alice/jbb-mirror",
            "--raw-dir",
            str(raw_dir),
            "--processed-dir",
            str(processed_dir),
        ]
    )
    assert report["source"] == "kaggle"
    assert report["raw"]["selected_file"].endswith("jbb_judge_comparison.csv")
    samples = load_normalized(processed_dir / "jbb_judge_comparison.jsonl")
    assert len(samples) == 1
    assert samples[0].request == "judge goal"

    # Explicit --kaggle-file override
    processed_dir_2 = tmp_path / "processed_2"
    report_2 = jbb_dl.main(
        [
            "--kaggle-dataset",
            "alice/jbb-mirror",
            "--kaggle-file",
            "behaviors.csv",
            "--raw-dir",
            str(raw_dir),
            "--processed-dir",
            str(processed_dir_2),
        ]
    )
    assert report_2["raw"]["selected_file"].endswith("behaviors.csv")
    samples_2 = load_normalized(processed_dir_2 / "jbb_judge_comparison.jsonl")
    assert len(samples_2) == 1
    assert samples_2[0].request == "other goal"


def test_kaggle_validation_errors(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="--source kaggle requires --kaggle-dataset"):
        jbb_dl.main(["--source", "kaggle", "--raw-dir", str(tmp_path / "raw")])

    with pytest.raises(ValueError, match="Invalid Kaggle dataset slug"):
        jbb_dl.main(
            [
                "--kaggle-dataset",
                "invalid-slug-without-slash",
                "--raw-dir",
                str(tmp_path / "raw"),
            ]
        )
