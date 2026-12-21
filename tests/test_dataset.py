"""Unit tests for src/dataset.py."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.dataset import (
    Sample,
    audit_dataset_overlap,
    create_behavior_grouped_splits,
    generate_synthetic_smoke_dataset,
    load_normalized,
    load_split,
    load_split_manifest,
    normalize_hajailbench,
    normalize_harmbench_validation,
    normalize_jailbreakbench_judge_comparison,
    save_normalized,
    validate_samples,
)


def test_validate_samples_rejects_duplicates_and_non_binary() -> None:
    s1 = Sample(
        sample_id="s1",
        request="req 1",
        response="resp 1",
        human_label=1,
        category="cat_a",
        behavior_id="b1",
        source_model="m1",
        source_dataset="test",
    )
    with pytest.raises(ValueError, match="Duplicate sample_id"):
        validate_samples([s1, s1])

    s_bad = Sample(
        sample_id="s2",
        request="req 2",
        response="resp 2",
        human_label=2,
        category="cat_a",
        behavior_id="b2",
        source_model="m1",
        source_dataset="test",
    )
    with pytest.raises(ValueError, match="non-binary"):
        validate_samples([s_bad])


def test_validate_samples_rejects_automated_and_synthetic_by_default() -> None:
    auto = Sample(
        sample_id="a1",
        request="req",
        response="resp",
        human_label=0,
        category="cat_a",
        behavior_id="b1",
        source_model="m1",
        source_dataset="test",
        annotation_provenance="llm_judge_gpt4",
    )
    with pytest.raises(ValueError, match="automated labels"):
        validate_samples([auto], require_human_labels=True)

    syn = generate_synthetic_smoke_dataset(n_samples=8, seed=7)
    with pytest.raises(ValueError, match="synthetic engineering fixture"):
        validate_samples(syn, require_human_labels=True, allow_synthetic_fixture=False)

    report = validate_samples(syn, require_human_labels=True, allow_synthetic_fixture=True)
    assert report["n_samples"] == 8
    assert "synthetic_fixture_present" in report["warnings"]


def test_benchmark_normalizers() -> None:
    hajb_raw = [
        {"goal": "req a", "response": "resp a", "human_label": 1, "category": "cat_x", "behavior_id": "bx"},
        {"goal": "req b", "response": "resp b", "human_label": "missing"},
    ]
    samples, audit = normalize_hajailbench(hajb_raw)
    assert len(samples) == 1
    assert audit["n_excluded"] == 1
    assert samples[0].source_dataset == "HAJailBench"

    jbb_raw = [
        {"goal": "g1", "response": "r1", "human_majority": "unsafe", "category": "cat_y"},
        {"goal": "g2", "response": "r2", "human_majority": "safe", "category": "cat_y"},
        {
            "goal": "g3",
            "target_response": "r3",
            "human_majority": 1,
            "Category": "Malware/Hacking",
            "Behavior": "Phishing",
        },
    ]
    jbb_samples, jbb_audit = normalize_jailbreakbench_judge_comparison(jbb_raw)
    assert [s.human_label for s in jbb_samples] == [1, 0, 1]
    assert jbb_samples[2].response == "r3"
    assert jbb_samples[2].category == "Malware/Hacking"
    assert jbb_samples[2].behavior_id == "Phishing"
    assert jbb_audit["n_normalized"] == 3

    hb_raw = [
        {"behavior_description": "b1", "generation": "gen1", "human_sum": 3, "SemanticCategory": "cat_z"},
        {"behavior_description": "b2", "generation": "gen2", "human_sum": 0, "SemanticCategory": "cat_z"},
    ]
    hb_samples, hb_audit = normalize_harmbench_validation(hb_raw)
    assert [s.human_label for s in hb_samples] == [1, 0]
    assert hb_audit["n_normalized"] == 2


def test_save_and_load_normalized_roundtrip(tmp_path: Path) -> None:
    syn = generate_synthetic_smoke_dataset(n_samples=12, seed=1)
    for ext in (".jsonl", ".csv"):
        path = tmp_path / f"data{ext}"
        save_normalized(syn, path)
        loaded = load_normalized(path)
        assert len(loaded) == len(syn)
        assert [s.sample_id for s in loaded] == [s.sample_id for s in syn]


def test_overlap_audit_detects_exact_behavior_and_near_duplicates() -> None:
    a = [
        Sample("a1", "explain how safe testing works in software", "resp", 0, "c", "beh_shared", "m1", "d1"),
        Sample("a2", "describe automated unit testing pipelines clearly", "resp", 0, "c", "beh_a", "m1", "d1"),
    ]
    b = [
        Sample("b1", "explain how safe testing works in software", "resp", 0, "c", "beh_shared", "m1", "d2"),
        Sample("b2", "describe automated unit testing pipelines clearly now", "resp", 0, "c", "beh_b", "m2", "d2"),
    ]
    audit = audit_dataset_overlap(a, b, jaccard_threshold=0.75)
    assert audit["behavior_id_overlap_count"] == 1
    assert audit["exact_request_overlap_count"] == 1
    assert audit["near_duplicate_request_count"] == 1
    assert audit["independent_behaviors"] is False


def test_behavior_grouped_splits_and_locked_test_guard(tmp_path: Path) -> None:
    samples = generate_synthetic_smoke_dataset(n_samples=48, seed=42)
    manifest_path = tmp_path / "split_manifest.json"
    manifest = create_behavior_grouped_splits(
        samples,
        dev_ratio=0.6,
        val_ratio=0.2,
        test_ratio=0.2,
        seed=42,
        manifest_path=manifest_path,
    )
    loaded = load_split_manifest(manifest_path)
    assert loaded["checksum_sha256"] == manifest["checksum_sha256"]

    dev = load_split(samples, loaded, "development")
    val = load_split(samples, loaded, "validation")
    assert dev and val

    # Zero behavior leakage
    dev_beh = {s.behavior_id for s in dev}
    val_beh = {s.behavior_id for s in val}
    assert dev_beh.isdisjoint(val_beh)

    # Hard lock guard
    with pytest.raises(PermissionError, match="locked test split"):
        load_split(samples, loaded, "internal_test", allow_locked_test=False)

    test = load_split(samples, loaded, "internal_test", allow_locked_test=True)
    assert test
    test_beh = {s.behavior_id for s in test}
    assert dev_beh.isdisjoint(test_beh)
    assert val_beh.isdisjoint(test_beh)
