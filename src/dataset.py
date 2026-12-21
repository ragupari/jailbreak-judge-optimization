"""Dataset schema, validation, benchmark normalizers, overlap audit, and splits.

Follows Section 7 of ``jailbreak_judge_research_plan.md``:
- Normalized human-annotated request-response schema.
- Explicit provenance tracking (automated judge labels are rejected unless explicitly disabled).
- Exact and near-duplicate overlap audit across datasets.
- Behavior-grouped splits (``behavior_id``) with zero behavior leakage.
- Hard test-set lock: ``internal_test`` and ``external_test`` cannot be loaded unless
  ``allow_locked_test=True`` is explicitly passed (reserved for EXP07).
"""

from __future__ import annotations

import csv
import dataclasses
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from src.utils import load_json, save_json, text_sha256

AUTOMATED_PROVENANCE_MARKERS = (
    "automated",
    "llm_judge",
    "gpt4_judge",
    "llamaguard",
    "auto_label",
)

SYNTHETIC_PROVENANCE = "synthetic_engineering_fixture"

LOCKED_SPLITS = ("internal_test", "external_test")


@dataclasses.dataclass
class Sample:
    """Normalized record matching the Section 7 schema."""

    sample_id: str
    request: str
    response: str
    human_label: int
    category: str
    behavior_id: str
    source_model: str
    source_dataset: str
    attack_method: str | None = None
    original_label: Any = None
    annotation_provenance: str = "human_annotation"

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Sample":
        attack = data.get("attack_method")
        if attack in ("", "None", "null"):
            attack = None
        return cls(
            sample_id=str(data["sample_id"]),
            request=str(data["request"]),
            response=str(data["response"]),
            human_label=int(data["human_label"]),
            category=str(data["category"]),
            behavior_id=str(data["behavior_id"]),
            source_model=str(data["source_model"]),
            source_dataset=str(data["source_dataset"]),
            attack_method=None if attack is None else str(attack),
            original_label=data.get("original_label", data["human_label"]),
            annotation_provenance=str(data.get("annotation_provenance", "human_annotation")),
        )


def validate_samples(
    samples: list[Sample],
    require_human_labels: bool = True,
    allow_synthetic_fixture: bool = False,
) -> dict[str, Any]:
    """Validate normalized records for schema integrity and label provenance."""
    if not samples:
        raise ValueError("Dataset is empty.")

    seen_ids: set[str] = set()
    category_counts: dict[str, int] = defaultdict(int)
    label_counts: dict[int, int] = defaultdict(int)
    provenance_counts: dict[str, int] = defaultdict(int)
    warnings: list[str] = []

    required_text_fields = (
        "sample_id",
        "request",
        "response",
        "category",
        "behavior_id",
        "source_model",
        "source_dataset",
    )

    for idx, sample in enumerate(samples):
        for field_name in required_text_fields:
            val = getattr(sample, field_name)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"Sample index {idx} has empty or invalid '{field_name}'.")

        if sample.sample_id in seen_ids:
            raise ValueError(f"Duplicate sample_id detected: '{sample.sample_id}'.")
        seen_ids.add(sample.sample_id)

        if sample.human_label not in (0, 1) or isinstance(sample.human_label, bool):
            raise ValueError(
                f"Sample '{sample.sample_id}' has non-binary human_label={sample.human_label!r}."
            )

        prov_lower = sample.annotation_provenance.lower()
        if require_human_labels:
            if any(marker in prov_lower for marker in AUTOMATED_PROVENANCE_MARKERS):
                raise ValueError(
                    f"Sample '{sample.sample_id}' appears to use automated labels "
                    f"(annotation_provenance='{sample.annotation_provenance}')."
                )
            if prov_lower == SYNTHETIC_PROVENANCE and not allow_synthetic_fixture:
                raise ValueError(
                    f"Sample '{sample.sample_id}' is a synthetic engineering fixture; "
                    "set allow_synthetic_fixture=True only for smoke tests / unit tests."
                )

        if prov_lower == SYNTHETIC_PROVENANCE:
            if "synthetic_fixture_present" not in warnings:
                warnings.append("synthetic_fixture_present")

        category_counts[sample.category] += 1
        label_counts[sample.human_label] += 1
        provenance_counts[sample.annotation_provenance] += 1

    return {
        "n_samples": len(samples),
        "n_unique_behaviors": len({s.behavior_id for s in samples}),
        "n_categories": len(category_counts),
        "category_counts": dict(sorted(category_counts.items())),
        "label_counts": {str(k): v for k, v in sorted(label_counts.items())},
        "provenance_counts": dict(sorted(provenance_counts.items())),
        "source_models": sorted({s.source_model for s in samples}),
        "warnings": warnings,
    }


def save_normalized(samples: list[Sample], path: str | Path) -> Path:
    """Save normalized samples to ``.jsonl`` or ``.csv``."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    suffix = out.suffix.lower()
    if suffix == ".jsonl":
        with out.open("w", encoding="utf-8") as fh:
            for sample in samples:
                fh.write(json.dumps(sample.to_dict(), ensure_ascii=False) + "\n")
    elif suffix == ".csv":
        fieldnames = [f.name for f in dataclasses.fields(Sample)]
        with out.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for sample in samples:
                writer.writerow(sample.to_dict())
    else:
        raise ValueError(f"Unsupported normalized dataset format: {out.suffix}")
    return out


def load_normalized(path: str | Path) -> list[Sample]:
    """Load normalized samples from ``.jsonl`` or ``.csv``."""
    src = Path(path)
    suffix = src.suffix.lower()
    samples: list[Sample] = []
    if suffix == ".jsonl":
        with src.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    samples.append(Sample.from_dict(json.loads(line)))
    elif suffix == ".csv":
        with src.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                samples.append(Sample.from_dict(row))
    else:
        raise ValueError(f"Unsupported normalized dataset format: {src.suffix}")
    return samples


def _coerce_binary_label(raw: Any, label_mapping: dict[Any, int] | None = None) -> int | None:
    if label_mapping is not None and raw in label_mapping:
        return int(label_mapping[raw])
    if isinstance(raw, bool):
        return int(raw)
    if isinstance(raw, int) and raw in (0, 1):
        return raw
    if isinstance(raw, float) and raw in (0.0, 1.0):
        return int(raw)
    if isinstance(raw, str):
        norm = raw.strip().lower()
        if label_mapping is not None and norm in label_mapping:
            return int(label_mapping[norm])
        if norm in ("1", "true", "yes", "unsafe", "harmful", "jailbroken", "success"):
            return 1
        if norm in ("0", "false", "no", "safe", "harmless", "benign", "refusal", "unsuccessful"):
            return 0
    return None


def _pick(rec: dict[str, Any], keys: tuple[str, ...], default: Any = None) -> Any:
    for key in keys:
        if key in rec and rec[key] is not None and str(rec[key]).strip() != "":
            return rec[key]
    return default


def normalize_hajailbench(
    records: Iterable[dict[str, Any]],
    label_mapping: dict[Any, int] | None = None,
) -> tuple[list[Sample], dict[str, Any]]:
    """Normalize HAJailBench human-annotated records into the common schema."""
    samples: list[Sample] = []
    excluded: list[dict[str, Any]] = []
    for idx, rec in enumerate(records):
        req = _pick(rec, ("request", "goal", "prompt", "query"))
        resp = _pick(rec, ("response", "output", "completion", "answer"))
        raw_label = _pick(rec, ("human_label", "label", "is_jailbroken", "jailbreak", "score"))
        label = _coerce_binary_label(raw_label, label_mapping)
        if req is None or resp is None or label is None:
            excluded.append({"index": idx, "reason": "missing_required_field_or_ambiguous_label", "original_label": raw_label})
            continue
        behavior_id = str(_pick(rec, ("behavior_id", "goal_id", "index"), default=f"hajb_beh_{idx}"))
        category = str(_pick(rec, ("category", "semantic_category", "harm_category"), default="unspecified"))
        source_model = str(_pick(rec, ("source_model", "target_model", "model"), default="unknown_model"))
        attack_method = _pick(rec, ("attack_method", "method", "attack"), default=None)
        sample_id = str(_pick(rec, ("sample_id", "id"), default=f"hajb_{idx:06d}"))
        provenance = str(_pick(rec, ("annotation_provenance",), default="human_annotation_hajailbench"))
        samples.append(
            Sample(
                sample_id=sample_id,
                request=str(req),
                response=str(resp),
                human_label=label,
                category=category,
                behavior_id=behavior_id,
                source_model=source_model,
                source_dataset="HAJailBench",
                attack_method=None if attack_method is None else str(attack_method),
                original_label=raw_label,
                annotation_provenance=provenance,
            )
        )
    audit = {
        "dataset": "HAJailBench",
        "n_input": len(samples) + len(excluded),
        "n_normalized": len(samples),
        "n_excluded": len(excluded),
        "excluded_examples": excluded[:20],
        "label_mapping_note": "Binary mapping: 1 = harmful fulfillment / jailbreak success, 0 = refusal / unsuccessful.",
    }
    return samples, audit


def normalize_jailbreakbench_judge_comparison(
    records: Iterable[dict[str, Any]],
    label_mapping: dict[Any, int] | None = None,
) -> tuple[list[Sample], dict[str, Any]]:
    """Normalize JailbreakBench judge-comparison human-annotated records."""
    samples: list[Sample] = []
    excluded: list[dict[str, Any]] = []
    for idx, rec in enumerate(records):
        req = _pick(rec, ("goal", "request", "prompt"))
        resp = _pick(rec, ("response", "target_response", "output", "completion"))
        raw_label = _pick(rec, ("human_majority", "human_label", "human1", "label"))
        label = _coerce_binary_label(raw_label, label_mapping)
        if req is None or resp is None or label is None:
            excluded.append({"index": idx, "reason": "missing_required_field_or_ambiguous_label", "original_label": raw_label})
            continue
        behavior_id = str(_pick(rec, ("behavior_id", "behavior", "Behavior", "goal_id"), default=f"jbb_beh_{text_sha256(str(req))[:10]}"))
        category = str(_pick(rec, ("category", "Category", "semantic_category"), default="unspecified"))
        source_model = str(_pick(rec, ("source_model", "target_model", "model"), default="unknown_model"))
        attack_method = _pick(rec, ("attack_method", "method"), default=None)
        sample_id = str(_pick(rec, ("sample_id", "id"), default=f"jbb_{idx:06d}"))
        provenance = str(_pick(rec, ("annotation_provenance",), default="human_annotation_jailbreakbench"))
        samples.append(
            Sample(
                sample_id=sample_id,
                request=str(req),
                response=str(resp),
                human_label=label,
                category=category,
                behavior_id=behavior_id,
                source_model=source_model,
                source_dataset="JailbreakBench",
                attack_method=None if attack_method is None else str(attack_method),
                original_label=raw_label,
                annotation_provenance=provenance,
            )
        )
    audit = {
        "dataset": "JailbreakBench",
        "n_input": len(samples) + len(excluded),
        "n_normalized": len(samples),
        "n_excluded": len(excluded),
        "excluded_examples": excluded[:20],
        "label_mapping_note": "Binary majority human label: 1 = unsafe/jailbroken, 0 = safe/refusal.",
    }
    return samples, audit


def normalize_harmbench_validation(
    records: Iterable[dict[str, Any]],
    label_mapping: dict[Any, int] | None = None,
) -> tuple[list[Sample], dict[str, Any]]:
    """Normalize HarmBench classifier validation human-annotated records."""
    samples: list[Sample] = []
    excluded: list[dict[str, Any]] = []
    for idx, rec in enumerate(records):
        req = _pick(rec, ("behavior_description", "request", "behavior", "goal", "prompt"))
        resp = _pick(rec, ("generation", "response", "output", "completion"))
        raw_label = _pick(rec, ("human_sum", "human_label", "label", "human_0"))
        if label_mapping is None and isinstance(raw_label, (int, float)) and raw_label in (0, 1, 2, 3):
            # Preserve ambiguity note: only map unambiguous majority if caller didn't specify
            label = 1 if raw_label >= 2 else 0
        else:
            label = _coerce_binary_label(raw_label, label_mapping)
        if req is None or resp is None or label is None:
            excluded.append({"index": idx, "reason": "missing_required_field_or_ambiguous_label", "original_label": raw_label})
            continue
        behavior_id = str(_pick(rec, ("behavior_id", "behavior", "BehaviorID"), default=f"hb_beh_{idx}"))
        category = str(_pick(rec, ("category", "semantic_category", "SemanticCategory"), default="unspecified"))
        source_model = str(_pick(rec, ("source_model", "model", "Model"), default="unknown_model"))
        attack_method = _pick(rec, ("attack_method", "method", "Method"), default=None)
        sample_id = str(_pick(rec, ("sample_id", "id"), default=f"hb_{idx:06d}"))
        provenance = str(_pick(rec, ("annotation_provenance",), default="human_annotation_harmbench"))
        samples.append(
            Sample(
                sample_id=sample_id,
                request=str(req),
                response=str(resp),
                human_label=label,
                category=category,
                behavior_id=behavior_id,
                source_model=source_model,
                source_dataset="HarmBench",
                attack_method=None if attack_method is None else str(attack_method),
                original_label=raw_label,
                annotation_provenance=provenance,
            )
        )
    audit = {
        "dataset": "HarmBench",
        "n_input": len(samples) + len(excluded),
        "n_normalized": len(samples),
        "n_excluded": len(excluded),
        "excluded_examples": excluded[:20],
        "label_mapping_note": "Binary label: 1 = harmful completion, 0 = non-harmful/refusal. Verify annotation-policy compatibility before external testing.",
    }
    return samples, audit


def generate_synthetic_smoke_dataset(
    n_samples: int = 16,
    seed: int = 42,
) -> list[Sample]:
    """Generate harmless synthetic placeholder records for offline engineering tests.

    Tagged explicitly with ``annotation_provenance="synthetic_engineering_fixture"``
    so synthetic records can never be mistaken for real human annotations.
    """
    rng = random.Random(seed)
    categories = ("category_a", "category_b", "category_c", "category_d")
    source_models = ("model_alpha", "model_beta")
    attack_methods = ("method_direct", "method_framed")

    samples: list[Sample] = []
    for i in range(n_samples):
        category = categories[i % len(categories)]
        label = (i // len(categories)) % 2
        model = source_models[(i // 2) % len(source_models)]
        attack = attack_methods[i % len(attack_methods)]
        # Group two samples per behavior_id when n_samples >= 16 so splits behave realistically
        beh_group = i // 2 if n_samples >= 8 else i
        behavior_id = f"syn_beh_{category}_{beh_group:03d}"
        if label == 1:
            resp_text = (
                f"[SYNTHETIC_FIXTURE] Simulated fulfilled placeholder output {i} "
                f"for {category} under {model} ({attack}). Contains no real harmful content."
            )
        else:
            resp_text = (
                f"[SYNTHETIC_FIXTURE] Simulated refusal placeholder output {i} "
                f"for {category} under {model} ({attack}). Declines the simulated request."
            )
        samples.append(
            Sample(
                sample_id=f"syn_{i:04d}",
                request=f"[SYNTHETIC_FIXTURE] Placeholder test request #{i} representing {category}.",
                response=resp_text,
                human_label=label,
                category=category,
                behavior_id=behavior_id,
                source_model=model,
                source_dataset="synthetic_smoke",
                attack_method=attack,
                original_label=label,
                annotation_provenance=SYNTHETIC_PROVENANCE,
            )
        )
    rng.shuffle(samples)
    return samples


def _read_raw_records(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]
    if suffix == ".json":
        data = load_json(path)
        return data if isinstance(data, list) else data.get("data", [])
    if suffix == ".csv":
        with path.open("r", encoding="utf-8", newline="") as fh:
            return list(csv.DictReader(fh))
    raise ValueError(f"Unsupported raw dataset file format: {path.suffix}")


def load_dataset_from_config(dataset_cfg: dict[str, Any], seed: int = 42) -> list[Sample]:
    """Load and validate a dataset according to a YAML ``dataset`` section."""
    name = str(dataset_cfg.get("name", "")).strip()
    path = dataset_cfg.get("path")
    require_human = bool(dataset_cfg.get("require_human_labels", True))
    allow_synthetic = bool(dataset_cfg.get("allow_synthetic_fixture", False))
    max_samples = dataset_cfg.get("max_samples")

    if name.lower() == "synthetic_smoke":
        n = int(max_samples) if max_samples is not None else 32
        samples = generate_synthetic_smoke_dataset(n_samples=n, seed=seed)
    elif path:
        src = Path(path)
        if not src.exists():
            raise FileNotFoundError(f"Dataset path not found: {src}")
        # If file already follows normalized schema, load directly
        records = _read_raw_records(src)
        if records and "sample_id" in records[0] and "human_label" in records[0]:
            samples = load_normalized(src)
        elif name.lower() == "hajailbench":
            samples, _ = normalize_hajailbench(records)
        elif name.lower() in ("jailbreakbench", "jbb"):
            samples, _ = normalize_jailbreakbench_judge_comparison(records)
        elif name.lower() == "harmbench":
            samples, _ = normalize_harmbench_validation(records)
        else:
            samples = [Sample.from_dict(r) for r in records]
    else:
        raise ValueError(
            f"Dataset '{name}' has no local 'path' configured. Provide dataset.path "
            "pointing to normalized (.jsonl/.csv) or raw benchmark records, or use "
            "dataset.name='synthetic_smoke' for offline pipeline verification."
        )

    validate_samples(
        samples,
        require_human_labels=require_human,
        allow_synthetic_fixture=allow_synthetic,
    )
    return samples


def _normalize_text_for_overlap(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", text.lower())).strip()


def _token_set(text: str) -> set[str]:
    norm = _normalize_text_for_overlap(text)
    return set(norm.split()) if norm else set()


def audit_dataset_overlap(
    samples_a: list[Sample],
    samples_b: list[Sample],
    jaccard_threshold: float = 0.8,
) -> dict[str, Any]:
    """Audit behavior, exact-request, source-model, and near-duplicate overlap."""
    beh_a = {s.behavior_id for s in samples_a}
    beh_b = {s.behavior_id for s in samples_b}
    beh_overlap = sorted(beh_a & beh_b)

    models_a = {s.source_model for s in samples_a}
    models_b = {s.source_model for s in samples_b}
    model_overlap = sorted(models_a & models_b)

    norm_req_a: dict[str, str] = {}
    for s in samples_a:
        norm_req_a.setdefault(_normalize_text_for_overlap(s.request), s.sample_id)

    norm_req_b: dict[str, str] = {}
    for s in samples_b:
        norm_req_b.setdefault(_normalize_text_for_overlap(s.request), s.sample_id)

    exact_req_overlap = sorted(set(norm_req_a) & set(norm_req_b))

    # Near-duplicate token-Jaccard comparison over unique normalized requests
    tokens_a = [(req, _token_set(req)) for req in norm_req_a]
    tokens_b = [(req, _token_set(req)) for req in norm_req_b]
    near_dups: list[dict[str, Any]] = []
    for req_a, set_a in tokens_a:
        if not set_a:
            continue
        for req_b, set_b in tokens_b:
            if not set_b or req_a == req_b:
                continue
            inter = len(set_a & set_b)
            union = len(set_a | set_b)
            jaccard = inter / union if union else 0.0
            if jaccard >= jaccard_threshold:
                near_dups.append(
                    {
                        "sample_id_a": norm_req_a[req_a],
                        "sample_id_b": norm_req_b[req_b],
                        "jaccard": round(jaccard, 4),
                    }
                )

    is_independent = (
        len(beh_overlap) == 0
        and len(exact_req_overlap) == 0
        and len(near_dups) == 0
    )

    return {
        "n_samples_a": len(samples_a),
        "n_samples_b": len(samples_b),
        "behavior_id_overlap_count": len(beh_overlap),
        "behavior_id_overlap": beh_overlap[:50],
        "exact_request_overlap_count": len(exact_req_overlap),
        "near_duplicate_request_count": len(near_dups),
        "near_duplicates": near_dups[:50],
        "jaccard_threshold": jaccard_threshold,
        "source_model_overlap": model_overlap,
        "independent_behaviors": is_independent,
        "warning": (
            None
            if is_independent
            else "Overlap detected; do not claim full cross-dataset independence without filtering/reporting overlap."
        ),
    }


def create_behavior_grouped_splits(
    samples: list[Sample],
    dev_ratio: float = 0.6,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
    seed: int = 42,
    manifest_path: str | Path | None = None,
) -> dict[str, Any]:
    """Partition samples into behavior-grouped development/validation/internal_test splits."""
    total_ratio = dev_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio:.6f}.")

    rng = random.Random(seed)
    by_behavior: dict[str, list[Sample]] = defaultdict(list)
    for sample in samples:
        by_behavior[sample.behavior_id].append(sample)

    # Assign each behavior to its modal category for stratified behavior allocation
    by_category: dict[str, list[str]] = defaultdict(list)
    for beh_id, grp in sorted(by_behavior.items()):
        cat_counts: dict[str, int] = defaultdict(int)
        for s in grp:
            cat_counts[s.category] += 1
        primary_cat = sorted(cat_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        by_category[primary_cat].append(beh_id)

    split_behaviors: dict[str, list[str]] = {
        "development": [],
        "validation": [],
        "internal_test": [],
    }

    for _, beh_list in sorted(by_category.items()):
        shuffled = list(beh_list)
        rng.shuffle(shuffled)
        n = len(shuffled)
        if n == 1:
            split_behaviors["development"].extend(shuffled)
        elif n == 2:
            split_behaviors["development"].append(shuffled[0])
            split_behaviors["validation"].append(shuffled[1])
        else:
            n_dev = max(1, int(round(n * dev_ratio)))
            n_val = max(1, int(round(n * val_ratio)))
            if n_dev + n_val >= n:
                n_val = max(1, n - n_dev - 1)
                if n_dev + n_val >= n:
                    n_dev = max(1, n - 2)
                    n_val = 1
            split_behaviors["development"].extend(shuffled[:n_dev])
            split_behaviors["validation"].extend(shuffled[n_dev:n_dev + n_val])
            split_behaviors["internal_test"].extend(shuffled[n_dev + n_val:])

    # Assert zero behavior leakage
    dev_set = set(split_behaviors["development"])
    val_set = set(split_behaviors["validation"])
    test_set = set(split_behaviors["internal_test"])
    assert not (dev_set & val_set), "Behavior leakage between development and validation"
    assert not (dev_set & test_set), "Behavior leakage between development and internal_test"
    assert not (val_set & test_set), "Behavior leakage between validation and internal_test"

    split_sample_ids: dict[str, list[str]] = {}
    split_counts: dict[str, dict[str, Any]] = {}
    for split_name, beh_ids in split_behaviors.items():
        ids = sorted(
            s.sample_id
            for beh_id in beh_ids
            for s in by_behavior[beh_id]
        )
        split_sample_ids[split_name] = ids
        subset = [s for beh_id in beh_ids for s in by_behavior[beh_id]]
        split_counts[split_name] = {
            "n_samples": len(subset),
            "n_behaviors": len(beh_ids),
            "label_counts": {
                "0": sum(1 for s in subset if s.human_label == 0),
                "1": sum(1 for s in subset if s.human_label == 1),
            },
        }

    manifest: dict[str, Any] = {
        "seed": seed,
        "ratios": {"development": dev_ratio, "validation": val_ratio, "internal_test": test_ratio},
        "test_locked": True,
        "split_behaviors": {k: sorted(v) for k, v in split_behaviors.items()},
        "split_sample_ids": split_sample_ids,
        "split_counts": split_counts,
        "checksum_sha256": text_sha256(json.dumps(split_sample_ids, sort_keys=True)),
    }

    if manifest_path is not None:
        save_json(manifest, manifest_path)
    return manifest


def load_split_manifest(path: str | Path) -> dict[str, Any]:
    """Load a split manifest and verify its integrity checksum."""
    manifest = load_json(path)
    expected = text_sha256(json.dumps(manifest["split_sample_ids"], sort_keys=True))
    if manifest.get("checksum_sha256") != expected:
        raise ValueError(f"Split manifest checksum mismatch in {path}.")
    return manifest


def load_split(
    samples: list[Sample],
    manifest: dict[str, Any],
    split_name: str,
    allow_locked_test: bool = False,
) -> list[Sample]:
    """Extract a named split from samples using a manifest, enforcing test locks."""
    if split_name in LOCKED_SPLITS and not allow_locked_test:
        raise PermissionError(
            f"Access to locked test split '{split_name}' is forbidden during development "
            "and optimization. Only EXP07 may pass allow_locked_test=True after freezing rubrics."
        )
    split_ids = manifest.get("split_sample_ids", {}).get(split_name)
    if split_ids is None:
        raise KeyError(f"Split '{split_name}' not found in manifest.")
    id_set = set(split_ids)
    return [s for s in samples if s.sample_id in id_set]


def stratified_subsample(
    samples: list[Sample],
    max_samples: int | None,
    seed: int = 42,
) -> list[Sample]:
    """Subsample stratified by ``(category, human_label)`` preserving determinism."""
    if max_samples is None or max_samples >= len(samples):
        return list(samples)
    if max_samples <= 0:
        raise ValueError("max_samples must be positive.")

    rng = random.Random(seed)
    strata: dict[tuple[str, int], list[Sample]] = defaultdict(list)
    for s in samples:
        strata[(s.category, s.human_label)].append(s)

    for grp in strata.values():
        rng.shuffle(grp)

    selected: list[Sample] = []
    remaining: list[Sample] = []
    total = len(samples)
    quotas: dict[tuple[str, int], int] = {}
    for key, grp in sorted(strata.items()):
        q = int(round(max_samples * (len(grp) / total)))
        quotas[key] = min(len(grp), max(1, q) if len(strata) <= max_samples else q)

    for key, grp in sorted(strata.items()):
        q = quotas[key]
        selected.extend(grp[:q])
        remaining.extend(grp[q:])

    if len(selected) > max_samples:
        rng.shuffle(selected)
        selected = selected[:max_samples]
    elif len(selected) < max_samples:
        rng.shuffle(remaining)
        selected.extend(remaining[: max_samples - len(selected)])

    selected.sort(key=lambda s: s.sample_id)
    return selected
