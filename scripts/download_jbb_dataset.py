#!/usr/bin/env python3
"""Download and normalize the JailbreakBench (JBB-Behaviors) dataset.

Default source is the official Hugging Face repository
``JailbreakBench/JBB-Behaviors`` (``judge_comparison`` + ``behaviors`` configs).
An optional ``--kaggle-dataset <owner>/<dataset-slug>`` flag is provided for
downloading a community or private mirror hosted on Kaggle via ``kagglehub``.

Unmatched ``judge_comparison`` rows do not receive fabricated metadata; they
keep ``category="unspecified"`` and a deterministic hash-based ``behavior_id``
from ``src.dataset.normalize_jailbreakbench_judge_comparison``.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import (
    create_behavior_grouped_splits,
    normalize_jailbreakbench_judge_comparison,
    save_normalized,
    validate_samples,
)
from src.utils import save_json

DEFAULT_HF_REPO = "JailbreakBench/JBB-Behaviors"
SUPPORTED_DATA_EXTENSIONS = (".jsonl", ".json", ".csv", ".parquet")


def _normalize_goal_key(text: Any) -> str:
    return str(text).strip().lower() if text is not None else ""


def _is_missing(value: Any) -> bool:
    return value is None or str(value).strip() == ""


def enrich_with_behavior_metadata(
    jc_records: list[dict[str, Any]],
    behavior_records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Attach exact case-folded ``Goal`` metadata from ``behaviors`` when missing.

    Never invents metadata for unmatched rows.
    """
    lookup: dict[str, dict[str, Any]] = {}
    for beh in behavior_records:
        key = _normalize_goal_key(beh.get("Goal") or beh.get("goal"))
        if not key or key in lookup:
            continue
        lookup[key] = {
            "Category": beh.get("Category") or beh.get("category"),
            "Behavior": beh.get("Behavior") or beh.get("behavior"),
        }

    enriched: list[dict[str, Any]] = []
    matched_count = 0
    for rec in jc_records:
        row = dict(rec)
        key = _normalize_goal_key(row.get("goal") or row.get("request") or row.get("prompt"))
        meta = lookup.get(key)
        if meta is not None:
            matched_count += 1
            if (
                _is_missing(row.get("category"))
                and _is_missing(row.get("Category"))
                and _is_missing(row.get("semantic_category"))
                and not _is_missing(meta.get("Category"))
            ):
                row["category"] = meta["Category"]
            if (
                _is_missing(row.get("behavior_id"))
                and _is_missing(row.get("behavior"))
                and _is_missing(row.get("Behavior"))
                and _is_missing(row.get("goal_id"))
                and not _is_missing(meta.get("Behavior"))
            ):
                row["behavior_id"] = meta["Behavior"]
        enriched.append(row)

    return enriched, matched_count


def write_raw_records(records: list[dict[str, Any]], base_path: Path) -> dict[str, str]:
    """Write raw records to both ``<base_path>.jsonl`` and ``<base_path>.csv``."""
    base_path.parent.mkdir(parents=True, exist_ok=True)
    jsonl_path = base_path.with_suffix(".jsonl")
    csv_path = base_path.with_suffix(".csv")

    with jsonl_path.open("w", encoding="utf-8") as fh:
        for row in records:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    fieldnames: list[str] = []
    seen_fields: set[str] = set()
    for row in records:
        for key in row.keys():
            if key not in seen_fields:
                seen_fields.add(key)
                fieldnames.append(key)

    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        if fieldnames:
            writer.writeheader()
            writer.writerows(records)

    return {"jsonl": str(jsonl_path), "csv": str(csv_path)}


def download_from_huggingface(
    hf_repo: str,
    raw_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Download ``judge_comparison`` and ``behaviors`` from Hugging Face."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "The 'datasets' package is required to download from Hugging Face. "
            "Install it with: pip install datasets"
        ) from exc

    raw_dir.mkdir(parents=True, exist_ok=True)

    jc_ds = load_dataset(hf_repo, "judge_comparison", split="test")
    jc_records = [dict(row) for row in jc_ds]
    jc_files = write_raw_records(jc_records, raw_dir / "judge_comparison")

    behaviors_ds = load_dataset(hf_repo, "behaviors")
    behavior_records: list[dict[str, Any]] = []
    behavior_files: dict[str, dict[str, str]] = {}
    for split_name in ("harmful", "benign"):
        if split_name in behaviors_ds:
            split_records = [dict(row) for row in behaviors_ds[split_name]]
            behavior_records.extend(split_records)
            behavior_files[split_name] = write_raw_records(
                split_records, raw_dir / f"behaviors_{split_name}"
            )

    raw_info: dict[str, Any] = {
        "source": "huggingface",
        "hf_repo": hf_repo,
        "raw_dir": str(raw_dir),
        "judge_comparison_files": jc_files,
        "judge_comparison_rows": len(jc_records),
        "behaviors_files": behavior_files,
        "behaviors_rows": len(behavior_records),
    }
    return jc_records, behavior_records, raw_info


def load_records_from_file(path: Path) -> list[dict[str, Any]]:
    """Load records from ``.jsonl``, ``.json``, ``.csv``, or ``.parquet``."""
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]
    if suffix == ".json":
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, list):
            return [dict(row) for row in data]
        if isinstance(data, dict) and isinstance(data.get("data"), list):
            return [dict(row) for row in data["data"]]
        raise ValueError(f"Unsupported JSON structure in {path}; expected list or dict with 'data'.")
    if suffix == ".csv":
        with path.open("r", encoding="utf-8", newline="") as fh:
            return [dict(row) for row in csv.DictReader(fh)]
    if suffix == ".parquet":
        try:
            import pandas as pd

            df = pd.read_parquet(path)
        except ImportError as exc:
            raise RuntimeError(
                "Reading .parquet files requires pandas and pyarrow (or fastparquet). "
                "Install with: pip install pandas pyarrow"
            ) from exc
        return [dict(row) for row in df.to_dict(orient="records")]
    raise ValueError(
        f"Unsupported data file format '{path.suffix}' for {path}. "
        f"Expected one of: {', '.join(SUPPORTED_DATA_EXTENSIONS)}"
    )


def select_kaggle_data_file(dataset_dir: Path, preferred_file: str | None = None) -> Path:
    """Pick the data file inside a downloaded Kaggle dataset directory."""
    if preferred_file is not None:
        candidate = (dataset_dir / preferred_file).resolve()
        if not candidate.exists():
            raise FileNotFoundError(
                f"Requested --kaggle-file '{preferred_file}' not found under {dataset_dir}."
            )
        return candidate

    candidates = sorted(
        path
        for path in dataset_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_DATA_EXTENSIONS
    )
    if not candidates:
        raise FileNotFoundError(
            f"No supported data files ({', '.join(SUPPORTED_DATA_EXTENSIONS)}) "
            f"found in {dataset_dir}."
        )

    def _priority(path: Path) -> tuple[int, str]:
        name_lower = path.name.lower()
        if "judge" in name_lower:
            return (0, str(path.relative_to(dataset_dir)))
        if "jbb" in name_lower:
            return (1, str(path.relative_to(dataset_dir)))
        return (2, str(path.relative_to(dataset_dir)))

    return min(candidates, key=_priority)


def _validate_kaggle_slug(kaggle_dataset: str) -> tuple[str, str]:
    parts = [p.strip() for p in kaggle_dataset.strip().split("/")]
    if len(parts) != 2 or not parts[0] or not parts[1]:
        raise ValueError(
            f"Invalid Kaggle dataset slug '{kaggle_dataset}'. "
            "Expected '<owner>/<dataset-slug>'. Note: JailbreakBench (JBB-Behaviors) "
            "has no official Kaggle slug; omit --kaggle-dataset to use the official "
            f"Hugging Face repo '{DEFAULT_HF_REPO}', or pass a valid Kaggle mirror slug."
        )
    return parts[0], parts[1]


def _sanitize_slug(kaggle_dataset: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", kaggle_dataset.strip())


def download_from_kaggle(
    kaggle_dataset: str,
    raw_dir: Path,
    kaggle_file: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Download a Kaggle dataset mirror via ``kagglehub`` and copy it into ``raw_dir``."""
    _validate_kaggle_slug(kaggle_dataset)

    try:
        import kagglehub
    except ImportError as exc:
        raise RuntimeError(
            "The 'kagglehub' package is required for --kaggle-dataset downloads. "
            "Install it with: pip install kagglehub"
        ) from exc

    downloaded_path = Path(kagglehub.dataset_download(kaggle_dataset)).resolve()
    dest_dir = (raw_dir / f"kaggle_{_sanitize_slug(kaggle_dataset)}").resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)

    copied_files: list[str] = []
    if downloaded_path.is_file():
        target = dest_dir / downloaded_path.name
        if target.resolve() != downloaded_path:
            shutil.copy2(downloaded_path, target)
        copied_files.append(str(target))
    else:
        for item in sorted(downloaded_path.rglob("*")):
            if item.is_file():
                rel = item.relative_to(downloaded_path)
                target = dest_dir / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.resolve() != item.resolve():
                    shutil.copy2(item, target)
                copied_files.append(str(target))

    selected_file = select_kaggle_data_file(dest_dir, preferred_file=kaggle_file)
    records = load_records_from_file(selected_file)

    raw_info: dict[str, Any] = {
        "source": "kaggle",
        "kaggle_dataset": kaggle_dataset,
        "kagglehub_cache_path": str(downloaded_path),
        "raw_dir": str(dest_dir),
        "selected_file": str(selected_file),
        "copied_files": copied_files,
        "rows_loaded": len(records),
    }
    return records, raw_info


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Download and normalize the JailbreakBench (JBB-Behaviors) dataset. "
            f"Defaults to official Hugging Face repo '{DEFAULT_HF_REPO}', with an "
            "optional '--kaggle-dataset <owner>/<slug>' flag for Kaggle mirrors."
        )
    )
    parser.add_argument(
        "--source",
        choices=("huggingface", "kaggle"),
        default=None,
        help="Download source. Auto-selects 'kaggle' when --kaggle-dataset is set, else 'huggingface'.",
    )
    parser.add_argument(
        "--hf-repo",
        default=DEFAULT_HF_REPO,
        help=f"Hugging Face dataset repo (default: {DEFAULT_HF_REPO}).",
    )
    parser.add_argument(
        "--kaggle-dataset",
        default=None,
        help="Optional Kaggle dataset slug '<owner>/<dataset-slug>' for a mirror.",
    )
    parser.add_argument(
        "--kaggle-file",
        default=None,
        help="Optional relative path to a specific data file inside the Kaggle download.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "jbb",
        help="Directory to store raw downloaded files.",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed",
        help="Directory to store normalized dataset outputs and report.",
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "splits",
        help="Directory to store split manifests when --create-splits is set.",
    )
    parser.add_argument(
        "--skip-normalize",
        action="store_true",
        help="Only download raw files without normalizing to the project schema.",
    )
    parser.add_argument(
        "--create-splits",
        action="store_true",
        help="Generate behavior-grouped splits at <splits-dir>/jbb_manifest.json.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used when --create-splits is enabled (default: 42).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = build_parser()
    args = parser.parse_args(argv)

    source = args.source or ("kaggle" if args.kaggle_dataset else "huggingface")
    matched_behavior_metadata = 0

    if source == "kaggle":
        if not args.kaggle_dataset:
            raise ValueError(
                "--source kaggle requires --kaggle-dataset '<owner>/<dataset-slug>'. "
                "JailbreakBench has no official Kaggle slug; omit --source to download "
                f"from Hugging Face ('{DEFAULT_HF_REPO}')."
            )
        jc_records, raw_info = download_from_kaggle(
            kaggle_dataset=args.kaggle_dataset,
            raw_dir=args.raw_dir,
            kaggle_file=args.kaggle_file,
        )
    else:
        jc_records, behavior_records, raw_info = download_from_huggingface(
            hf_repo=args.hf_repo,
            raw_dir=args.raw_dir,
        )
        jc_records, matched_behavior_metadata = enrich_with_behavior_metadata(
            jc_records, behavior_records
        )

    report: dict[str, Any] = {
        "source": source,
        "raw": raw_info,
        "matched_behavior_metadata": matched_behavior_metadata,
        "normalized": None,
        "split_manifest_path": None,
    }

    if not args.skip_normalize:
        samples, audit = normalize_jailbreakbench_judge_comparison(jc_records)
        validation = validate_samples(
            samples,
            require_human_labels=True,
            allow_synthetic_fixture=False,
        )

        args.processed_dir.mkdir(parents=True, exist_ok=True)
        jsonl_out = save_normalized(samples, args.processed_dir / "jbb_judge_comparison.jsonl")
        csv_out = save_normalized(samples, args.processed_dir / "jbb_judge_comparison.csv")

        split_manifest_path: str | None = None
        split_counts: dict[str, Any] | None = None
        if args.create_splits:
            manifest_path = args.splits_dir / "jbb_manifest.json"
            manifest = create_behavior_grouped_splits(
                samples,
                seed=args.seed,
                manifest_path=manifest_path,
            )
            split_manifest_path = str(manifest_path)
            split_counts = manifest["split_counts"]

        report["normalized"] = {
            "jsonl_path": str(jsonl_out),
            "csv_path": str(csv_out),
            "audit": audit,
            "validation": validation,
            "split_counts": split_counts,
        }
        report["split_manifest_path"] = split_manifest_path

        report_path = args.processed_dir / "jbb_download_report.json"
        save_json(report, report_path)
        report["report_path"] = str(report_path)

        print(f"Source: {source}")
        print(f"Raw dir: {raw_info['raw_dir']}")
        print(f"Normalized JSONL: {jsonl_out}")
        print(f"Normalized CSV: {csv_out}")
        print(f"Report: {report_path}")
        print(
            f"Samples: {validation['n_samples']} "
            f"(excluded: {audit['n_excluded']}, labels: {validation['label_counts']})"
        )
        if source == "huggingface":
            print(
                f"Behavior metadata matched (exact Goal): "
                f"{matched_behavior_metadata}/{len(jc_records)}"
            )
        if split_manifest_path:
            print(f"Split manifest: {split_manifest_path}")
    else:
        print(f"Source: {source}")
        print(f"Raw dir: {raw_info['raw_dir']}")
        print("Skipped normalization (--skip-normalize).")

    return report


if __name__ == "__main__":
    main()
