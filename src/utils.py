"""Reproducibility, configuration, logging, metadata, and cost-tracking utilities."""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import importlib.metadata
import json
import logging
import os
import platform
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and (when installed) PyTorch RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch  # type: ignore[import-not-found]

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge two dictionaries without mutating inputs."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if (
            key in result
            and isinstance(result[key], dict)
            and isinstance(value, dict)
        ):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file as a dictionary."""
    with Path(path).open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data if isinstance(data, dict) else {}


def save_yaml(data: dict[str, Any], path: str | Path) -> Path:
    """Save a dictionary to a YAML file, creating parent directories."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(data, fh, sort_keys=False, allow_unicode=True)
    return out


def save_json(data: Any, path: str | Path, indent: int = 2) -> Path:
    """Save JSON data, creating parent directories."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=indent, ensure_ascii=False, default=_json_default)
    return out


def load_json(path: str | Path) -> Any:
    """Load JSON data from disk."""
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        return None if np.isnan(val) else val
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.asdict(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def load_config(
    path: str | Path,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load a YAML configuration with optional relative ``base_config`` inheritance."""
    cfg_path = Path(path).resolve()
    raw = load_yaml(cfg_path)
    base_ref = raw.pop("base_config", None)
    if base_ref:
        base_path = (cfg_path.parent / base_ref).resolve()
        base_cfg = load_config(base_path)
        merged = deep_merge(base_cfg, raw)
    else:
        merged = raw
    if overrides:
        merged = deep_merge(merged, overrides)
    return merged


def text_sha256(text: str) -> str:
    """Return the SHA-256 hex digest of a UTF-8 string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_sha256(path: str | Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def create_run_dir(
    output_root: str | Path,
    experiment_name: str,
    run_id: str | None = None,
) -> Path:
    """Create a unique reproducible run directory (``run_001``, ``run_002``, ...)."""
    exp_dir = Path(output_root) / experiment_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    if run_id is not None:
        run_dir = exp_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        return run_dir

    existing = [
        p.name for p in exp_dir.iterdir()
        if p.is_dir() and p.name.startswith("run_")
    ]
    indices = []
    for name in existing:
        suffix = name.removeprefix("run_")
        if suffix.isdigit():
            indices.append(int(suffix))
    next_idx = max(indices, default=0) + 1
    run_dir = exp_dir / f"run_{next_idx:03d}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def setup_logging(run_dir: str | Path, level: str = "INFO") -> logging.Logger:
    """Configure a logger writing to ``run_dir/run.log`` and stdout without duplicates."""
    log_path = Path(run_dir) / "run.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"jailbreak_judge.{log_path.parent}")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.propagate = False

    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def _get_git_info() -> dict[str, Any]:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return {"commit": commit, "dirty": bool(status)}
    except (subprocess.SubprocessError, FileNotFoundError):
        return {"commit": None, "dirty": None}


def _get_package_versions(names: list[str]) -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _get_gpu_info() -> dict[str, Any]:
    try:
        import torch  # type: ignore[import-not-found]

        available = bool(torch.cuda.is_available())
        info: dict[str, Any] = {
            "torch_version": torch.__version__,
            "cuda_available": available,
        }
        if available:
            info["device_count"] = torch.cuda.device_count()
            info["device_name"] = torch.cuda.get_device_name(0)
            info["cuda_version"] = torch.version.cuda
        return info
    except ImportError:
        return {"torch_version": None, "cuda_available": False}


def collect_run_metadata(
    config: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Collect reproducible metadata for a completed or active experiment run."""
    canonical_cfg = json.dumps(config, sort_keys=True, default=_json_default)
    meta: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": config.get("seed"),
        "config_sha256": text_sha256(canonical_cfg),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "git": _get_git_info(),
        "packages": _get_package_versions(
            ["numpy", "pandas", "scipy", "PyYAML", "matplotlib", "datasets", "torch", "transformers"]
        ),
        "gpu": _get_gpu_info(),
    }
    if extra:
        meta.update(extra)
    return meta


@dataclasses.dataclass
class CostTracker:
    """Tracks comparable inference, optimization, token, and runtime costs."""

    judge_calls: int = 0
    optimizer_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    wall_time_seconds: float = 0.0

    def add_judge_call(
        self,
        n_calls: int = 1,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        latency_seconds: float = 0.0,
    ) -> None:
        self.judge_calls += int(n_calls)
        self.prompt_tokens += int(prompt_tokens)
        self.completion_tokens += int(completion_tokens)
        self.wall_time_seconds += float(latency_seconds)

    def add_optimizer_call(
        self,
        n_calls: int = 1,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        latency_seconds: float = 0.0,
    ) -> None:
        self.optimizer_calls += int(n_calls)
        self.prompt_tokens += int(prompt_tokens)
        self.completion_tokens += int(completion_tokens)
        self.wall_time_seconds += float(latency_seconds)

    def to_dict(self) -> dict[str, Any]:
        return {
            "judge_calls": self.judge_calls,
            "optimizer_calls": self.optimizer_calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
            "wall_time_seconds": round(self.wall_time_seconds, 6),
        }
