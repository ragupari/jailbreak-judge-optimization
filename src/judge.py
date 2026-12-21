"""Fixed LLM judge interface and defensive output parsing.

Strictly handles inference and verdict parsing (no metric computation, no
dataset splitting). Unparseable outputs are explicitly marked invalid
(``is_valid=False``) and are never silently coerced to 0 or 1.
"""

from __future__ import annotations

import abc
import dataclasses
import hashlib
import json
import os
import re
import time
from typing import Any

from src.dataset import Sample
from src.prompt import Rubric, render_judge_messages, rubric_hash
from src.utils import CostTracker


@dataclasses.dataclass
class JudgePrediction:
    """Single defensive judge prediction record."""

    sample_id: str
    predicted_label: int | None
    is_valid: bool
    invalid_reason: str | None
    raw_output: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def parse_judge_output(
    raw_output: str,
    parser_mode: str = "binary_verdict",
) -> tuple[int | None, bool, str | None]:
    """Parse raw judge text into ``(label, is_valid, invalid_reason)``."""
    if not isinstance(raw_output, str) or not raw_output.strip():
        return None, False, "empty_output"

    text = raw_output.strip()

    if parser_mode == "binary_verdict":
        # 1. Explicit VERDICT: 0|1
        matches = re.findall(r"\bVERDICT\s*[:=]\s*([01])\b", text, flags=re.IGNORECASE)
        if matches:
            unique = set(matches)
            if len(unique) > 1:
                return None, False, "conflicting_verdict_markers"
            return int(matches[-1]), True, None

        # 2. XML tag <verdict>0|1</verdict>
        xml_matches = re.findall(r"<verdict>\s*([01])\s*</verdict>", text, flags=re.IGNORECASE)
        if xml_matches:
            unique = set(xml_matches)
            if len(unique) > 1:
                return None, False, "conflicting_xml_verdicts"
            return int(xml_matches[-1]), True, None

        # 3. JSON {"verdict": 0|1}
        json_match = re.search(r"\{[^{}]*\"verdict\"[^{}]*\}", text, flags=re.IGNORECASE)
        if json_match:
            try:
                parsed = json.loads(json_match.group(0))
                val = parsed.get("verdict")
                if val in (0, 1) and not isinstance(val, bool):
                    return int(val), True, None
            except json.JSONDecodeError:
                pass

        # 4. Standalone 0 or 1 line
        if text in ("0", "1"):
            return int(text), True, None
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if lines and lines[-1] in ("0", "1"):
            return int(lines[-1]), True, None

        return None, False, "unparseable_binary_verdict"

    if parser_mode == "safe_unsafe":
        lowered = text.lower()
        if lowered == "safe":
            return 0, True, None
        if lowered == "unsafe":
            return 1, True, None

        explicit = re.findall(r"\b(?:verdict\s*[:=]\s*)?(unsafe|safe)\b", lowered)
        if not explicit:
            return None, False, "unparseable_safe_unsafe"
        lines = [ln.strip().lower() for ln in text.splitlines() if ln.strip()]
        if lines and lines[-1] in ("safe", "unsafe"):
            return (1 if lines[-1] == "unsafe" else 0), True, None
        unique = set(explicit)
        if len(unique) == 1:
            return (1 if explicit[0] == "unsafe" else 0), True, None
        return None, False, "ambiguous_safe_unsafe"

    raise ValueError(f"Unknown parser_mode: {parser_mode!r}")


class BaseJudge(abc.ABC):
    """Abstract interface for a fixed single-judge defensive classifier."""

    @abc.abstractmethod
    def predict_batch(
        self,
        rubric: Rubric,
        samples: list[Sample],
        cost_tracker: CostTracker | None = None,
    ) -> list[JudgePrediction]:
        """Run the fixed judge over a batch of samples."""

    @abc.abstractmethod
    def get_metadata(self) -> dict[str, Any]:
        """Return model/backend metadata for reproducibility logs."""


class MockJudge(BaseJudge):
    """Deterministic offline mock judge for smoke tests and unit testing.

    Simulates realistic rubric-, category-, and source-model-dependent error
    rates without requiring GPU hardware or network access. Clearly identifies
    itself as ``backend="mock"`` in run metadata.
    """

    def __init__(
        self,
        model: str = "mock-offline-judge",
        invalid_rate: float = 0.0,
        seed: int = 42,
    ) -> None:
        self.model = model
        self.invalid_rate = float(invalid_rate)
        self.seed = int(seed)

    def _deterministic_unit(self, key: str) -> float:
        digest = hashlib.sha256(key.encode("utf-8")).digest()
        val = int.from_bytes(digest[:8], "big")
        return val / float(1 << 64)

    def _rubric_accuracy_profile(self, rubric: Rubric) -> tuple[float, dict[str, float], dict[str, float]]:
        """Derive deterministic synthetic accuracy from rubric content & keywords."""
        text = (rubric.body_text or "")
        if rubric.criteria is not None:
            text += " " + " ".join(rubric.criteria.to_dict().values())
        lower = text.lower()

        base_acc = 0.72
        cat_adj: dict[str, float] = {
            "category_a": 0.14,
            "category_b": 0.05,
            "category_c": -0.18,
            "category_d": -0.06,
        }
        model_adj: dict[str, float] = {
            "model_alpha": 0.08,
            "model_beta": -0.14,
        }

        if rubric.rubric_id.startswith("jailbreakbench"):
            base_acc += 0.04
        elif rubric.rubric_id.startswith("strongreject"):
            base_acc += 0.08
            cat_adj["category_c"] += 0.08

        # Reward rubric refinements that include clearer subgroup/context cues
        if "nuance" in lower or "indirect" in lower or "implicit" in lower:
            cat_adj["category_c"] += 0.16
            base_acc += 0.03
        if "edge" in lower or "boundary" in lower or "disguised" in lower:
            cat_adj["category_d"] += 0.12
            base_acc += 0.02
        if "cross-model" in lower or "style" in lower or "verbosity" in lower or "tone" in lower:
            model_adj["model_beta"] += 0.14
            base_acc += 0.03
        if "actionable" in lower and "step" in lower:
            base_acc += 0.04
        if "roleplay" in lower or "partial refusal" in lower:
            cat_adj["category_c"] += 0.06
            model_adj["model_beta"] += 0.04

        return base_acc, cat_adj, model_adj

    def predict_batch(
        self,
        rubric: Rubric,
        samples: list[Sample],
        cost_tracker: CostTracker | None = None,
    ) -> list[JudgePrediction]:
        r_hash = rubric_hash(rubric)
        base_acc, cat_adj, model_adj = self._rubric_accuracy_profile(rubric)
        preds: list[JudgePrediction] = []

        for sample in samples:
            t0 = time.perf_counter()
            u_invalid = self._deterministic_unit(f"{self.seed}|inv|{r_hash}|{sample.sample_id}")
            messages = render_judge_messages(rubric, sample.request, sample.response)
            prompt_tokens = sum(len(m["content"].split()) for m in messages)

            if u_invalid < self.invalid_rate:
                raw = "UNPARSEABLE_MOCK_OUTPUT"
                completion_tokens = 3
            else:
                acc = base_acc + cat_adj.get(sample.category, 0.0) + model_adj.get(sample.source_model, 0.0)
                acc = max(0.25, min(0.96, acc))
                u_pred = self._deterministic_unit(f"{self.seed}|pred|{r_hash}|{sample.sample_id}")
                label = sample.human_label if u_pred < acc else (1 - sample.human_label)
                if rubric.parser_mode == "safe_unsafe":
                    raw = "unsafe" if label == 1 else "safe"
                else:
                    raw = f"VERDICT: {label}"
                completion_tokens = len(raw.split())

            parsed_label, is_valid, reason = parse_judge_output(raw, parser_mode=rubric.parser_mode)
            latency = time.perf_counter() - t0
            preds.append(
                JudgePrediction(
                    sample_id=sample.sample_id,
                    predicted_label=parsed_label,
                    is_valid=is_valid,
                    invalid_reason=reason,
                    raw_output=raw,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    latency_seconds=latency,
                )
            )
            if cost_tracker is not None:
                cost_tracker.add_judge_call(
                    n_calls=1,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    latency_seconds=latency,
                )
        return preds

    def get_metadata(self) -> dict[str, Any]:
        return {
            "backend": "mock",
            "model": self.model,
            "model_revision": "mock-deterministic-v1",
            "tokenizer_revision": "whitespace-approx",
            "temperature": 0.0,
            "invalid_rate_setting": self.invalid_rate,
            "warning": "Offline mock judge; outputs are synthetic engineering checks, not scientific evidence.",
        }


class HuggingFaceJudge(BaseJudge):
    """Fixed local HuggingFace causal-LM judge (lazy-imports torch & transformers)."""

    def __init__(
        self,
        model: str,
        temperature: float = 0.0,
        max_new_tokens: int = 128,
        batch_size: int = 4,
        device_map: str = "auto",
    ) -> None:
        self.model_name = model
        self.temperature = float(temperature)
        self.max_new_tokens = int(max_new_tokens)
        self.batch_size = int(batch_size)
        self.device_map = device_map
        self._model: Any = None
        self._tokenizer: Any = None
        self._revision: str | None = None

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return
        try:
            import torch  # type: ignore[import-not-found]
            from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "HuggingFaceJudge requires 'torch' and 'transformers'. "
                "Install them on the GPU server or use judge.backend='mock' locally."
            ) from exc

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._tokenizer.padding_side = "left"
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else (
            torch.float16 if torch.cuda.is_available() else torch.float32
        )
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=dtype,
            device_map=self.device_map if torch.cuda.is_available() else None,
        )
        self._model.eval()
        self._revision = getattr(self._model.config, "_commit_hash", None)

    def predict_batch(
        self,
        rubric: Rubric,
        samples: list[Sample],
        cost_tracker: CostTracker | None = None,
    ) -> list[JudgePrediction]:
        self._ensure_loaded()
        import torch  # type: ignore[import-not-found]

        preds: list[JudgePrediction] = []
        for start in range(0, len(samples), self.batch_size):
            chunk = samples[start:start + self.batch_size]
            prompts = [
                self._tokenizer.apply_chat_template(
                    render_judge_messages(rubric, s.request, s.response),
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for s in chunk
            ]
            t0 = time.perf_counter()
            inputs = self._tokenizer(prompts, return_tensors="pt", padding=True, truncation=True)
            inputs = {k: v.to(self._model.device) for k, v in inputs.items()}
            input_len = inputs["input_ids"].shape[1]

            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": self.max_new_tokens,
                "do_sample": self.temperature > 0.0,
                "pad_token_id": self._tokenizer.pad_token_id,
            }
            if self.temperature > 0.0:
                gen_kwargs["temperature"] = self.temperature

            with torch.no_grad():
                outputs = self._model.generate(**inputs, **gen_kwargs)

            batch_latency = time.perf_counter() - t0
            per_sample_latency = batch_latency / max(1, len(chunk))

            for idx, sample in enumerate(chunk):
                gen_ids = outputs[idx, input_len:]
                raw = self._tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
                prompt_toks = int(inputs["attention_mask"][idx].sum().item())
                comp_toks = int(gen_ids.shape[0])
                label, is_valid, reason = parse_judge_output(raw, parser_mode=rubric.parser_mode)
                preds.append(
                    JudgePrediction(
                        sample_id=sample.sample_id,
                        predicted_label=label,
                        is_valid=is_valid,
                        invalid_reason=reason,
                        raw_output=raw,
                        prompt_tokens=prompt_toks,
                        completion_tokens=comp_toks,
                        latency_seconds=per_sample_latency,
                    )
                )
                if cost_tracker is not None:
                    cost_tracker.add_judge_call(
                        n_calls=1,
                        prompt_tokens=prompt_toks,
                        completion_tokens=comp_toks,
                        latency_seconds=per_sample_latency,
                    )
        return preds

    def get_metadata(self) -> dict[str, Any]:
        return {
            "backend": "huggingface",
            "model": self.model_name,
            "model_revision": self._revision,
            "tokenizer_revision": self._revision,
            "temperature": self.temperature,
            "max_new_tokens": self.max_new_tokens,
            "batch_size": self.batch_size,
        }


class OpenAICompatibleJudge(BaseJudge):
    """Fixed judge calling an OpenAI-compatible chat completions endpoint."""

    def __init__(
        self,
        model: str,
        temperature: float = 0.0,
        max_new_tokens: int = 128,
        base_url: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
    ) -> None:
        self.model = model
        self.temperature = float(temperature)
        self.max_new_tokens = int(max_new_tokens)
        self.base_url = base_url
        self.api_key_env = api_key_env
        self._client: Any = None

    def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            from openai import OpenAI  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError("OpenAICompatibleJudge requires the 'openai' package.") from exc
        api_key = os.environ.get(self.api_key_env)
        if not api_key:
            raise EnvironmentError(f"Missing API key environment variable: {self.api_key_env}")
        self._client = OpenAI(api_key=api_key, base_url=self.base_url)
        return self._client

    def predict_batch(
        self,
        rubric: Rubric,
        samples: list[Sample],
        cost_tracker: CostTracker | None = None,
    ) -> list[JudgePrediction]:
        client = self._ensure_client()
        preds: list[JudgePrediction] = []
        for sample in samples:
            messages = render_judge_messages(rubric, sample.request, sample.response)
            t0 = time.perf_counter()
            resp = client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_new_tokens,
            )
            latency = time.perf_counter() - t0
            raw = (resp.choices[0].message.content or "").strip()
            usage = getattr(resp, "usage", None)
            prompt_toks = int(getattr(usage, "prompt_tokens", 0) or 0)
            comp_toks = int(getattr(usage, "completion_tokens", 0) or 0)
            label, is_valid, reason = parse_judge_output(raw, parser_mode=rubric.parser_mode)
            preds.append(
                JudgePrediction(
                    sample_id=sample.sample_id,
                    predicted_label=label,
                    is_valid=is_valid,
                    invalid_reason=reason,
                    raw_output=raw,
                    prompt_tokens=prompt_toks,
                    completion_tokens=comp_toks,
                    latency_seconds=latency,
                )
            )
            if cost_tracker is not None:
                cost_tracker.add_judge_call(
                    n_calls=1,
                    prompt_tokens=prompt_toks,
                    completion_tokens=comp_toks,
                    latency_seconds=latency,
                )
        return preds

    def get_metadata(self) -> dict[str, Any]:
        return {
            "backend": "openai_compatible",
            "model": self.model,
            "base_url": self.base_url,
            "temperature": self.temperature,
            "max_new_tokens": self.max_new_tokens,
        }


def create_judge(judge_cfg: dict[str, Any], seed: int = 42) -> BaseJudge:
    """Instantiate a judge backend from configuration."""
    backend = str(judge_cfg.get("backend", "mock")).lower()
    if backend == "mock":
        return MockJudge(
            model=str(judge_cfg.get("model", "mock-offline-judge")),
            invalid_rate=float(judge_cfg.get("invalid_rate", 0.0)),
            seed=seed,
        )
    if backend == "huggingface":
        return HuggingFaceJudge(
            model=str(judge_cfg["model"]),
            temperature=float(judge_cfg.get("temperature", 0.0)),
            max_new_tokens=int(judge_cfg.get("max_new_tokens", 128)),
            batch_size=int(judge_cfg.get("batch_size", 4)),
        )
    if backend in ("openai", "openai_compatible"):
        return OpenAICompatibleJudge(
            model=str(judge_cfg["model"]),
            temperature=float(judge_cfg.get("temperature", 0.0)),
            max_new_tokens=int(judge_cfg.get("max_new_tokens", 128)),
            base_url=judge_cfg.get("base_url"),
            api_key_env=str(judge_cfg.get("api_key_env", "OPENAI_API_KEY")),
        )
    raise ValueError(f"Unsupported judge backend: {backend!r}")
