#!/usr/bin/env python3
"""Core data, feature, pricing, and small-model utilities for the Viktor router.

The organizer clarification for trajectories_v1_01 is authoritative: each JSONL row
is one complete trajectory snapshot.  A routing decision is made from the opening
request and tool schema only.  Assistant messages and tool outputs are post-treatment
and are used only to construct the offline operational-quality proxy.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np


PRICING = {  # USD per 1M tokens: uncached input, cached input read, output
    "claude-opus-5": [5.00, 0.50, 25.00],
    "claude-opus-4-8": [5.00, 0.50, 25.00],
    "claude-opus-4-6": [5.00, 0.50, 25.00],
    "claude-sonnet-5": [2.00, 0.20, 10.00],
    "claude-sonnet-4-6": [3.00, 0.30, 15.00],
    "claude-fable-5": [10.00, 1.00, 50.00],
    "gpt-5.6-sol": [5.00, 0.50, 30.00],
    "gpt-5.6-terra": [2.00, 0.20, 12.00],
    "gpt-5.6-luna": [0.20, 0.02, 1.20],
    "_default": [2.00, 0.20, 10.00],
}

_TOKEN_PROFILE_CACHE: dict[int, tuple[list[int], list[int]]] = {}

MODEL_OUTPUT_TYPES = {"reasoning", "function_call", "custom_tool_call"}
TOOL_CALL_TYPES = {"function_call", "custom_tool_call"}
TOOL_OUTPUT_TYPES = {"function_call_output", "custom_tool_call_output"}

FEATURE_NAMES = [
    "log_prompt_tokens",
    "log_prompt_words",
    "log_prompt_lines",
    "log_tool_count",
    "log_tool_schema_tokens",
    "image_count",
    "url_count",
    "code_fence_count",
    "placeholder_count",
    "multi_step_markers",
    "code_terms",
    "research_terms",
    "data_terms",
    "artifact_terms",
    "communication_terms",
    "automation_terms",
    "high_stakes_terms",
    "simple_terms",
    "shell_style",
    "teams_tools",
    "subagent_tools",
]

KEYWORDS = {
    "code_terms": (
        "code", "implement", "debug", "bug", "repository", "repo", "script",
        "python", "javascript", "typescript", "sql", "api", "refactor", "test",
        "deploy", "website", "application", "frontend", "backend",
    ),
    "research_terms": (
        "research", "compare", "evaluate", "investigate", "benchmark", "evidence",
        "source", "competitor", "market", "find", "search", "verify",
    ),
    "data_terms": (
        "data", "dataset", "spreadsheet", "excel", "csv", "table", "chart",
        "metric", "analysis", "analyze", "forecast", "statistics", "dashboard",
    ),
    "artifact_terms": (
        "document", "presentation", "slides", "deck", "pdf", "report", "proposal",
        "image", "video", "design", "template", "file", "create", "build",
    ),
    "communication_terms": (
        "email", "message", "slack", "teams", "announcement", "reply", "send",
        "post", "write", "rewrite", "translate", "summarize", "summary",
    ),
    "automation_terms": (
        "automate", "automation", "schedule", "recurring", "workflow", "integration",
        "monitor", "trigger", "pipeline", "batch",
    ),
    "high_stakes_terms": (
        "legal", "medical", "financial", "security", "privacy", "compliance", "contract",
        "production", "delete", "remove", "payment", "credential",
    ),
    "simple_terms": (
        "brief", "short", "quick", "simple", "list", "extract", "format", "typo",
        "proofread", "rename", "one sentence",
    ),
}

FAILURE_PATTERNS = [
    re.compile(r"(?im)^\s*(?:error|fatal|traceback|exception)\b"),
    re.compile(r"(?i)\b(?:command|request|operation|tool)\s+failed\b"),
    re.compile(r"(?i)\bpermission denied\b|\btimed out\b|\btimeout expired\b"),
    re.compile(r"(?i)\b(?:exit|status|return)\s*code\s*[:=]?\s*[1-9]\d*\b"),
    re.compile(r'(?i)"(?:isError|is_error)"\s*:\s*true'),
]


def est_tokens(value: Any) -> int:
    """Estimate tokens as serialized characters / 4; the export has no usage."""
    if isinstance(value, str):
        return len(value) // 4
    if isinstance(value, list):
        item_chars = sum(len(json.dumps(item, ensure_ascii=False)) for item in value)
        return (2 + item_chars + 2 * max(0, len(value) - 1)) // 4
    return len(json.dumps(value, ensure_ascii=False)) // 4


def iter_trajectories(export_dir: str | Path) -> Iterable[dict[str, Any]]:
    chunks = sorted(Path(export_dir).glob("*.jsonl"))
    if not chunks:
        raise FileNotFoundError(f"no *.jsonl chunks found in {export_dir}")
    for chunk in chunks:
        with chunk.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if set(row) != {"model", "input", "tools"}:
                    raise ValueError(
                        f"unexpected schema in {chunk.name}:{line_number}: {sorted(row)}"
                    )
                yield row


def content_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        pieces: list[str] = []
        for part in content:
            if isinstance(part, str):
                pieces.append(part)
            elif isinstance(part, dict):
                pieces.append(str(part.get("text") or part.get("output") or ""))
        return "\n".join(piece for piece in pieces if piece)
    if isinstance(content, dict):
        return str(content.get("text") or content.get("output") or json.dumps(content))
    return str(content)


def first_user_item(row: dict[str, Any]) -> dict[str, Any]:
    for item in row["input"]:
        if item.get("role") == "user":
            return item
    return {"type": "message", "role": "user", "content": []}


def first_user_text(row: dict[str, Any]) -> str:
    return content_text(first_user_item(row).get("content"))


def trajectory_id(row: dict[str, Any]) -> str:
    """Non-reversible id for splits and output; raw prompt text is never exported."""
    return hashlib.sha256(first_user_text(row).encode("utf-8")).hexdigest()[:16]


def split_name(row: dict[str, Any], salt: str, train_fraction: float = 0.70) -> str:
    digest = hashlib.sha256((salt + "\0" + first_user_text(row)).encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) / 0xFFFFFFFF
    return "train" if bucket < train_fraction else "test"


def fold_id(row: dict[str, Any], salt: str, folds: int = 5) -> int:
    digest = hashlib.sha256((salt + "\0fold\0" + first_user_text(row)).encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % folds


def is_model_output(item: dict[str, Any]) -> bool:
    return item.get("type") in MODEL_OUTPUT_TYPES or item.get("role") == "assistant"


def reconstruct_call_inputs(row: dict[str, Any]) -> list[list[dict[str, Any]]]:
    """Recover approximate call prefixes from model-output runs inside a row."""
    history: list[dict[str, Any]] = []
    calls: list[list[dict[str, Any]]] = []
    inside_model_output = False
    for item in row["input"]:
        generated = is_model_output(item)
        if generated and not inside_model_output:
            calls.append(list(history))
        inside_model_output = generated
        history.append(item)
    return calls or [list(row["input"])]


def reconstructed_call_count(row: dict[str, Any]) -> int:
    count = 0
    inside_model_output = False
    for item in row["input"]:
        generated = is_model_output(item)
        if generated and not inside_model_output:
            count += 1
        inside_model_output = generated
    return count or 1


def token_profile(row: dict[str, Any]) -> tuple[list[int], list[int]]:
    """Total and shared-prefix token estimates, including repeated tool schemas."""
    cache_key = id(row)
    if cache_key in _TOKEN_PROFILE_CACHE:
        return _TOKEN_PROFILE_CACHE[cache_key]
    calls = reconstruct_call_inputs(row)
    tool_tokens = est_tokens(row["tools"])
    totals: list[int] = []
    shared: list[int] = []
    previous: list[dict[str, Any]] | None = None
    for prefix in calls:
        totals.append(est_tokens(prefix) + tool_tokens)
        if previous is None:
            shared.append(0)
        else:
            common = 0
            for left, right in zip(previous, prefix):
                if left != right:
                    break
                common += est_tokens(left)
            shared.append(common + tool_tokens)
        previous = prefix
    _TOKEN_PROFILE_CACHE[cache_key] = (totals, shared)
    return totals, shared


def price_of(model: str) -> list[float]:
    if model in PRICING:
        return PRICING[model]
    return PRICING["_default"]


def trajectory_cost(row: dict[str, Any], route: list[str]) -> tuple[float, dict[str, float]]:
    """Cache-aware estimated input cost. Output cost is intentionally excluded."""
    totals, shared = token_profile(row)
    if len(route) != len(totals):
        raise ValueError("route length must equal reconstructed call count")
    usd = 0.0
    cached_total = 0
    uncached_total = 0
    for index, model in enumerate(route):
        may_cache = index > 0 and route[index] == route[index - 1]
        cached = min(shared[index], totals[index]) if may_cache else 0
        uncached = totals[index] - cached
        uncached_rate, cached_rate, _ = price_of(model)
        usd += (uncached * uncached_rate + cached * cached_rate) / 1_000_000
        cached_total += cached
        uncached_total += uncached
    return usd, {
        "estimated_input_tokens": float(cached_total + uncached_total),
        "estimated_cached_input_tokens": float(cached_total),
        "estimated_uncached_input_tokens": float(uncached_total),
        "reconstructed_calls": float(len(route)),
        "switches": float(sum(route[i] != route[i - 1] for i in range(1, len(route)))),
    }


def constant_route(row: dict[str, Any], model: str) -> list[str]:
    return [model] * reconstructed_call_count(row)


def tool_names(row: dict[str, Any]) -> list[str]:
    return [
        str(tool.get("name") or tool.get("function", {}).get("name") or "")
        for tool in row["tools"]
    ]


def provider_style(row: dict[str, Any]) -> str:
    names = set(tool_names(row))
    return "gpt" if {"shell_command", "apply_patch"} & names else "claude"


def representative_model(row: dict[str, Any], premium: bool) -> str:
    """Route within provider/tool style to reduce unsupported cross-provider extrapolation."""
    if provider_style(row) == "gpt":
        return "gpt-5.6-sol" if premium else "gpt-5.6-terra"
    return "claude-opus-5" if premium else "claude-sonnet-5"


def capacity_class(model: str) -> int | None:
    """Observed treatment for the four-model overlap cohort.

    Quality OPE uses exact provider-compatible contrasts: sonnet-5 vs opus-5 and
    terra vs sol.  Other generations and the fable/luna price extremes are excluded
    rather than assuming that every member of a broad price class has one outcome.
    """
    if model in {"claude-sonnet-5", "gpt-5.6-terra"}:
        return 0
    if model in {"claude-opus-5", "gpt-5.6-sol"}:
        return 1
    return None


def _image_count(item: dict[str, Any]) -> int:
    content = item.get("content")
    if not isinstance(content, list):
        return 0
    return sum(
        1 for part in content
        if isinstance(part, dict) and part.get("type") == "input_image"
    )


def _keyword_count(text: str, words: tuple[str, ...]) -> int:
    return min(sum(len(re.findall(rf"\b{re.escape(word)}\b", text)) for word in words), 5)


def extract_feature_dict(row: dict[str, Any]) -> dict[str, float]:
    """Leakage-safe features available before any model response."""
    user_item = first_user_item(row)
    text = first_user_text(row)
    lower = text.lower()
    names = tool_names(row)
    words = re.findall(r"\b\w+\b", text, flags=re.UNICODE)
    numbered = len(re.findall(r"(?m)^\s*(?:[-*]|\d+[.)])\s+", text))
    sequencing = len(re.findall(r"(?i)\b(?:then|next|after that|finally|also)\b", text))
    values: dict[str, float] = {
        "log_prompt_tokens": math.log1p(est_tokens(text)),
        "log_prompt_words": math.log1p(len(words)),
        "log_prompt_lines": math.log1p(max(1, text.count("\n") + 1)),
        "log_tool_count": math.log1p(len(row["tools"])),
        "log_tool_schema_tokens": math.log1p(est_tokens(row["tools"])),
        "image_count": float(_image_count(user_item)),
        "url_count": float(min(len(re.findall(r"https?://", lower)), 5)),
        "code_fence_count": float(min(text.count("```"), 5)),
        "placeholder_count": float(min(len(re.findall(r"<[A-Z][A-Z0-9_]*>", text)), 10)),
        "multi_step_markers": float(min(numbered + sequencing, 10)),
        "shell_style": float("shell_command" in names or "apply_patch" in names),
        "teams_tools": float(any("msteams" in name for name in names)),
        "subagent_tools": float("submit_subagent_result" in names),
    }
    for feature, keywords in KEYWORDS.items():
        values[feature] = float(_keyword_count(lower, keywords))
    return values


def extract_feature_vector(row: dict[str, Any]) -> list[float]:
    values = extract_feature_dict(row)
    return [values[name] for name in FEATURE_NAMES]


def _call_identifier(item: dict[str, Any]) -> str | None:
    value = item.get("call_id") or item.get("id")
    return str(value) if value else None


def has_failure_signal(text: str) -> bool:
    return any(pattern.search(text) for pattern in FAILURE_PATTERNS)


def outcome_components(row: dict[str, Any]) -> dict[str, float]:
    """Auditable operational proxy; this is not semantic correctness."""
    calls = [item for item in row["input"] if item.get("type") in TOOL_CALL_TYPES]
    outputs = [item for item in row["input"] if item.get("type") in TOOL_OUTPUT_TYPES]
    call_ids = {_call_identifier(item) for item in calls if _call_identifier(item)}
    output_ids = {_call_identifier(item) for item in outputs if _call_identifier(item)}
    resolution_ratio = len(call_ids & output_ids) / len(call_ids) if call_ids else 1.0
    output_texts = [content_text(item.get("output")) for item in outputs]
    failure_count = sum(has_failure_signal(text) for text in output_texts)
    failure_rate = failure_count / len(outputs) if outputs else 0.0
    tool_reliability = 1.0 - failure_rate
    quality = max(0.0, min(1.0, 0.75 * tool_reliability + 0.25 * resolution_ratio))
    return {
        "quality_proxy": quality,
        "clean_completion": float(failure_count == 0 and resolution_ratio == 1.0),
        "tool_reliability": tool_reliability,
        "resolution_ratio": resolution_ratio,
        "failure_output_count": float(failure_count),
        "tool_output_count": float(len(outputs)),
        "reconstructed_calls": float(len(reconstruct_call_inputs(row))),
    }


@dataclass
class Standardizer:
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, features: np.ndarray) -> "Standardizer":
        mean = features.mean(axis=0)
        scale = features.std(axis=0)
        scale = np.where(scale < 1e-8, 1.0, scale)
        return cls(mean=mean, scale=scale)

    def transform(self, features: np.ndarray) -> np.ndarray:
        return (features - self.mean) / self.scale

    def novelty(self, features: np.ndarray) -> np.ndarray:
        """RMS standardized distance: structural OOD, not semantic OOD."""
        standardized = self.transform(features)
        return np.sqrt(np.mean(standardized * standardized, axis=1))


def _augment(features: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(len(features)), features])


def fit_ridge(features: np.ndarray, target: np.ndarray, alpha: float = 4.0) -> np.ndarray:
    design = _augment(features)
    penalty = np.eye(design.shape[1]) * alpha
    penalty[0, 0] = 0.0
    return np.linalg.pinv(design.T @ design + penalty) @ design.T @ target


def predict_ridge(features: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    return _augment(features) @ coefficients


def _sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.clip(values, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-values))


def fit_logistic(
    features: np.ndarray,
    target: np.ndarray,
    alpha: float = 2.0,
    max_iter: int = 100,
) -> np.ndarray:
    design = _augment(features)
    coefficients = np.zeros(design.shape[1])
    penalty = np.eye(design.shape[1]) * alpha
    penalty[0, 0] = 0.0
    for _ in range(max_iter):
        probability = _sigmoid(design @ coefficients)
        weight = np.clip(probability * (1.0 - probability), 1e-6, None)
        gradient = design.T @ (target - probability) - penalty @ coefficients
        hessian = (design.T * weight) @ design + penalty
        step = np.linalg.pinv(hessian) @ gradient
        coefficients += step
        if np.max(np.abs(step)) < 1e-8:
            break
    return coefficients


@dataclass
class NuisanceModels:
    standardizer: Standardizer
    propensity_coefficients: np.ndarray
    efficient_outcome_coefficients: np.ndarray
    premium_outcome_coefficients: np.ndarray
    propensity_clip: float = 0.05

    def predict(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        standardized = self.standardizer.transform(features)
        propensity = np.clip(
            _sigmoid(_augment(standardized) @ self.propensity_coefficients),
            self.propensity_clip,
            1.0 - self.propensity_clip,
        )
        efficient = np.clip(
            predict_ridge(standardized, self.efficient_outcome_coefficients), 0.0, 1.0
        )
        premium = np.clip(
            predict_ridge(standardized, self.premium_outcome_coefficients), 0.0, 1.0
        )
        return propensity, efficient, premium

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "feature_mean": self.standardizer.mean.tolist(),
            "feature_scale": self.standardizer.scale.tolist(),
            "propensity_coefficients": self.propensity_coefficients.tolist(),
            "efficient_outcome_coefficients": self.efficient_outcome_coefficients.tolist(),
            "premium_outcome_coefficients": self.premium_outcome_coefficients.tolist(),
            "propensity_clip": self.propensity_clip,
        }

    @classmethod
    def from_jsonable(cls, value: dict[str, Any]) -> "NuisanceModels":
        return cls(
            standardizer=Standardizer(
                mean=np.asarray(value["feature_mean"], dtype=float),
                scale=np.asarray(value["feature_scale"], dtype=float),
            ),
            propensity_coefficients=np.asarray(value["propensity_coefficients"], dtype=float),
            efficient_outcome_coefficients=np.asarray(
                value["efficient_outcome_coefficients"], dtype=float
            ),
            premium_outcome_coefficients=np.asarray(
                value["premium_outcome_coefficients"], dtype=float
            ),
            propensity_clip=float(value["propensity_clip"]),
        )


def fit_nuisance(features: np.ndarray, action: np.ndarray, outcome: np.ndarray) -> NuisanceModels:
    standardizer = Standardizer.fit(features)
    standardized = standardizer.transform(features)
    return NuisanceModels(
        standardizer=standardizer,
        propensity_coefficients=fit_logistic(standardized, action),
        efficient_outcome_coefficients=fit_ridge(
            standardized[action == 0], outcome[action == 0]
        ),
        premium_outcome_coefficients=fit_ridge(
            standardized[action == 1], outcome[action == 1]
        ),
    )


def crossfit_predictions(
    features: np.ndarray,
    action: np.ndarray,
    outcome: np.ndarray,
    folds: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    propensity = np.empty(len(features))
    efficient = np.empty(len(features))
    premium = np.empty(len(features))
    for held_out in sorted(set(folds.tolist())):
        fit = folds != held_out
        predict = ~fit
        model = fit_nuisance(features[fit], action[fit], outcome[fit])
        propensity[predict], efficient[predict], premium[predict] = model.predict(
            features[predict]
        )
    return propensity, efficient, premium


def doubly_robust_potential_outcomes(
    action: np.ndarray,
    outcome: np.ndarray,
    propensity: np.ndarray,
    efficient_prediction: np.ndarray,
    premium_prediction: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    efficient = efficient_prediction + (action == 0) / (1.0 - propensity) * (
        outcome - efficient_prediction
    )
    premium = premium_prediction + (action == 1) / propensity * (
        outcome - premium_prediction
    )
    return efficient, premium


def effective_sample_size(weights: np.ndarray) -> float:
    denominator = float(np.sum(weights * weights))
    return float(np.sum(weights) ** 2 / denominator) if denominator > 0 else 0.0


HEURISTIC_WEIGHTS = {
    "length": 0.30,
    "multi_step_markers": 0.12,
    "code_terms": 0.11,
    "research_terms": 0.10,
    "data_terms": 0.09,
    "artifact_terms": 0.08,
    "automation_terms": 0.07,
    "high_stakes_terms": 0.05,
    "image_count": 0.05,
    "subagent_tools": 0.03,
    "simple_terms": -0.10,
}


def heuristic_score(features: np.ndarray, low: float, high: float) -> np.ndarray:
    index = {name: position for position, name in enumerate(FEATURE_NAMES)}
    span = max(high - low, 1e-8)
    length = np.clip((features[:, index["log_prompt_tokens"]] - low) / span, 0.0, 1.0)

    def capped(name: str, denominator: float) -> np.ndarray:
        return np.clip(features[:, index[name]] / denominator, 0.0, 1.0)

    score = (
        0.30 * length
        + 0.12 * capped("multi_step_markers", 4.0)
        + 0.11 * capped("code_terms", 2.0)
        + 0.10 * capped("research_terms", 2.0)
        + 0.09 * capped("data_terms", 2.0)
        + 0.08 * capped("artifact_terms", 2.0)
        + 0.07 * capped("automation_terms", 1.0)
        + 0.05 * capped("high_stakes_terms", 1.0)
        + 0.05 * capped("image_count", 1.0)
        + 0.03 * capped("subagent_tools", 1.0)
        - 0.10 * capped("simple_terms", 2.0)
    )
    return np.clip(score, 0.0, 1.0)


def threshold_for_share(scores: np.ndarray, premium_share: float) -> float:
    if premium_share <= 0:
        return float(np.max(scores) + 1e-9)
    if premium_share >= 1:
        return float(np.min(scores) - 1e-9)
    return float(np.quantile(scores, 1.0 - premium_share))


def guarded_threshold(
    scores: np.ndarray,
    guard: np.ndarray,
    premium_share: float,
) -> float:
    """Choose a score threshold after reserving premium capacity for guarded rows."""
    available = scores[~guard]
    target = int(round(premium_share * len(scores)))
    need = max(0, target - int(np.sum(guard)))
    if need <= 0:
        return float(np.max(available) + 1e-9) if len(available) else math.inf
    if need >= len(available):
        return float(np.min(available) - 1e-9) if len(available) else -math.inf
    return float(np.quantile(available, 1.0 - need / len(available)))
