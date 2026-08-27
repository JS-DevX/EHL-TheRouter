#!/usr/bin/env python3
"""Five-fold, fold-safe LLM semantic router experiment.

The LLM never receives logged model assignments, recovered outputs, or quality labels.
For each outer fold it sees only the other four folds while defining a semantic schema.
That frozen schema is then applied to both the training and held-out openings.  A custom
weighted distance is learned from training-only doubly-robust treatment-effect scores,
and the held-out policy is evaluated with AIPW.

Raw API responses are requested with store=False.  The local cache contains only parsed
semantic scores and schemas, keyed by request hash; it never contains API credentials.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pydantic import BaseModel, Field

from router_core import (
    Standardizer,
    crossfit_predictions,
    doubly_robust_potential_outcomes,
    est_tokens,
    first_user_text,
    fit_nuisance,
    fit_ridge,
    fold_id,
    guarded_threshold,
    iter_trajectories,
    tool_names,
)
from run_evaluation import (
    SHARES,
    arrays,
    build_records,
    policy_row,
    random_row,
    write_csv,
)


OUTER_SALT = "viktor-final-fivefold-v1"  # Same held-out folds as the main router.
INNER_SALT = "viktor-llm-semantic-inner-v1"
PRICES_PER_MILLION = {
    "gpt-5.6-sol": (5.00, 30.00),
    "gpt-5.6-terra": (2.00, 12.00),
    "gpt-5.6-luna": (0.20, 1.20),
}
PURPLE = "#6748FD"
NAVY = "#150079"
ORANGE = "#F2994A"


class SemanticDimension(BaseModel):
    name: str = Field(pattern=r"^[a-z][a-z0-9_]{2,40}$")
    description: str
    zero_anchor: str
    four_anchor: str


class SemanticSchema(BaseModel):
    dimensions: list[SemanticDimension]
    design_summary: str


class FeatureScore(BaseModel):
    name: str
    score: int = Field(ge=0, le=4)


class ExtractedOpening(BaseModel):
    id: str
    scores: list[FeatureScore]
    confidence: float = Field(ge=0.0, le=1.0)


class ExtractionBatch(BaseModel):
    items: list[ExtractedOpening]


def stable_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def prompt_card(record: dict[str, Any], max_chars: int) -> dict[str, Any]:
    row = record["row"]
    names = tool_names(row)
    return {
        "id": record["id"],
        "opening_user_prompt": first_user_text(row)[:max_chars],
        "opening_was_truncated": len(first_user_text(row)) > max_chars,
        "available_tool_names": names[:80],
        "available_tool_count": len(names),
    }


def diverse_sample(records: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    """Greedy farthest-point sample using local structural features only."""
    if count >= len(records):
        return records
    features = np.asarray([record["features"] for record in records], dtype=float)
    standardized = Standardizer.fit(features).transform(features)
    first = int(np.argmax(np.sum(standardized * standardized, axis=1)))
    selected = [first]
    nearest = np.sum((standardized - standardized[first]) ** 2, axis=1)
    nearest[first] = -math.inf
    while len(selected) < count:
        next_index = int(np.argmax(nearest))
        selected.append(next_index)
        distance = np.sum((standardized - standardized[next_index]) ** 2, axis=1)
        nearest = np.minimum(nearest, distance)
        nearest[selected] = -math.inf
    return [records[index] for index in selected]


class UsageBudget:
    def __init__(self, maximum_usd: float) -> None:
        self.maximum_usd = maximum_usd
        self.input_tokens = 0
        self.output_tokens = 0
        self.cost_usd = 0.0
        self.reserved_usd = 0.0
        self.calls = 0
        self.cache_hits = 0
        self._lock = threading.Lock()

    @staticmethod
    def price(model: str, input_tokens: int, output_tokens: int) -> float:
        if model not in PRICES_PER_MILLION:
            raise ValueError(f"No local API price configured for {model!r}")
        input_rate, output_rate = PRICES_PER_MILLION[model]
        return (input_tokens * input_rate + output_tokens * output_rate) / 1_000_000

    def reserve(self, model: str, estimated_input: int, max_output: int) -> float:
        conservative = self.price(model, estimated_input, max_output)
        with self._lock:
            if self.cost_usd + self.reserved_usd + conservative > self.maximum_usd:
                raise RuntimeError(
                    f"API budget cap would be exceeded: spent ${self.cost_usd:.4f}, "
                    f"reserved ${self.reserved_usd:.4f}, next call reserves "
                    f"${conservative:.4f}, cap ${self.maximum_usd:.2f}"
                )
            self.reserved_usd += conservative
        return conservative

    def record(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        reservation: float,
    ) -> None:
        with self._lock:
            self.reserved_usd = max(0.0, self.reserved_usd - reservation)
            self.input_tokens += input_tokens
            self.output_tokens += output_tokens
            self.cost_usd += self.price(model, input_tokens, output_tokens)
            self.calls += 1

    def release(self, reservation: float) -> None:
        with self._lock:
            self.reserved_usd = max(0.0, self.reserved_usd - reservation)

    def cache_hit(self) -> None:
        with self._lock:
            self.cache_hits += 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "api_calls": self.calls,
            "cache_hits": self.cache_hits,
            "reported_input_tokens": self.input_tokens,
            "reported_output_tokens": self.output_tokens,
            "estimated_api_cost_usd": round(self.cost_usd, 6),
            "configured_cost_cap_usd": self.maximum_usd,
            "pricing_note": "Local estimate from reported usage; check the API dashboard for billing.",
        }


class CachedResponses:
    def __init__(self, client: Any, directory: Path, budget: UsageBudget) -> None:
        self.client = client
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self.budget = budget

    def parse(
        self,
        *,
        model: str,
        effort: str,
        system: str,
        payload: dict[str, Any],
        schema: type[BaseModel],
        max_output_tokens: int,
    ) -> BaseModel:
        request_fingerprint = {
            "model": model,
            "effort": effort,
            "system": system,
            "payload": payload,
            "schema": schema.model_json_schema(),
        }
        digest = hashlib.sha256(stable_json(request_fingerprint).encode("utf-8")).hexdigest()
        cache_path = self.directory / f"{digest}.json"
        if cache_path.exists():
            self.budget.cache_hit()
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            return schema.model_validate(cached["parsed"])

        estimated_input = max(1, len(stable_json(payload) + system) // 4)
        reservation = self.budget.reserve(model, estimated_input, max_output_tokens)
        last_error: Exception | None = None
        for attempt in range(3):
            try:
                response = self.client.responses.parse(
                    model=model,
                    input=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": stable_json(payload)},
                    ],
                    text_format=schema,
                    reasoning={"effort": effort},
                    max_output_tokens=max_output_tokens,
                    store=False,
                )
                if response.output_parsed is None:
                    raise RuntimeError("API returned no parsed output")
                usage = response.usage.model_dump() if response.usage else {}
                input_tokens = int(usage.get("input_tokens", 0))
                output_tokens = int(usage.get("output_tokens", 0))
                self.budget.record(model, input_tokens, output_tokens, reservation)
                parsed = schema.model_validate(response.output_parsed)
                cache_path.write_text(
                    json.dumps(
                        {
                            "model": model,
                            "parsed": parsed.model_dump(),
                            "usage": usage,
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                return parsed
            except Exception as exc:  # Rate limits and transient transport errors.
                last_error = exc
                status_code = getattr(exc, "status_code", None)
                if status_code in {400, 401, 403, 404}:
                    self.budget.release(reservation)
                    if status_code == 401:
                        raise RuntimeError(
                            "OpenAI rejected OPENAI_API_KEY (HTTP 401). Create a new key, "
                            "replace the environment variable, and run again."
                        ) from None
                    raise RuntimeError(
                        f"Non-retryable OpenAI API error (HTTP {status_code}): {exc}"
                    ) from None
                if attempt < 2:
                    time.sleep(2**attempt)
        self.budget.release(reservation)
        raise RuntimeError(f"Responses API call failed after three attempts: {last_error}")


def validate_schema(schema: SemanticSchema) -> SemanticSchema:
    names = [dimension.name for dimension in schema.dimensions]
    if not 8 <= len(names) <= 14:
        raise ValueError(f"Expected 8-14 semantic dimensions, got {len(names)}")
    if len(names) != len(set(names)):
        raise ValueError("Semantic dimension names must be unique")
    return schema


def discover_schema(
    api: CachedResponses,
    train: list[dict[str, Any]],
    fold: int,
    model: str,
    sample_size: int,
    max_chars: int,
) -> SemanticSchema:
    sample = diverse_sample(train, sample_size)
    cards = [prompt_card(record, max_chars) for record in sample]
    discover_system = (
        "You design leakage-safe features for an offline model router. From the supplied "
        "TRAINING openings only, define 8-14 general semantic dimensions scored 0-4. "
        "Dimensions should capture difficulty that can change the benefit of a premium versus "
        "efficient model: reasoning depth, dependency horizon, ambiguity, verification burden, "
        "tool coordination, precision, risk, and mechanical simplicity are examples, not a fixed "
        "answer. Do not infer or request the logged model, outcome, or hidden test distribution. "
        "Use stable snake_case names and concrete zero/four anchors. Return conclusions only."
    )
    proposed = api.parse(
        model=model,
        effort="medium",
        system=discover_system,
        payload={"outer_fold": fold, "training_openings": cards},
        schema=SemanticSchema,
        max_output_tokens=5000,
    )
    proposed = validate_schema(SemanticSchema.model_validate(proposed))

    critic_system = (
        "You are a strict evaluation-methods reviewer. Revise the proposed semantic feature "
        "schema using only the supplied TRAINING openings. Remove overlap, prompt-specific labels, "
        "and anything that cannot be scored from a new opening before a model responds. Preserve "
        "8-14 independently scorable 0-4 dimensions. Never use model assignment or outcomes."
    )
    revised = api.parse(
        model=model,
        effort="medium",
        system=critic_system,
        payload={
            "outer_fold": fold,
            "proposed_schema": proposed.model_dump(),
            "training_openings": cards,
        },
        schema=SemanticSchema,
        max_output_tokens=5000,
    )
    return validate_schema(SemanticSchema.model_validate(revised))


def extract_batch(
    api: CachedResponses,
    records: list[dict[str, Any]],
    fold: int,
    semantic_schema: SemanticSchema,
    model: str,
    max_chars: int,
    repair_depth: int = 0,
) -> dict[str, tuple[list[float], float]]:
    names = [dimension.name for dimension in semantic_schema.dimensions]
    system = (
        "Apply the frozen semantic schema to every opening. Score each named dimension 0-4 "
        "using its anchors. Return every input id exactly once and every dimension exactly once. "
        "Use only the opening and available-tool summary. Do not guess which model logged the task, "
        "do not predict an outcome, and do not provide explanations."
    )
    parsed = api.parse(
        model=model,
        effort="none",
        system=system,
        payload={
            "outer_fold": fold,
            "frozen_schema": semantic_schema.model_dump(),
            "openings": [prompt_card(record, max_chars) for record in records],
        },
        schema=ExtractionBatch,
        max_output_tokens=max(2000, len(records) * len(names) * 18),
    )
    parsed = ExtractionBatch.model_validate(parsed)
    expected_ids = {record["id"] for record in records}
    returned_counts: dict[str, int] = {}
    for item in parsed.items:
        returned_counts[item.id] = returned_counts.get(item.id, 0) + 1
    result: dict[str, tuple[list[float], float]] = {}
    for item in parsed.items:
        if item.id not in expected_ids or returned_counts[item.id] != 1:
            continue
        scores = {score.name: score.score for score in item.scores}
        if set(scores) != set(names) or len(item.scores) != len(names):
            continue
        result[item.id] = ([float(scores[name]) for name in names], item.confidence)
    missing = [record for record in records if record["id"] not in result]
    if missing:
        if repair_depth >= 2:
            raise ValueError(
                f"Extractor still omitted or malformed {len(missing)} opening(s) "
                "after two targeted repairs"
            )
        print(
            f"[fold {fold + 1}/5] repairing {len(missing)} omitted/malformed "
            "feature item(s)...",
            flush=True,
        )
        repaired = extract_batch(
            api,
            missing,
            fold,
            semantic_schema,
            model,
            max_chars,
            repair_depth=repair_depth + 1,
        )
        result.update(repaired)
    return result


def extract_all(
    api: CachedResponses,
    records: list[dict[str, Any]],
    fold: int,
    semantic_schema: SemanticSchema,
    model: str,
    max_chars: int,
    batch_size: int,
    workers: int,
) -> tuple[np.ndarray, np.ndarray]:
    batches = [records[index:index + batch_size] for index in range(0, len(records), batch_size)]

    def run(batch: list[dict[str, Any]]) -> dict[str, tuple[list[float], float]]:
        return extract_batch(api, batch, fold, semantic_schema, model, max_chars)

    extracted: dict[str, tuple[list[float], float]] = {}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for batch_result in executor.map(run, batches):
            extracted.update(batch_result)
    matrix = np.asarray([extracted[record["id"]][0] for record in records], dtype=float)
    confidence = np.asarray([extracted[record["id"]][1] for record in records], dtype=float)
    return matrix, confidence


def learned_metric(
    features: np.ndarray,
    action: np.ndarray,
    outcome: np.ndarray,
    inner_folds: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    propensity, mu0, mu1 = crossfit_predictions(features, action, outcome, inner_folds)
    dr0, dr1 = doubly_robust_potential_outcomes(action, outcome, propensity, mu0, mu1)
    pseudo_effect = dr1 - dr0
    standardized = Standardizer.fit(features).transform(features)
    coefficients = fit_ridge(standardized, pseudo_effect, alpha=8.0)[1:]
    magnitude = np.abs(coefficients)
    floor = max(float(np.mean(magnitude)) * 0.10, 1e-3)
    weights = np.maximum(magnitude, floor)
    weights *= len(weights) / float(np.sum(weights))
    return weights, pseudo_effect


def knn_value_score(
    train_features: np.ndarray,
    predict_features: np.ndarray,
    pseudo_effect: np.ndarray,
    metric_weights: np.ndarray,
    neighbors: int,
    leave_one_out: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    standardizer = Standardizer.fit(train_features)
    train = standardizer.transform(train_features)
    predict = standardizer.transform(predict_features)
    squared = np.sum(
        (predict[:, None, :] - train[None, :, :]) ** 2 * metric_weights[None, None, :],
        axis=2,
    ) / float(np.sum(metric_weights))
    distance = np.sqrt(np.maximum(squared, 0.0))
    if leave_one_out:
        if len(predict) != len(train):
            raise ValueError("leave-one-out scoring requires the training matrix")
        np.fill_diagonal(distance, math.inf)
    k = min(neighbors, len(train) - (1 if leave_one_out else 0))
    if k < 2:
        raise ValueError("Too few training rows for k-nearest-neighbor scoring")
    indices = np.argpartition(distance, kth=k - 1, axis=1)[:, :k]
    selected_distance = np.take_along_axis(distance, indices, axis=1)
    selected_effect = pseudo_effect[indices]
    kernel = 1.0 / np.maximum(selected_distance, 0.05)
    score = np.sum(kernel * selected_effect, axis=1) / np.sum(kernel, axis=1)
    nearest = np.min(selected_distance, axis=1)
    return score, nearest


def make_fold(
    records: list[dict[str, Any]],
    heldout: int,
    api: CachedResponses,
    args: argparse.Namespace,
    schema_dir: Path,
) -> dict[str, Any]:
    train = [record for record in records if fold_id(record["row"], OUTER_SALT) != heldout]
    test = [record for record in records if fold_id(record["row"], OUTER_SALT) == heldout]
    print(
        f"[fold {heldout + 1}/5] discovering and critiquing schema "
        f"from {len(train)} training openings...",
        flush=True,
    )
    semantic_schema = discover_schema(
        api, train, heldout, args.discovery_model, args.discovery_sample, args.max_prompt_chars
    )
    (schema_dir / f"fold_{heldout}.json").write_text(
        json.dumps(semantic_schema.model_dump(), indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[fold {heldout + 1}/5] schema frozen with "
        f"{len(semantic_schema.dimensions)} dimensions; extracting training features...",
        flush=True,
    )
    train_semantic, train_confidence = extract_all(
        api,
        train,
        heldout,
        semantic_schema,
        args.extraction_model,
        args.max_prompt_chars,
        args.batch_size,
        args.workers,
    )
    print(
        f"[fold {heldout + 1}/5] training extraction complete; "
        f"extracting {len(test)} held-out openings...",
        flush=True,
    )
    test_semantic, test_confidence = extract_all(
        api,
        test,
        heldout,
        semantic_schema,
        args.extraction_model,
        args.max_prompt_chars,
        args.batch_size,
        args.workers,
    )
    # Provider/tool style is a pre-treatment routing stratum, not an LLM judgment.
    # Keeping it explicit prevents a Claude-vs-GPT tooling difference from masquerading
    # as semantic proximity between the efficient/premium contrasts.
    train_semantic = np.column_stack(
        [train_semantic, [float(record["provider"] == "gpt") for record in train]]
    )
    test_semantic = np.column_stack(
        [test_semantic, [float(record["provider"] == "gpt") for record in test]]
    )
    _, action_train, outcome_train, _, _ = arrays(train)
    _, action_test, outcome_test, cost0_test, cost1_test = arrays(test)
    inner_folds = np.asarray(
        [fold_id(record["row"], f"{INNER_SALT}-{heldout}", folds=4) for record in train],
        dtype=int,
    )
    metric_weights, pseudo_effect = learned_metric(
        train_semantic, action_train, outcome_train, inner_folds
    )
    train_score, train_nearest = knn_value_score(
        train_semantic,
        train_semantic,
        pseudo_effect,
        metric_weights,
        args.neighbors,
        leave_one_out=True,
    )
    test_score, test_nearest = knn_value_score(
        train_semantic,
        test_semantic,
        pseudo_effect,
        metric_weights,
        args.neighbors,
    )
    distance_cutoff = float(np.quantile(train_nearest, args.guard_quantile))
    train_guard = (train_nearest > distance_cutoff) | (train_confidence < args.min_confidence)
    test_guard = (test_nearest > distance_cutoff) | (test_confidence < args.min_confidence)
    nuisance = fit_nuisance(train_semantic, action_train, outcome_train)
    propensity, mu0, mu1 = nuisance.predict(test_semantic)
    dr0, dr1 = doubly_robust_potential_outcomes(
        action_test, outcome_test, propensity, mu0, mu1
    )
    names = [dimension.name for dimension in semantic_schema.dimensions] + [
        "provider_gpt_style"
    ]
    print(
        f"[fold {heldout + 1}/5] held-out scoring complete; "
        f"estimated API spend so far ${api.budget.cost_usd:.4f}.",
        flush=True,
    )
    return {
        "fold": heldout,
        "train": train,
        "test": test,
        "action": action_test,
        "outcome": outcome_test,
        "cost0": cost0_test,
        "cost1": cost1_test,
        "propensity": propensity,
        "dr0": dr0,
        "dr1": dr1,
        "train_score": train_score,
        "test_score": test_score,
        "train_guard": train_guard,
        "test_guard": test_guard,
        "distance_cutoff": distance_cutoff,
        "feature_names": names,
        "metric_weights": metric_weights,
        "mean_test_confidence": float(np.mean(test_confidence)),
    }


def concatenate(folds: list[dict[str, Any]], key: str) -> np.ndarray:
    return np.concatenate([fold[key] for fold in folds])


def evaluate(folds: list[dict[str, Any]], bootstrap_draws: int, seed: int) -> list[dict[str, Any]]:
    action = concatenate(folds, "action")
    outcome = concatenate(folds, "outcome")
    cost0 = concatenate(folds, "cost0")
    cost1 = concatenate(folds, "cost1")
    propensity = concatenate(folds, "propensity")
    dr0 = concatenate(folds, "dr0")
    dr1 = concatenate(folds, "dr1")
    bootstrap = np.random.default_rng(seed).integers(
        0, len(action), size=(bootstrap_draws, len(action))
    )
    rows: list[dict[str, Any]] = []
    for share_value in SHARES:
        share = float(share_value)
        decisions = []
        for fold in folds:
            threshold = guarded_threshold(
                fold["train_score"], fold["train_guard"], share
            )
            decisions.append(
                (fold["test_score"] >= threshold) | fold["test_guard"]
            )
        decision = np.concatenate(decisions)
        row, _, _ = policy_row(
            "llm_semantic_distance_router",
            share,
            None,
            decision,
            dr0,
            dr1,
            cost0,
            cost1,
            action,
            outcome,
            propensity,
            bootstrap,
            float(np.mean(concatenate(folds, "test_guard"))),
        )
        rows.append(row)
        random, _, _ = random_row(
            share, dr0, dr1, cost0, cost1, action, outcome, propensity, bootstrap
        )
        rows.append(random)
    for name, decision, share in (
        ("always_efficient", np.zeros(len(action), dtype=bool), 0.0),
        ("always_premium", np.ones(len(action), dtype=bool), 1.0),
    ):
        row, _, _ = policy_row(
            name,
            share,
            None,
            decision,
            dr0,
            dr1,
            cost0,
            cost1,
            action,
            outcome,
            propensity,
            bootstrap,
        )
        rows.append(row)
    return rows


def fold_diagnostics(folds: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for fold in folds:
        for name, weight in zip(fold["feature_names"], fold["metric_weights"]):
            rows.append(
                {
                    "outer_fold": fold["fold"],
                    "n_train": len(fold["train"]),
                    "n_test": len(fold["test"]),
                    "semantic_feature": name,
                    "learned_distance_weight": round(float(weight), 8),
                    "distance_guard_cutoff": round(float(fold["distance_cutoff"]), 8),
                    "test_guard_rate": round(float(np.mean(fold["test_guard"])), 6),
                    "mean_test_extractor_confidence": round(fold["mean_test_confidence"], 6),
                }
            )
    return rows


def plot_frontier(rows: list[dict[str, Any]], output: Path) -> None:
    fig, axis = plt.subplots(figsize=(9.2, 6.0))
    for policy, color, marker, label in (
        ("llm_semantic_distance_router", PURPLE, "o", "LLM semantic distance router"),
        ("random_at_budget", NAVY, "s", "Random at same premium share"),
    ):
        selected = sorted(
            [row for row in rows if row["policy"] == policy],
            key=lambda row: float(row["mean_input_cost_usd"]),
        )
        axis.plot(
            [row["mean_input_cost_usd"] for row in selected],
            [row["aipw_operational_proxy"] for row in selected],
            marker=marker,
            color=color,
            linewidth=2,
            markersize=4,
            label=label,
        )
    premium = next(row for row in rows if row["policy"] == "always_premium")
    axis.scatter(
        [premium["mean_input_cost_usd"]],
        [premium["aipw_operational_proxy"]],
        marker="*",
        s=220,
        color=ORANGE,
        edgecolor="black",
        label="Always premium",
        zorder=5,
    )
    axis.set_xlabel("Mean estimated input cost / trajectory (USD)")
    axis.set_ylabel("Held-out AIPW operational proxy")
    axis.set_title("Five-fold LLM semantic router — held-out frontier")
    axis.grid(True, color="#E8E8EE", linewidth=0.8)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def dry_run(records: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    prompt_tokens = sum(
        est_tokens(first_user_text(record["row"])[:args.max_prompt_chars])
        for record in records
    )
    repeated = prompt_tokens * 5
    approximate_output = len(records) * 5 * 220
    extraction_cost = UsageBudget.price(
        args.extraction_model, repeated, approximate_output
    )
    discovery_input = args.discovery_sample * 5 * min(
        int(np.median([
            est_tokens(first_user_text(record["row"])[:args.max_prompt_chars])
            for record in records
        ])),
        args.max_prompt_chars // 4,
    ) * 2  # Proposal plus critique.
    discovery_output = 5 * 2 * 3500
    discovery_cost = UsageBudget.price(
        args.discovery_model, discovery_input, discovery_output
    )
    return {
        "supported_trajectories": len(records),
        "outer_folds": 5,
        "fold_specific_schema_discovery_calls": 10,
        "extraction_prompt_instances": len(records) * 5,
        "estimated_extraction_input_tokens": repeated,
        "estimated_extraction_output_tokens": approximate_output,
        "estimated_discovery_input_tokens": discovery_input,
        "estimated_discovery_output_tokens": discovery_output,
        "estimated_total_api_cost_usd": round(extraction_cost + discovery_cost, 2),
        "configured_api_cap_usd": args.max_api_usd,
        "warning": "Planning estimate only; actual cost uses API-reported tokens.",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("export", nargs="?", default="export")
    parser.add_argument("--output", default="submission/results_llm_semantic")
    parser.add_argument("--discovery-model", default="gpt-5.6-terra")
    parser.add_argument("--extraction-model", default="gpt-5.6-luna")
    parser.add_argument("--discovery-sample", type=int, default=48)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-prompt-chars", type=int, default=12000)
    parser.add_argument("--neighbors", type=int, default=35)
    parser.add_argument("--guard-quantile", type=float, default=0.975)
    parser.add_argument("--min-confidence", type=float, default=0.50)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260823)
    parser.add_argument("--max-api-usd", type=float, default=20.0)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def validate_api_access(client: Any, models: set[str]) -> None:
    """Fail before local preprocessing when the key or required models are unusable."""
    try:
        client.models.list()
    except Exception as exc:
        if getattr(exc, "status_code", None) == 401:
            raise RuntimeError(
                "OpenAI rejected OPENAI_API_KEY (HTTP 401). The key is invalid, "
                "revoked, masked/truncated, or was copied incorrectly."
            ) from None
        raise RuntimeError(f"Could not validate OpenAI API access: {exc}") from exc
    unavailable: list[str] = []
    for model in sorted(models):
        try:
            client.models.retrieve(model)
        except Exception as exc:
            if getattr(exc, "status_code", None) in {403, 404}:
                unavailable.append(model)
            else:
                raise RuntimeError(
                    f"Could not validate access to {model}: {exc}"
                ) from exc
    if unavailable:
        raise RuntimeError(
            "The API key works, but these configured models are unavailable to its project: "
            + ", ".join(unavailable)
        )


def main() -> None:
    args = parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    client: Any | None = None
    if not args.dry_run:
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Keep the key out of source code and command arguments."
            )
        from openai import OpenAI

        client = OpenAI()
        print("[setup] validating API key and configured model access...", flush=True)
        validate_api_access(
            client, {args.discovery_model, args.extraction_model}
        )
        print("[setup] API key accepted.", flush=True)
    print("[setup] loading and cache-aware repricing local trajectories...", flush=True)
    all_records = build_records(list(iter_trajectories(args.export)))
    records = [record for record in all_records if record["action"] is not None]
    print(f"[setup] exact-pair cohort ready: {len(records)} trajectories.", flush=True)
    estimate = dry_run(records, args)
    (output / "api_plan.json").write_text(
        json.dumps(estimate, indent=2) + "\n", encoding="utf-8"
    )
    if args.dry_run:
        print(json.dumps(estimate, indent=2))
        return
    if estimate["estimated_total_api_cost_usd"] > args.max_api_usd:
        raise RuntimeError(
            "Planning estimate exceeds --max-api-usd; raise the explicit cap or reduce inputs."
        )
    budget = UsageBudget(args.max_api_usd)
    api = CachedResponses(client, output / "api_cache", budget)
    schema_dir = output / "schemas"
    schema_dir.mkdir(parents=True, exist_ok=True)
    folds = [make_fold(records, heldout, api, args, schema_dir) for heldout in range(5)]
    frontier = evaluate(folds, args.bootstrap, args.seed)
    write_csv(output / "frontier.csv", frontier)
    write_csv(output / "fold_feature_weights.csv", fold_diagnostics(folds))
    usage = budget.to_dict()
    (output / "api_usage.json").write_text(
        json.dumps(usage, indent=2) + "\n", encoding="utf-8"
    )
    summary = {
        "method": "fold-specific LLM semantic schema + learned weighted kNN distance",
        "outer_folds": 5,
        "rows_scored_out_of_fold": len(records),
        "quality": "AIPW operational proxy, not semantic correctness",
        "test_leakage_control": (
            "Each schema, metric, guard, nuisance model, and threshold is trained without its held-out fold."
        ),
        "api": usage,
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    plot_frontier(frontier, output / "frontier.png")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
