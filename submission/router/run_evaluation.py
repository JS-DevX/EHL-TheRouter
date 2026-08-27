#!/usr/bin/env python3
"""Train, evaluate, and plot the simple guarded Viktor router.

Primary estimator: augmented inverse-propensity weighting (AIPW).
Sensitivity estimator: self-normalized inverse-propensity weighting (SNIPS).
All policy selection happens on the training split.  The held-out split is opened once
for the reported frontier.  Costs are cache-aware input-side estimates only.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from router_core import (
    FEATURE_NAMES,
    HEURISTIC_WEIGHTS,
    NuisanceModels,
    capacity_class,
    constant_route,
    crossfit_predictions,
    doubly_robust_potential_outcomes,
    effective_sample_size,
    extract_feature_vector,
    first_user_text,
    fit_nuisance,
    fold_id,
    guarded_threshold,
    heuristic_score,
    iter_trajectories,
    outcome_components,
    provider_style,
    reconstruct_call_inputs,
    representative_model,
    split_name,
    threshold_for_share,
    trajectory_cost,
    trajectory_id,
)


PRIMARY_SALT = "viktor-heldout-primary-v1"
NONINFERIORITY_MARGIN = 0.001
GUARD_QUANTILE = 0.975
SHARES = np.linspace(0.0, 1.0, 21)

PURPLE = "#6748FD"
NAVY = "#150079"
PEACH = "#FFBD9E"
GRAY = "#77758A"


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fields: list[str] = []
    for row in rows:
        fields.extend(key for key in row if key not in fields)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def build_records(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for row in rows:
        action = capacity_class(row["model"])
        outcome = outcome_components(row)
        efficient = representative_model(row, False)
        premium = representative_model(row, True)
        efficient_cost, efficient_meta = trajectory_cost(row, constant_route(row, efficient))
        premium_cost, _ = trajectory_cost(row, constant_route(row, premium))
        logged_cost, _ = trajectory_cost(row, constant_route(row, row["model"]))
        luna_cost, _ = trajectory_cost(row, constant_route(row, "gpt-5.6-luna"))
        fable_cost, _ = trajectory_cost(row, constant_route(row, "claude-fable-5"))
        records.append(
            {
                "row": row,
                "id": trajectory_id(row),
                "model": row["model"],
                "provider": provider_style(row),
                "action": action,
                "features": np.asarray(extract_feature_vector(row), dtype=float),
                "outcome": float(outcome["quality_proxy"]),
                "clean_completion": float(outcome["clean_completion"]),
                "tool_outputs": int(outcome["tool_output_count"]),
                "calls": int(outcome["reconstructed_calls"]),
                "efficient_model": efficient,
                "premium_model": premium,
                "efficient_cost": efficient_cost,
                "premium_cost": premium_cost,
                "logged_cost": logged_cost,
                "luna_cost": luna_cost,
                "fable_cost": fable_cost,
                "estimated_input_tokens": efficient_meta["estimated_input_tokens"],
            }
        )
    return records


def arrays(records: list[dict[str, Any]]) -> tuple[np.ndarray, ...]:
    return (
        np.asarray([record["features"] for record in records], dtype=float),
        np.asarray([record["action"] for record in records], dtype=int),
        np.asarray([record["outcome"] for record in records], dtype=float),
        np.asarray([record["efficient_cost"] for record in records], dtype=float),
        np.asarray([record["premium_cost"] for record in records], dtype=float),
    )


def bootstrap_mean(values: np.ndarray, indices: np.ndarray) -> tuple[float, float, float]:
    draws = values[indices].mean(axis=1)
    return (
        float(np.mean(values)),
        float(np.quantile(draws, 0.025)),
        float(np.quantile(draws, 0.975)),
    )


def snips_value(
    decision: np.ndarray,
    action: np.ndarray,
    outcome: np.ndarray,
    propensity: np.ndarray,
) -> tuple[float, float, float, float]:
    match = decision == action
    chosen_probability = np.where(decision == 1, propensity, 1.0 - propensity)
    weights = 1.0 / chosen_probability[match]
    if not len(weights):
        return math.nan, 0.0, math.nan, 0.0
    value = float(np.sum(weights * outcome[match]) / np.sum(weights))
    return (
        value,
        effective_sample_size(weights),
        float(np.max(weights)),
        float(np.mean(match)),
    )


def policy_row(
    policy: str,
    target_share: float,
    threshold: float | None,
    decision: np.ndarray,
    dr0: np.ndarray,
    dr1: np.ndarray,
    cost0: np.ndarray,
    cost1: np.ndarray,
    action: np.ndarray,
    outcome: np.ndarray,
    propensity: np.ndarray,
    bootstrap: np.ndarray,
    guard_rate: float = 0.0,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    quality_contribution = np.where(decision == 1, dr1, dr0)
    cost = np.where(decision == 1, cost1, cost0)
    quality, quality_low, quality_high = bootstrap_mean(quality_contribution, bootstrap)
    mean_cost, cost_low, cost_high = bootstrap_mean(cost, bootstrap)
    snips, ess, max_weight, match_rate = snips_value(
        decision, action, outcome, propensity
    )
    row = {
        "policy": policy,
        "premium_share_target": round(float(target_share), 4),
        "premium_share_actual": round(float(np.mean(decision)), 4),
        "threshold": "" if threshold is None else round(float(threshold), 8),
        "mean_input_cost_usd": round(mean_cost, 8),
        "cost_ci_low": round(cost_low, 8),
        "cost_ci_high": round(cost_high, 8),
        "aipw_operational_proxy": round(quality, 6),
        "quality_ci_low": round(quality_low, 6),
        "quality_ci_high": round(quality_high, 6),
        "snips_operational_proxy": round(snips, 6),
        "logged_action_match_rate": round(match_rate, 4),
        "effective_sample_size": round(ess, 2),
        "max_importance_weight": round(max_weight, 3),
        "guard_rate": round(float(guard_rate), 4),
        "n_test": int(len(decision)),
    }
    return row, quality_contribution, cost


def random_row(
    premium_share: float,
    dr0: np.ndarray,
    dr1: np.ndarray,
    cost0: np.ndarray,
    cost1: np.ndarray,
    action: np.ndarray,
    outcome: np.ndarray,
    propensity: np.ndarray,
    bootstrap: np.ndarray,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    quality_contribution = (1.0 - premium_share) * dr0 + premium_share * dr1
    cost = (1.0 - premium_share) * cost0 + premium_share * cost1
    quality, quality_low, quality_high = bootstrap_mean(quality_contribution, bootstrap)
    mean_cost, cost_low, cost_high = bootstrap_mean(cost, bootstrap)
    weights = np.where(
        action == 1,
        premium_share / propensity,
        (1.0 - premium_share) / (1.0 - propensity),
    )
    snips = float(np.sum(weights * outcome) / np.sum(weights))
    row = {
        "policy": "random_at_budget",
        "premium_share_target": round(float(premium_share), 4),
        "premium_share_actual": round(float(premium_share), 4),
        "threshold": "",
        "mean_input_cost_usd": round(mean_cost, 8),
        "cost_ci_low": round(cost_low, 8),
        "cost_ci_high": round(cost_high, 8),
        "aipw_operational_proxy": round(quality, 6),
        "quality_ci_low": round(quality_low, 6),
        "quality_ci_high": round(quality_high, 6),
        "snips_operational_proxy": round(snips, 6),
        "logged_action_match_rate": 1.0,
        "effective_sample_size": round(effective_sample_size(weights), 2),
        "max_importance_weight": round(float(np.max(weights)), 3),
        "guard_rate": 0.0,
        "n_test": int(len(action)),
    }
    return row, quality_contribution, cost


def choose_training_share(
    scores: np.ndarray,
    guard: np.ndarray,
    dr0: np.ndarray,
    dr1: np.ndarray,
    cost0: np.ndarray,
    cost1: np.ndarray,
    validation_groups: np.ndarray,
    *,
    guarded: bool,
) -> tuple[float, list[dict[str, Any]]]:
    premium_value = float(np.mean(dr1))
    candidates: list[dict[str, Any]] = []
    for share in SHARES:
        threshold = (
            guarded_threshold(scores, guard, float(share))
            if guarded
            else threshold_for_share(scores, float(share))
        )
        decision = scores >= threshold
        if guarded:
            decision = decision | guard
        quality = float(np.mean(np.where(decision, dr1, dr0)))
        cost = float(np.mean(np.where(decision, cost1, cost0)))
        difference = np.where(decision, dr1, dr0) - dr1
        fold_differences = [
            float(np.mean(difference[validation_groups == group]))
            for group in sorted(set(validation_groups.tolist()))
        ]
        standard_error = float(np.std(difference, ddof=1) / math.sqrt(len(difference)))
        one_sided_lower = float(np.mean(difference) - 1.645 * standard_error)
        stable_noninferiority = (
            min(fold_differences) >= -NONINFERIORITY_MARGIN
            and one_sided_lower >= -NONINFERIORITY_MARGIN
        )
        candidates.append(
            {
                "premium_share_target": float(share),
                "premium_share_actual": float(np.mean(decision)),
                "threshold": float(threshold),
                "training_aipw_proxy": quality,
                "training_mean_input_cost_usd": cost,
                "paired_difference_vs_premium": float(np.mean(difference)),
                "one_sided_95pct_lower": one_sided_lower,
                "worst_crossfit_fold_difference": min(fold_differences),
                "meets_point_noninferiority": quality >= premium_value - NONINFERIORITY_MARGIN,
                "meets_stable_noninferiority": stable_noninferiority,
            }
        )
    eligible = [candidate for candidate in candidates if candidate["meets_stable_noninferiority"]]
    selected = min(eligible, key=lambda candidate: candidate["training_mean_input_cost_usd"])
    return float(selected["premium_share_target"]), candidates


def prepare_split(
    supported: list[dict[str, Any]],
    salt: str,
) -> dict[str, Any]:
    train = [record for record in supported if split_name(record["row"], salt) == "train"]
    test = [record for record in supported if split_name(record["row"], salt) == "test"]
    x_train, a_train, y_train, c0_train, c1_train = arrays(train)
    x_test, a_test, y_test, c0_test, c1_test = arrays(test)
    folds = np.asarray([fold_id(record["row"], salt) for record in train], dtype=int)

    e_cv, mu0_cv, mu1_cv = crossfit_predictions(x_train, a_train, y_train, folds)
    dr0_train, dr1_train = doubly_robust_potential_outcomes(
        a_train, y_train, e_cv, mu0_cv, mu1_cv
    )
    full_model = fit_nuisance(x_train, a_train, y_train)
    e_test, mu0_test, mu1_test = full_model.predict(x_test)
    dr0_test, dr1_test = doubly_robust_potential_outcomes(
        a_test, y_test, e_test, mu0_test, mu1_test
    )

    train_novelty = full_model.standardizer.novelty(x_train)
    test_novelty = full_model.standardizer.novelty(x_test)
    guard_cutoff = float(np.quantile(train_novelty, GUARD_QUANTILE))
    guard_train = train_novelty > guard_cutoff
    guard_test = test_novelty > guard_cutoff

    benefit_cv = mu1_cv - mu0_cv
    selected_value_share, value_training = choose_training_share(
        benefit_cv,
        guard_train,
        dr0_train,
        dr1_train,
        c0_train,
        c1_train,
        folds,
        guarded=True,
    )
    prompt_index = FEATURE_NAMES.index("log_prompt_tokens")
    prompt_low = float(np.quantile(x_train[:, prompt_index], 0.10))
    prompt_high = float(np.quantile(x_train[:, prompt_index], 0.90))
    heuristic_train = heuristic_score(x_train, prompt_low, prompt_high)
    heuristic_test = heuristic_score(x_test, prompt_low, prompt_high)
    selected_heuristic_share, heuristic_training = choose_training_share(
        heuristic_train,
        np.zeros(len(train), dtype=bool),
        dr0_train,
        dr1_train,
        c0_train,
        c1_train,
        folds,
        guarded=False,
    )

    _, mu0_train_full, mu1_train_full = full_model.predict(x_train)
    benefit_train_full = mu1_train_full - mu0_train_full
    benefit_test = mu1_test - mu0_test
    return {
        "train": train,
        "test": test,
        "x_train": x_train,
        "x_test": x_test,
        "a_test": a_test,
        "y_test": y_test,
        "c0_train": c0_train,
        "c1_train": c1_train,
        "c0_test": c0_test,
        "c1_test": c1_test,
        "e_test": e_test,
        "dr0_test": dr0_test,
        "dr1_test": dr1_test,
        "full_model": full_model,
        "benefit_train_full": benefit_train_full,
        "benefit_test": benefit_test,
        "guard_train": guard_train,
        "guard_test": guard_test,
        "guard_cutoff": guard_cutoff,
        "heuristic_train": heuristic_train,
        "heuristic_test": heuristic_test,
        "prompt_low": prompt_low,
        "prompt_high": prompt_high,
        "selected_value_share": selected_value_share,
        "selected_heuristic_share": selected_heuristic_share,
        "value_training": value_training,
        "heuristic_training": heuristic_training,
    }


def decisions_for_share(
    split: dict[str, Any],
    policy: str,
    share: float,
) -> tuple[np.ndarray, float]:
    if policy == "guarded_value_router":
        threshold = guarded_threshold(
            split["benefit_train_full"], split["guard_train"], share
        )
        decision = (split["benefit_test"] >= threshold) | split["guard_test"]
        return decision, threshold
    threshold = threshold_for_share(split["heuristic_train"], share)
    return split["heuristic_test"] >= threshold, threshold


def pareto_flags(rows: list[dict[str, Any]]) -> None:
    for row in rows:
        cost = float(row["mean_input_cost_usd"])
        quality = float(row["aipw_operational_proxy"])
        dominated = any(
            float(other["mean_input_cost_usd"]) <= cost
            and float(other["aipw_operational_proxy"]) >= quality
            and (
                float(other["mean_input_cost_usd"]) < cost
                or float(other["aipw_operational_proxy"]) > quality
            )
            for other in rows
        )
        row["pareto_efficient_point_estimate"] = not dominated


def evaluate_primary(
    split: dict[str, Any],
    bootstrap_draws: int,
    seed: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n_test = len(split["test"])
    bootstrap = rng.integers(0, n_test, size=(bootstrap_draws, n_test))
    frontier: list[dict[str, Any]] = []
    contributions: dict[str, np.ndarray] = {}
    costs: dict[str, np.ndarray] = {}
    decisions: dict[str, np.ndarray] = {}

    for share in SHARES:
        value_decision, value_threshold = decisions_for_share(
            split, "guarded_value_router", float(share)
        )
        value_row, value_contrib, value_cost = policy_row(
            "guarded_value_router",
            float(share),
            value_threshold,
            value_decision,
            split["dr0_test"],
            split["dr1_test"],
            split["c0_test"],
            split["c1_test"],
            split["a_test"],
            split["y_test"],
            split["e_test"],
            bootstrap,
            float(np.mean(split["guard_test"])),
        )
        frontier.append(value_row)

        heuristic_decision, heuristic_threshold = decisions_for_share(
            split, "complexity_heuristic", float(share)
        )
        heuristic_row, heuristic_contrib, heuristic_cost = policy_row(
            "complexity_heuristic",
            float(share),
            heuristic_threshold,
            heuristic_decision,
            split["dr0_test"],
            split["dr1_test"],
            split["c0_test"],
            split["c1_test"],
            split["a_test"],
            split["y_test"],
            split["e_test"],
            bootstrap,
        )
        frontier.append(heuristic_row)

        random_policy, _, _ = random_row(
            float(share),
            split["dr0_test"],
            split["dr1_test"],
            split["c0_test"],
            split["c1_test"],
            split["a_test"],
            split["y_test"],
            split["e_test"],
            bootstrap,
        )
        frontier.append(random_policy)

        if abs(float(share) - split["selected_value_share"]) < 1e-9:
            contributions["selected_value_router"] = value_contrib
            costs["selected_value_router"] = value_cost
            decisions["selected_value_router"] = value_decision
            selected_value = value_row
        if abs(float(share) - split["selected_heuristic_share"]) < 1e-9:
            contributions["selected_heuristic"] = heuristic_contrib
            costs["selected_heuristic"] = heuristic_cost
            decisions["selected_heuristic"] = heuristic_decision
            selected_heuristic = heuristic_row

    always_efficient_decision = np.zeros(n_test, dtype=bool)
    always_premium_decision = np.ones(n_test, dtype=bool)
    always_efficient, efficient_contrib, efficient_cost = policy_row(
        "always_efficient",
        0.0,
        None,
        always_efficient_decision,
        split["dr0_test"], split["dr1_test"],
        split["c0_test"], split["c1_test"],
        split["a_test"], split["y_test"], split["e_test"], bootstrap,
    )
    always_premium, premium_contrib, premium_cost = policy_row(
        "always_premium",
        1.0,
        None,
        always_premium_decision,
        split["dr0_test"], split["dr1_test"],
        split["c0_test"], split["c1_test"],
        split["a_test"], split["y_test"], split["e_test"], bootstrap,
    )

    selected_cost = float(selected_value["mean_input_cost_usd"])
    mean_c0 = float(np.mean(split["c0_test"]))
    mean_delta_cost = float(np.mean(split["c1_test"] - split["c0_test"]))
    matched_random_share = float(np.clip((selected_cost - mean_c0) / mean_delta_cost, 0.0, 1.0))
    matched_random, random_contrib, random_cost = random_row(
        matched_random_share,
        split["dr0_test"], split["dr1_test"],
        split["c0_test"], split["c1_test"],
        split["a_test"], split["y_test"], split["e_test"], bootstrap,
    )
    matched_random["policy"] = "random_at_matched_cost"

    observed_costs = np.asarray([record["logged_cost"] for record in split["test"]])
    observed_outcomes = split["y_test"]
    observed_cost, observed_cost_low, observed_cost_high = bootstrap_mean(
        observed_costs, bootstrap
    )
    observed_quality, observed_quality_low, observed_quality_high = bootstrap_mean(
        observed_outcomes, bootstrap
    )
    observed = {
        "policy": "observed_behavior_descriptive",
        "premium_share_actual": round(float(np.mean(split["a_test"])), 4),
        "mean_input_cost_usd": round(observed_cost, 8),
        "cost_ci_low": round(observed_cost_low, 8),
        "cost_ci_high": round(observed_cost_high, 8),
        "aipw_operational_proxy": round(observed_quality, 6),
        "quality_ci_low": round(observed_quality_low, 6),
        "quality_ci_high": round(observed_quality_high, 6),
        "n_test": n_test,
        "note": "descriptive factual point; not an intervention",
    }

    contributions.update(
        {
            "always_efficient": efficient_contrib,
            "always_premium": premium_contrib,
            "random_at_matched_cost": random_contrib,
        }
    )
    costs.update(
        {
            "always_efficient": efficient_cost,
            "always_premium": premium_cost,
            "random_at_matched_cost": random_cost,
        }
    )
    decisions.update(
        {
            "always_efficient": always_efficient_decision,
            "always_premium": always_premium_decision,
        }
    )
    comparison = [
        always_efficient,
        always_premium,
        selected_heuristic,
        selected_value,
        matched_random,
        observed,
    ]
    pareto_flags(frontier)

    difference = contributions["selected_value_router"] - premium_contrib
    difference_mean, difference_low, difference_high = bootstrap_mean(difference, bootstrap)
    random_difference = contributions["selected_value_router"] - random_contrib
    random_mean, random_low, random_high = bootstrap_mean(random_difference, bootstrap)
    premium_cost_mean = float(always_premium["mean_input_cost_usd"])
    observed_cost_mean = float(observed["mean_input_cost_usd"])
    summary = {
        "policy": "sticky guarded value router",
        "training_selected_premium_share": split["selected_value_share"],
        "heldout_actual_premium_share": selected_value["premium_share_actual"],
        "heldout_structural_guard_rate": round(float(np.mean(split["guard_test"])), 6),
        "heldout_mean_input_cost_usd": selected_value["mean_input_cost_usd"],
        "heldout_aipw_operational_proxy": selected_value["aipw_operational_proxy"],
        "heldout_snips_operational_proxy": selected_value["snips_operational_proxy"],
        "always_premium_mean_input_cost_usd": always_premium["mean_input_cost_usd"],
        "always_premium_aipw_operational_proxy": always_premium["aipw_operational_proxy"],
        "input_cost_saving_vs_always_premium_pct": round(
            100.0 * (1.0 - selected_cost / premium_cost_mean), 3
        ),
        "input_cost_saving_vs_observed_behavior_pct": round(
            100.0 * (1.0 - selected_cost / observed_cost_mean), 3
        ),
        "paired_proxy_difference_vs_premium": round(difference_mean, 6),
        "paired_proxy_difference_vs_premium_ci_low": round(difference_low, 6),
        "paired_proxy_difference_vs_premium_ci_high": round(difference_high, 6),
        "declared_training_noninferiority_margin": NONINFERIORITY_MARGIN,
        "heldout_noninferior_at_declared_margin": bool(
            difference_low >= -NONINFERIORITY_MARGIN
        ),
        "paired_proxy_difference_vs_random_matched_cost": round(random_mean, 6),
        "paired_proxy_difference_vs_random_ci_low": round(random_low, 6),
        "paired_proxy_difference_vs_random_ci_high": round(random_high, 6),
        "quality_proxy_definition": "75% tool-output reliability + 25% call/output resolution",
        "quality_is_semantic_correctness": False,
        "tokens": "serialized characters / 4 estimate; tools included",
        "output_cost_included": False,
    }
    return {
        "frontier": frontier,
        "comparison": comparison,
        "summary": summary,
        "contributions": contributions,
        "costs": costs,
        "decisions": decisions,
        "selected_value": selected_value,
        "selected_heuristic": selected_heuristic,
        "matched_random": matched_random,
        "bootstrap": bootstrap,
    }


def generalization_rows(split: dict[str, Any], evaluated: dict[str, Any]) -> list[dict[str, Any]]:
    decision = evaluated["decisions"]["selected_value_router"]
    contribution = evaluated["contributions"]["selected_value_router"]
    premium_contribution = evaluated["contributions"]["always_premium"]
    cost = evaluated["costs"]["selected_value_router"]
    prompt = split["x_test"][:, FEATURE_NAMES.index("log_prompt_tokens")]
    q1, q2, q3 = np.quantile(prompt, [0.25, 0.50, 0.75])
    groups: list[tuple[str, np.ndarray]] = [
        ("all_heldout", np.ones(len(prompt), dtype=bool)),
        ("provider_claude", np.asarray([r["provider"] == "claude" for r in split["test"]])),
        ("provider_gpt", np.asarray([r["provider"] == "gpt" for r in split["test"]])),
        ("structurally_in_support", ~split["guard_test"]),
        ("structural_guard_fallback", split["guard_test"]),
        ("prompt_length_q1", prompt <= q1),
        ("prompt_length_q2", (prompt > q1) & (prompt <= q2)),
        ("prompt_length_q3", (prompt > q2) & (prompt <= q3)),
        ("prompt_length_q4", prompt > q3),
    ]
    rows: list[dict[str, Any]] = []
    for name, mask in groups:
        if not np.any(mask):
            continue
        difference = contribution[mask] - premium_contribution[mask]
        rows.append(
            {
                "group": name,
                "n": int(np.sum(mask)),
                "premium_share": round(float(np.mean(decision[mask])), 6),
                "mean_input_cost_usd": round(float(np.mean(cost[mask])), 8),
                "aipw_operational_proxy": round(float(np.mean(contribution[mask])), 6),
                "proxy_difference_vs_always_premium": round(float(np.mean(difference)), 6),
            }
        )
    return rows


def stability_rows(
    supported: list[dict[str, Any]],
    salts: list[str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index, salt in enumerate(salts):
        split = prepare_split(supported, salt)
        share = split["selected_value_share"]
        decision, _ = decisions_for_share(split, "guarded_value_router", share)
        contribution = np.where(decision, split["dr1_test"], split["dr0_test"])
        cost = np.where(decision, split["c1_test"], split["c0_test"])
        premium = split["dr1_test"]
        rows.append(
            {
                "split": index + 1,
                "n_train": len(split["train"]),
                "n_test": len(split["test"]),
                "training_selected_premium_share": share,
                "heldout_actual_premium_share": round(float(np.mean(decision)), 6),
                "heldout_guard_rate": round(float(np.mean(split["guard_test"])), 6),
                "heldout_mean_input_cost_usd": round(float(np.mean(cost)), 8),
                "heldout_aipw_operational_proxy": round(float(np.mean(contribution)), 6),
                "heldout_proxy_difference_vs_premium": round(
                    float(np.mean(contribution - premium)), 6
                ),
                "heldout_cost_saving_vs_premium_pct": round(
                    100.0 * (1.0 - float(np.mean(cost)) / float(np.mean(split["c1_test"]))),
                    3,
                ),
            }
        )
    return rows


def plot_frontier(
    rows: list[dict[str, Any]],
    selected: dict[str, Any],
    comparison: list[dict[str, Any]],
    output: Path,
) -> None:
    fig, axis = plt.subplots(figsize=(11.0, 7.0))
    styles = {
        "guarded_value_router": (PURPLE, "-", 2.8, "Proposed: guarded value router"),
        "complexity_heuristic": (NAVY, "--", 2.2, "Interpretable complexity heuristic"),
        "random_at_budget": (GRAY, ":", 2.0, "Random routing"),
    }
    for policy, (color, line, width, label) in styles.items():
        group = sorted(
            [row for row in rows if row["policy"] == policy],
            key=lambda row: float(row["mean_input_cost_usd"]),
        )
        axis.plot(
            [row["mean_input_cost_usd"] for row in group],
            [row["aipw_operational_proxy"] for row in group],
            line,
            color=color,
            linewidth=width,
            marker="o",
            markersize=3.8,
            label=label,
        )
        if policy == "guarded_value_router":
            axis.fill_between(
                [row["mean_input_cost_usd"] for row in group],
                [row["quality_ci_low"] for row in group],
                [row["quality_ci_high"] for row in group],
                color=PURPLE,
                alpha=0.10,
            )

    axis.scatter(
        [selected["mean_input_cost_usd"]],
        [selected["aipw_operational_proxy"]],
        marker="*",
        s=320,
        color=PEACH,
        edgecolor=NAVY,
        linewidth=1.2,
        zorder=10,
        label="Showcased premium-budget point",
    )
    anchors = {row["policy"]: row for row in comparison}
    for name, short, marker in [
        ("always_efficient", "Always efficient", "s"),
        ("always_premium", "Always premium", "D"),
        ("observed_behavior_descriptive", "Observed (descriptive)", "X"),
    ]:
        row = anchors[name]
        axis.scatter(
            [row["mean_input_cost_usd"]],
            [row["aipw_operational_proxy"]],
            marker=marker,
            s=80,
            color=NAVY if name != "observed_behavior_descriptive" else GRAY,
            zorder=8,
        )
        axis.annotate(
            short,
            (row["mean_input_cost_usd"], row["aipw_operational_proxy"]),
            xytext=(7, -13 if name == "always_premium" else 8),
            textcoords="offset points",
            fontsize=9,
            color=NAVY,
        )

    axis.set_xlabel("Mean input cost / trajectory (USD; estimated tokens, cache-aware)")
    axis.set_ylabel("Held-out AIPW operational-quality proxy")
    axis.set_title("Five-fold out-of-fold cost–quality frontier", weight="bold")
    axis.grid(True, color="#E8E8EE", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, loc="lower right", fontsize=9)
    axis.text(
        0.0,
        -0.17,
        "Proxy = 75% tool-output reliability + 25% call/output resolution; not semantic correctness. "
        "Shading = row-bootstrap 95% CI. Output cost unavailable.",
        transform=axis.transAxes,
        fontsize=9,
        color=GRAY,
    )
    fig.tight_layout()
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)


def write_assumptions(path: Path, summary: dict[str, Any], supported_n: int) -> None:
    path.write_text(
        f"""# Assumptions, policy, and limitations

## What is actually estimated

- Unit: one complete trajectory snapshot per JSONL row, following Ivan's organizer
  clarification: no cross-row prefix grouping.
- Treatment contrast: exact provider-compatible pairs only: Claude sonnet-5 versus
  opus-5, and GPT terra versus sol. Other model generations and price extremes are
  excluded from quality OPE; supported cohort n={supported_n}.
- Outcome: 75% tool-output reliability plus 25% tool-call/output resolution. This is
  an operational execution proxy, not factual correctness, user satisfaction, or a
  proof that the chosen model is the literally "right" one.
- Primary OPE: AIPW with five-fold cross-fitted nuisance models for training selection;
  nuisance models are fit on train and evaluated once on held-out trajectories.
- Sensitivity OPE: self-normalized inverse-propensity weighting (SNIPS).

## Policy

- The router is sticky: it chooses one provider-compatible model before the trajectory
  begins. This preserves prefix caching and avoids unsupported call-level quality claims.
- The value score is predicted premium-minus-efficient operational benefit from 21
  opening-only structural features. No assistant message or tool output enters routing.
- The operating point is chosen on train as the cheapest candidate no more than
  {NONINFERIORITY_MARGIN:.3f} proxy points below always premium.
- Structural novelty above the train {GUARD_QUANTILE:.1%} RMS-z quantile defaults to
  premium. This catches extreme prompt/tool structure, not unseen semantics.

## Cost

- Input tokens are estimated as serialized characters / 4 because `usage` is absent.
- Tool definitions are included. Shared item prefixes and repeated tool schemas are
  billed at cache-read price only for consecutive calls on the same model.
- Output cost is excluded because the final outputs and usage are missing.
- The frontier prices provider-compatible representatives: sonnet-5/opus-5 and
  terra/sol. All-luna and all-fable are cost-only sensitivity bounds, not quality points.

## Causal assumptions and weakest point

1. Conditional exchangeability: after the 21 opening features, logged model assignment
   has no unmeasured cause of the operational outcome. This is untestable and likely
   imperfect in production logs.
2. Positivity: both efficient and premium actions occur for comparable openings. We
   report propensity range, effective sample size, and maximum weights.
3. Consistency: routing to the named representative recreates the treatment observed in
   the exact-pair cohort. Provider/tool style is held fixed.
4. Stable proxy: error-string parsing and call-id resolution mean the same thing across
   providers. The proxy has a ceiling effect and can miss subtle or semantic failures.

The weakest point is the outcome, not the cost: operational cleanliness can remain high
while the answer is wrong. The production gate is a randomized shadow test with human or
judge labels, especially for structurally guarded and semantically novel traffic.

## Held-out result (generated, not hand-entered)

- Selected premium share: {summary['heldout_actual_premium_share']:.1%}.
- Estimated input cost: ${summary['heldout_mean_input_cost_usd']:.6f}/trajectory.
- AIPW operational proxy: {summary['heldout_aipw_operational_proxy']:.4f}.
- Saving versus always premium: {summary['input_cost_saving_vs_always_premium_pct']:.1f}%.
- Paired proxy difference versus always premium: {summary['paired_proxy_difference_vs_premium']:+.4f}
  [{summary['paired_proxy_difference_vs_premium_ci_low']:+.4f},
  {summary['paired_proxy_difference_vs_premium_ci_high']:+.4f}].
""",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("export", nargs="?", default="export")
    parser.add_argument("--output", default="submission/results")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260823)
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    all_records = build_records(list(iter_trajectories(args.export)))
    supported = [record for record in all_records if record["action"] is not None]
    split = prepare_split(supported, PRIMARY_SALT)
    evaluated = evaluate_primary(split, args.bootstrap, args.seed)
    summary = evaluated["summary"]

    write_csv(output / "frontier.csv", evaluated["frontier"])
    write_csv(output / "selected_policy_comparison.csv", evaluated["comparison"])
    write_csv(
        output / "training_policy_selection.csv",
        [
            {"policy": "guarded_value_router", **row}
            for row in split["value_training"]
        ]
        + [
            {"policy": "complexity_heuristic", **row}
            for row in split["heuristic_training"]
        ],
    )
    write_csv(output / "generalization_checks.csv", generalization_rows(split, evaluated))
    write_csv(
        output / "split_stability.csv",
        stability_rows(supported, [f"viktor-robustness-{i}" for i in range(1, 6)]),
    )

    selected_share = split["selected_value_share"]
    selected_threshold = guarded_threshold(
        split["benefit_train_full"], split["guard_train"], selected_share
    )
    config = {
        "policy": "sticky_guarded_value_router",
        "feature_names": FEATURE_NAMES,
        "model": split["full_model"].to_jsonable(),
        "benefit_threshold": selected_threshold,
        "guard_metric": "RMS standardized distance from training mean",
        "guard_cutoff": split["guard_cutoff"],
        "guard_quantile": GUARD_QUANTILE,
        "selected_premium_share_train": selected_share,
        "representatives": {
            "claude": {"efficient": "claude-sonnet-5", "premium": "claude-opus-5"},
            "gpt": {"efficient": "gpt-5.6-terra", "premium": "gpt-5.6-sol"},
        },
        "sticky": True,
        "noninferiority_margin": NONINFERIORITY_MARGIN,
    }
    (output / "router_model.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    (output / "headline_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    counts = Counter(record["model"] for record in all_records)
    dataset_summary = {
        "trajectories": len(all_records),
        "unique_opening_requests": len({trajectory_id(record["row"]) for record in all_records}),
        "reconstructed_calls": sum(record["calls"] for record in all_records),
        "models": dict(counts),
        "quality_ope_exact_pair_cohort": len(supported),
        "train": len(split["train"]),
        "heldout": len(split["test"]),
        "mean_observed_operational_proxy_supported_cohort": round(
            float(np.mean([record["outcome"] for record in supported])), 6
        ),
        "rows_with_tool_outputs_supported_cohort": sum(record["tool_outputs"] > 0 for record in supported),
        "row_interpretation": "one complete trajectory snapshot per row; no cross-row grouping",
        "token_estimator": "serialized characters / 4; tools included",
        "output_cost_included": False,
    }
    (output / "dataset_summary.json").write_text(
        json.dumps(dataset_summary, indent=2) + "\n", encoding="utf-8"
    )

    with (output / "routes.jsonl").open("w", encoding="utf-8") as handle:
        decision = evaluated["decisions"]["selected_value_router"]
        for index, record in enumerate(split["test"]):
            premium = bool(decision[index])
            handle.write(
                json.dumps(
                    {
                        "trajectory": record["id"],
                        "split": "heldout",
                        "provider_style": record["provider"],
                        "logged_model": record["model"],
                        "routed_model": representative_model(record["row"], premium),
                        "premium": premium,
                        "structural_guard": bool(split["guard_test"][index]),
                        "estimated_input_cost_usd": round(
                            record["premium_cost"] if premium else record["efficient_cost"], 8
                        ),
                    }
                )
                + "\n"
            )

    absolute_bounds = [
        {
            "policy": "all_gpt_luna_cost_only",
            "mean_input_cost_usd": round(float(np.mean([r["luna_cost"] for r in split["test"]])), 8),
            "quality": "not identified from exact-pair OPE",
        },
        {
            "policy": "all_claude_fable_cost_only",
            "mean_input_cost_usd": round(float(np.mean([r["fable_cost"] for r in split["test"]])), 8),
            "quality": "not identified from exact-pair OPE",
        },
    ]
    write_csv(output / "price_only_edge_cases.csv", absolute_bounds)
    write_assumptions(output / "ASSUMPTIONS_AND_LIMITATIONS.md", summary, len(supported))
    plot_frontier(
        evaluated["frontier"],
        evaluated["selected_value"],
        evaluated["comparison"],
        output / "frontier.png",
    )

    print(
        f"trajectories={len(all_records)} exact-pair OPE cohort={len(supported)} "
        f"train={len(split['train'])} heldout={len(split['test'])}"
    )
    print(
        f"selected guarded router: premium={summary['heldout_actual_premium_share']:.1%} "
        f"input_cost=${summary['heldout_mean_input_cost_usd']:.6f}/trajectory "
        f"AIPW_proxy={summary['heldout_aipw_operational_proxy']:.4f}"
    )
    print(
        f"vs always premium: input cost {summary['input_cost_saving_vs_always_premium_pct']:.1f}% lower; "
        f"paired proxy delta={summary['paired_proxy_difference_vs_premium']:+.4f} "
        f"[{summary['paired_proxy_difference_vs_premium_ci_low']:+.4f}, "
        f"{summary['paired_proxy_difference_vs_premium_ci_high']:+.4f}]"
    )
    print(f"wrote rerunnable aggregate artifacts to {output}")


if __name__ == "__main__":
    main()
