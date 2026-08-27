#!/usr/bin/env python3
"""Reproduce the final five-fold out-of-fold router frontier and submission artifacts.

The showcased operating point is a locked capacity budget (75% premium), not a
quality-optimized point selected from the resulting curve. Every trajectory's route and
AIPW score come from models fit on the other four outer folds.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from router_core import (
    FEATURE_NAMES,
    HEURISTIC_WEIGHTS,
    capacity_class,
    constant_route,
    doubly_robust_potential_outcomes,
    fit_nuisance,
    fold_id,
    guarded_threshold,
    heuristic_score,
    iter_trajectories,
    representative_model,
    threshold_for_share,
    trajectory_id,
)
from run_evaluation import (
    GUARD_QUANTILE,
    NAVY,
    PEACH,
    PRIMARY_SALT,
    PURPLE,
    SHARES,
    arrays,
    bootstrap_mean,
    build_records,
    generalization_rows,
    pareto_flags,
    plot_frontier,
    policy_row,
    random_row,
    write_csv,
)


OUTER_SALT = "viktor-final-fivefold-v1"
OPERATING_PREMIUM_SHARE = 0.75


def make_fold(records: list[dict[str, Any]], heldout_fold: int) -> dict[str, Any]:
    train = [
        record for record in records
        if fold_id(record["row"], OUTER_SALT) != heldout_fold
    ]
    test = [
        record for record in records
        if fold_id(record["row"], OUTER_SALT) == heldout_fold
    ]
    x_train, a_train, y_train, c0_train, c1_train = arrays(train)
    x_test, a_test, y_test, c0_test, c1_test = arrays(test)
    model = fit_nuisance(x_train, a_train, y_train)
    propensity, mu0_test, mu1_test = model.predict(x_test)
    dr0, dr1 = doubly_robust_potential_outcomes(
        a_test, y_test, propensity, mu0_test, mu1_test
    )
    _, mu0_train, mu1_train = model.predict(x_train)
    value_train = mu1_train - mu0_train
    value_test = mu1_test - mu0_test
    novelty_train = model.standardizer.novelty(x_train)
    novelty_test = model.standardizer.novelty(x_test)
    guard_cutoff = float(np.quantile(novelty_train, GUARD_QUANTILE))
    guard_train = novelty_train > guard_cutoff
    guard_test = novelty_test > guard_cutoff
    prompt_index = FEATURE_NAMES.index("log_prompt_tokens")
    prompt_low = float(np.quantile(x_train[:, prompt_index], 0.10))
    prompt_high = float(np.quantile(x_train[:, prompt_index], 0.90))
    return {
        "fold": heldout_fold,
        "train": train,
        "test": test,
        "x_test": x_test,
        "a_test": a_test,
        "y_test": y_test,
        "c0_test": c0_test,
        "c1_test": c1_test,
        "propensity": propensity,
        "dr0": dr0,
        "dr1": dr1,
        "value_train": value_train,
        "value_test": value_test,
        "guard_train": guard_train,
        "guard_test": guard_test,
        "heuristic_train": heuristic_score(x_train, prompt_low, prompt_high),
        "heuristic_test": heuristic_score(x_test, prompt_low, prompt_high),
    }


def concatenate(folds: list[dict[str, Any]], key: str) -> np.ndarray:
    return np.concatenate([fold[key] for fold in folds])


def fold_decisions(
    fold: dict[str, Any],
    policy: str,
    share: float,
) -> np.ndarray:
    if policy == "guarded_value_router":
        threshold = guarded_threshold(
            fold["value_train"], fold["guard_train"], share
        )
        return (fold["value_test"] >= threshold) | fold["guard_test"]
    threshold = threshold_for_share(fold["heuristic_train"], share)
    return fold["heuristic_test"] >= threshold


def evaluate_crossfit(
    folds: list[dict[str, Any]],
    bootstrap_draws: int,
    seed: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    records = sum([fold["test"] for fold in folds], [])
    action = concatenate(folds, "a_test")
    outcome = concatenate(folds, "y_test")
    cost0 = concatenate(folds, "c0_test")
    cost1 = concatenate(folds, "c1_test")
    propensity = concatenate(folds, "propensity")
    dr0 = concatenate(folds, "dr0")
    dr1 = concatenate(folds, "dr1")
    guard = concatenate(folds, "guard_test").astype(bool)
    features = concatenate(folds, "x_test")
    bootstrap = rng.integers(0, len(records), size=(bootstrap_draws, len(records)))

    frontier: list[dict[str, Any]] = []
    decision_by_policy_share: dict[tuple[str, float], np.ndarray] = {}
    contribution_by_policy_share: dict[tuple[str, float], np.ndarray] = {}
    cost_by_policy_share: dict[tuple[str, float], np.ndarray] = {}
    row_by_policy_share: dict[tuple[str, float], dict[str, Any]] = {}

    for share_value in SHARES:
        share = float(share_value)
        for policy in ("guarded_value_router", "complexity_heuristic"):
            decision = np.concatenate(
                [fold_decisions(fold, policy, share) for fold in folds]
            )
            row, contribution, cost = policy_row(
                policy,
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
                float(np.mean(guard)) if policy == "guarded_value_router" else 0.0,
            )
            frontier.append(row)
            key = (policy, round(share, 4))
            decision_by_policy_share[key] = decision
            contribution_by_policy_share[key] = contribution
            cost_by_policy_share[key] = cost
            row_by_policy_share[key] = row
        random_policy, random_contribution, random_cost = random_row(
            share, dr0, dr1, cost0, cost1, action, outcome, propensity, bootstrap
        )
        frontier.append(random_policy)
        key = ("random_at_budget", round(share, 4))
        contribution_by_policy_share[key] = random_contribution
        cost_by_policy_share[key] = random_cost
        row_by_policy_share[key] = random_policy

    operating_key = ("guarded_value_router", OPERATING_PREMIUM_SHARE)
    heuristic_key = ("complexity_heuristic", OPERATING_PREMIUM_SHARE)
    selected = row_by_policy_share[operating_key]
    selected_decision = decision_by_policy_share[operating_key]
    selected_contribution = contribution_by_policy_share[operating_key]
    selected_cost = cost_by_policy_share[operating_key]

    efficient_decision = np.zeros(len(records), dtype=bool)
    premium_decision = np.ones(len(records), dtype=bool)
    always_efficient, efficient_contribution, efficient_cost = policy_row(
        "always_efficient", 0.0, None, efficient_decision,
        dr0, dr1, cost0, cost1, action, outcome, propensity, bootstrap,
    )
    always_premium, premium_contribution, premium_cost = policy_row(
        "always_premium", 1.0, None, premium_decision,
        dr0, dr1, cost0, cost1, action, outcome, propensity, bootstrap,
    )

    mean_c0 = float(np.mean(cost0))
    mean_cost_delta = float(np.mean(cost1 - cost0))
    matched_random_share = float(
        np.clip((float(np.mean(selected_cost)) - mean_c0) / mean_cost_delta, 0.0, 1.0)
    )
    matched_random, random_contribution, random_cost = random_row(
        matched_random_share,
        dr0, dr1, cost0, cost1, action, outcome, propensity, bootstrap,
    )
    matched_random["policy"] = "random_at_matched_cost"

    observed_costs = np.asarray([record["logged_cost"] for record in records], dtype=float)
    observed_cost, observed_cost_low, observed_cost_high = bootstrap_mean(
        observed_costs, bootstrap
    )
    observed_quality, observed_quality_low, observed_quality_high = bootstrap_mean(
        outcome, bootstrap
    )
    observed = {
        "policy": "observed_behavior_descriptive",
        "premium_share_actual": round(float(np.mean(action)), 4),
        "mean_input_cost_usd": round(observed_cost, 8),
        "cost_ci_low": round(observed_cost_low, 8),
        "cost_ci_high": round(observed_cost_high, 8),
        "aipw_operational_proxy": round(observed_quality, 6),
        "quality_ci_low": round(observed_quality_low, 6),
        "quality_ci_high": round(observed_quality_high, 6),
        "n_test": len(records),
        "note": "descriptive factual point; not an intervention",
    }
    comparison = [
        always_efficient,
        always_premium,
        row_by_policy_share[heuristic_key],
        selected,
        matched_random,
        observed,
    ]
    pareto_flags(frontier)

    premium_difference = selected_contribution - premium_contribution
    premium_mean, premium_low, premium_high = bootstrap_mean(
        premium_difference, bootstrap
    )
    random_difference = selected_contribution - random_contribution
    random_mean, random_low, random_high = bootstrap_mean(random_difference, bootstrap)
    heuristic_difference = (
        selected_contribution - contribution_by_policy_share[heuristic_key]
    )
    heuristic_mean, heuristic_low, heuristic_high = bootstrap_mean(
        heuristic_difference, bootstrap
    )
    summary = {
        "policy": "sticky guarded value router",
        "evaluation": "five outer held-out folds; every trajectory scored out of fold",
        "declared_premium_budget_share": OPERATING_PREMIUM_SHARE,
        "out_of_fold_actual_premium_share": selected["premium_share_actual"],
        "out_of_fold_structural_guard_rate": round(float(np.mean(guard)), 6),
        "out_of_fold_mean_input_cost_usd": selected["mean_input_cost_usd"],
        "out_of_fold_aipw_operational_proxy": selected["aipw_operational_proxy"],
        "out_of_fold_snips_operational_proxy": selected["snips_operational_proxy"],
        "always_premium_mean_input_cost_usd": always_premium["mean_input_cost_usd"],
        "always_premium_aipw_operational_proxy": always_premium["aipw_operational_proxy"],
        "input_cost_saving_vs_always_premium_pct": round(
            100.0 * (1.0 - float(np.mean(selected_cost)) / float(np.mean(premium_cost))), 3
        ),
        "input_cost_saving_vs_observed_behavior_pct": round(
            100.0 * (1.0 - float(np.mean(selected_cost)) / observed_cost), 3
        ),
        "paired_proxy_difference_vs_always_premium": round(premium_mean, 6),
        "paired_proxy_difference_vs_premium_ci_low": round(premium_low, 6),
        "paired_proxy_difference_vs_premium_ci_high": round(premium_high, 6),
        "random_at_matched_cost_premium_share": round(matched_random_share, 6),
        "paired_proxy_difference_vs_random_matched_cost": round(random_mean, 6),
        "paired_proxy_difference_vs_random_ci_low": round(random_low, 6),
        "paired_proxy_difference_vs_random_ci_high": round(random_high, 6),
        "paired_proxy_difference_vs_heuristic_same_budget": round(heuristic_mean, 6),
        "paired_proxy_difference_vs_heuristic_ci_low": round(heuristic_low, 6),
        "paired_proxy_difference_vs_heuristic_ci_high": round(heuristic_high, 6),
        "propensity_min": round(float(np.min(propensity)), 6),
        "propensity_max": round(float(np.max(propensity)), 6),
        "propensity_fraction_at_clip": round(
            float(np.mean((propensity <= 0.0500001) | (propensity >= 0.9499999))), 6
        ),
        "quality_proxy_definition": "75% tool-output reliability + 25% call/output resolution",
        "quality_is_semantic_correctness": False,
        "tokens": "serialized characters / 4 estimate; tools included",
        "output_cost_included": False,
    }
    synthetic_split = {
        "x_test": features,
        "test": records,
        "guard_test": guard,
    }
    synthetic_evaluation = {
        "decisions": {"selected_value_router": selected_decision},
        "contributions": {
            "selected_value_router": selected_contribution,
            "always_premium": premium_contribution,
        },
        "costs": {"selected_value_router": selected_cost},
    }
    return {
        "records": records,
        "frontier": frontier,
        "comparison": comparison,
        "summary": summary,
        "selected": selected,
        "decision": selected_decision,
        "contribution": selected_contribution,
        "premium_contribution": premium_contribution,
        "cost": selected_cost,
        "guard": guard,
        "generalization": generalization_rows(synthetic_split, synthetic_evaluation),
    }


def fold_result_rows(folds: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for fold in folds:
        decision = fold_decisions(fold, "guarded_value_router", OPERATING_PREMIUM_SHARE)
        contribution = np.where(decision, fold["dr1"], fold["dr0"])
        cost = np.where(decision, fold["c1_test"], fold["c0_test"])
        premium = fold["dr1"]
        rows.append(
            {
                "heldout_fold": fold["fold"],
                "n_train": len(fold["train"]),
                "n_heldout": len(fold["test"]),
                "actual_premium_share": round(float(np.mean(decision)), 6),
                "guard_rate": round(float(np.mean(fold["guard_test"])), 6),
                "mean_input_cost_usd": round(float(np.mean(cost)), 8),
                "aipw_operational_proxy": round(float(np.mean(contribution)), 6),
                "difference_vs_always_premium": round(
                    float(np.mean(contribution - premium)), 6
                ),
                "input_cost_saving_vs_premium_pct": round(
                    100.0 * (1.0 - float(np.mean(cost)) / float(np.mean(fold["c1_test"]))),
                    3,
                ),
            }
        )
    return rows


def write_methodology(path: Path, summary: dict[str, Any], supported_n: int) -> None:
    path.write_text(
        f"""# Methodology, assumptions, and known weakness

## Decision and objective

We expose the full premium-budget frontier and showcase a declared 75% premium budget.
The router chooses once at trajectory start (sticky) so a model switch never destroys
prefix-cache value. For Claude-style tools it chooses sonnet-5 or opus-5; for GPT-style
tools it chooses terra or sol. Structural outliers default to premium.

## Generalization protocol

- Unit: one completed trajectory snapshot per row, following Ivan's public organizer
  clarification; no cross-row grouping.
- Exact-pair quality cohort: n={supported_n}. Quality OPE includes only sonnet-5 versus
  opus-5 and terra versus sol. Luna, Fable, and old generations are price-only bounds.
- Five deterministic outer folds by full opening-request hash. Every trajectory's route,
  propensity, and outcome regression are generated by a model fit on the other four folds.
- Router features are 21 opening-only counts: length, steps, tool schema, images, and
  named task categories. Assistant text and tool outputs never enter the router.
- Structural novelty is RMS standardized distance above the training {GUARD_QUANTILE:.1%}
  quantile; those rows fall back to premium. This is not semantic novelty detection.

## Off-policy evaluation

Primary: AIPW. Sensitivity: self-normalized IPS. Both require conditional exchangeability,
positivity, and consistency. We report propensity range, effective sample size, maximum
weight, fold results, provider groups, and prompt-length quartiles. AIPW is not magic: if
unmeasured task difficulty drove Viktor's logged model choice, both estimators remain biased.

## Quality and cost

The operational proxy is 75% tool-output reliability plus 25% call/output resolution.
It is not factual correctness or user satisfaction, has a ceiling effect, and can miss
semantic failures. This is the weakest point. The next production step is randomized shadow
traffic with a human or judge-model outcome.

Input tokens are estimated as serialized characters / 4 because usage is absent. Tool schemas
are included. Shared prefixes are charged at cache-read price only on consecutive same-model
calls. Output cost is excluded because output usage is absent.

## Out-of-fold operating point

- Actual premium share: {summary['out_of_fold_actual_premium_share']:.1%}
- Estimated input cost: ${summary['out_of_fold_mean_input_cost_usd']:.6f}/trajectory
- AIPW operational proxy: {summary['out_of_fold_aipw_operational_proxy']:.4f}
- Saving versus always premium: {summary['input_cost_saving_vs_always_premium_pct']:.1f}%
- Proxy difference versus always premium: {summary['paired_proxy_difference_vs_always_premium']:+.4f}
  [{summary['paired_proxy_difference_vs_premium_ci_low']:+.4f},
  {summary['paired_proxy_difference_vs_premium_ci_high']:+.4f}]
- Proxy difference versus random at matched cost: {summary['paired_proxy_difference_vs_random_matched_cost']:+.4f}
  [{summary['paired_proxy_difference_vs_random_ci_low']:+.4f},
  {summary['paired_proxy_difference_vs_random_ci_high']:+.4f}]

Do not claim literal model-selection accuracy: the export has no correct-model label.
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
    folds = [make_fold(supported, heldout) for heldout in range(5)]
    evaluated = evaluate_crossfit(folds, args.bootstrap, args.seed)
    summary = evaluated["summary"]

    write_csv(output / "frontier.csv", evaluated["frontier"])
    write_csv(output / "selected_policy_comparison.csv", evaluated["comparison"])
    write_csv(output / "heldout_fold_results.csv", fold_result_rows(folds))
    write_csv(output / "generalization_checks.csv", evaluated["generalization"])
    (output / "headline_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    final_model = fit_nuisance(*arrays(supported)[:3])
    all_features = arrays(supported)[0]
    _, mu0, mu1 = final_model.predict(all_features)
    novelty = final_model.standardizer.novelty(all_features)
    guard_cutoff = float(np.quantile(novelty, GUARD_QUANTILE))
    guard = novelty > guard_cutoff
    threshold = guarded_threshold(mu1 - mu0, guard, OPERATING_PREMIUM_SHARE)
    config = {
        "policy": "sticky_guarded_value_router",
        "objective": "allocate a declared 75% premium-model budget",
        "feature_names": FEATURE_NAMES,
        "model": final_model.to_jsonable(),
        "benefit_threshold": threshold,
        "guard_metric": "RMS standardized distance from training mean",
        "guard_cutoff": guard_cutoff,
        "guard_quantile": GUARD_QUANTILE,
        "premium_budget_share": OPERATING_PREMIUM_SHARE,
        "representatives": {
            "claude": {"efficient": "claude-sonnet-5", "premium": "claude-opus-5"},
            "gpt": {"efficient": "gpt-5.6-terra", "premium": "gpt-5.6-sol"},
        },
        "sticky": True,
    }
    (output / "router_model.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )

    with (output / "routes.jsonl").open("w", encoding="utf-8") as handle:
        for index, record in enumerate(evaluated["records"]):
            premium = bool(evaluated["decision"][index])
            handle.write(
                json.dumps(
                    {
                        "trajectory": record["id"],
                        "evaluation": "held_out_outer_fold",
                        "outer_fold": fold_id(record["row"], OUTER_SALT),
                        "provider_style": record["provider"],
                        "logged_model": record["model"],
                        "routed_model": representative_model(record["row"], premium),
                        "premium": premium,
                        "structural_guard": bool(evaluated["guard"][index]),
                        "estimated_input_cost_usd": round(float(evaluated["cost"][index]), 8),
                    }
                )
                + "\n"
            )

    price_bounds = [
        {
            "policy": "all_gpt_luna_cost_only",
            "mean_input_cost_usd": round(float(np.mean([r["luna_cost"] for r in supported])), 8),
            "quality": "not identified from exact-pair OPE",
        },
        {
            "policy": "all_claude_fable_cost_only",
            "mean_input_cost_usd": round(float(np.mean([r["fable_cost"] for r in supported])), 8),
            "quality": "not identified from exact-pair OPE",
        },
    ]
    write_csv(output / "price_only_edge_cases.csv", price_bounds)
    dataset_summary = {
        "trajectories": len(all_records),
        "unique_opening_requests": len({trajectory_id(r["row"]) for r in all_records}),
        "reconstructed_calls": sum(r["calls"] for r in all_records),
        "models": dict(Counter(r["model"] for r in all_records)),
        "quality_ope_exact_pair_cohort": len(supported),
        "outer_folds": 5,
        "rows_scored_out_of_fold": len(evaluated["records"]),
        "rows_with_tool_outputs_in_ope_cohort": sum(r["tool_outputs"] > 0 for r in supported),
        "row_interpretation": "one complete trajectory snapshot per row; no cross-row grouping",
        "token_estimator": "serialized characters / 4; tools included",
        "output_cost_included": False,
    }
    (output / "dataset_summary.json").write_text(
        json.dumps(dataset_summary, indent=2) + "\n", encoding="utf-8"
    )
    write_methodology(output / "METHODOLOGY_AND_LIMITATIONS.md", summary, len(supported))
    plot_frontier(
        evaluated["frontier"],
        evaluated["selected"],
        evaluated["comparison"],
        output / "frontier.png",
    )

    print(
        f"trajectories={len(all_records)} exact-pair OPE cohort={len(supported)}; "
        "all cohort rows scored out of fold"
    )
    print(
        f"75% budget router: actual premium={summary['out_of_fold_actual_premium_share']:.1%} "
        f"input_cost=${summary['out_of_fold_mean_input_cost_usd']:.6f}/trajectory "
        f"AIPW_proxy={summary['out_of_fold_aipw_operational_proxy']:.4f}"
    )
    print(
        f"vs always premium: input cost {summary['input_cost_saving_vs_always_premium_pct']:.1f}% lower, "
        f"proxy delta={summary['paired_proxy_difference_vs_always_premium']:+.4f}; "
        f"vs random at matched cost: {summary['paired_proxy_difference_vs_random_matched_cost']:+.4f}"
    )
    print(f"wrote final artifacts to {output}")


if __name__ == "__main__":
    main()
