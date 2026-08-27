#!/usr/bin/env python3
"""Render the finished structural and LLM frontiers with one visual contract.

This script is plot-only. It reads existing CSV outputs and makes no API calls and no
model fits. Both figures use identical axis limits, series semantics, markers, and
uncertainty treatment so the distance assumptions can be compared visually.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MultipleLocator


PURPLE = "#6748FD"
NAVY = "#150079"
ORANGE = "#F2994A"
BLUE = "#2F80ED"
GRAY = "#77758A"
GRID = "#E5E4EA"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def numeric(row: dict[str, str], key: str) -> float:
    return float(row[key])


def policy_rows(rows: list[dict[str, str]], policy: str) -> list[dict[str, str]]:
    return sorted(
        [row for row in rows if row["policy"] == policy],
        key=lambda row: numeric(row, "mean_input_cost_usd"),
    )


def require_one(rows: list[dict[str, str]], policy: str) -> dict[str, str]:
    selected = [row for row in rows if row["policy"] == policy]
    if len(selected) != 1:
        raise ValueError(f"Expected exactly one {policy!r} row, got {len(selected)}")
    return selected[0]


def relevant_rows(
    frontier: list[dict[str, str]],
    router_policy: str,
    constants: list[dict[str, str]],
) -> list[dict[str, str]]:
    return (
        policy_rows(frontier, router_policy)
        + policy_rows(frontier, "random_at_budget")
        + constants
    )


def common_limits(groups: list[list[dict[str, str]]]) -> tuple[tuple[float, float], tuple[float, float]]:
    rows = [row for group in groups for row in group]
    x_low = min(numeric(row, "cost_ci_low") for row in rows)
    x_high = max(numeric(row, "cost_ci_high") for row in rows)
    y_low = min(numeric(row, "quality_ci_low") for row in rows)
    y_high = max(numeric(row, "quality_ci_high") for row in rows)
    x_pad = 0.035 * (x_high - x_low)
    y_pad = 0.10 * (y_high - y_low)
    return (x_low - x_pad, x_high + x_pad), (y_low - y_pad, y_high + y_pad)


def draw_frontier(
    *,
    frontier: list[dict[str, str]],
    router_policy: str,
    router_label: str,
    constants: list[dict[str, str]],
    x_limits: tuple[float, float],
    y_limits: tuple[float, float],
    output: Path,
) -> None:
    router = policy_rows(frontier, router_policy)
    random = policy_rows(frontier, "random_at_budget")
    always_efficient = require_one(constants, "always_efficient")
    always_premium = require_one(constants, "always_premium")

    # The guarded routers have a non-zero premium guard even at target share 0.
    # Prepend the separately evaluated always-efficient point so the visual band starts
    # at the true all-efficient baseline rather than at the first guarded policy.
    anchored_router = [always_efficient] + router
    router_x = np.asarray([numeric(row, "mean_input_cost_usd") for row in anchored_router])
    router_y = np.asarray([numeric(row, "aipw_operational_proxy") for row in anchored_router])
    router_low = np.asarray([numeric(row, "quality_ci_low") for row in anchored_router])
    router_high = np.asarray([numeric(row, "quality_ci_high") for row in anchored_router])
    random_x = np.asarray([numeric(row, "mean_input_cost_usd") for row in random])
    random_y = np.asarray([numeric(row, "aipw_operational_proxy") for row in random])

    fig, axis = plt.subplots(figsize=(8.8, 5.8))
    axis.fill_between(
        router_x,
        router_low,
        router_high,
        color=PURPLE,
        alpha=0.14,
        linewidth=0,
        label="Router 95% CI",
        zorder=1,
    )
    axis.plot(
        random_x,
        random_y,
        color=GRAY,
        linewidth=1.5,
        linestyle=(0, (4, 3)),
        marker="x",
        markersize=4.5,
        markeredgewidth=1.2,
        label="Random at same cost",
        zorder=2,
    )
    axis.plot(
        router_x,
        router_y,
        color=PURPLE,
        linewidth=2.25,
        marker="o",
        markersize=4.5,
        markerfacecolor="white",
        markeredgewidth=1.4,
        label=router_label,
        zorder=3,
    )

    for row, marker, color, label, size in (
        (always_efficient, "s", NAVY, "Always cheapest", 7.5),
        (always_premium, "*", ORANGE, "Always best model", 12.0),
    ):
        x = numeric(row, "mean_input_cost_usd")
        y = numeric(row, "aipw_operational_proxy")
        low = numeric(row, "quality_ci_low")
        high = numeric(row, "quality_ci_high")
        axis.errorbar(
            [x],
            [y],
            yerr=[[y - low], [high - y]],
            fmt=marker,
            markersize=size,
            color=color,
            markeredgecolor="white",
            markeredgewidth=0.8,
            elinewidth=1.2,
            capsize=3,
            label=label,
            zorder=5,
        )

    axis.set_xlim(*x_limits)
    axis.set_ylim(*y_limits)
    axis.xaxis.set_major_locator(MultipleLocator(0.05))
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"${value:.2f}"))
    axis.yaxis.set_major_locator(MultipleLocator(0.005))
    axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{100 * value:.1f}%"))
    axis.set_xlabel("Mean estimated input cost per trajectory")
    axis.set_ylabel("Held-out AIPW operational quality proxy")
    axis.grid(True, color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    handles, labels = axis.get_legend_handles_labels()
    order = [labels.index(name) for name in (
        router_label,
        "Router 95% CI",
        "Random at same cost",
        "Always cheapest",
        "Always best model",
    )]
    axis.legend(
        [handles[index] for index in order],
        [labels[index] for index in order],
        loc="lower right",
        frameon=False,
        fontsize=9,
        ncol=1,
    )
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)


def draw_routing_lift(
    *,
    features_frontier: list[dict[str, str]],
    llm_frontier: list[dict[str, str]],
    feature_constants: list[dict[str, str]],
    llm_constants: list[dict[str, str]],
    x_limits: tuple[float, float],
    output: Path,
) -> None:
    """Plot lift over matched-cost random with approximate standard errors.

    The saved frontier tables contain marginal confidence intervals, not paired
    bootstrap draws.  We therefore recover each marginal standard error from its
    reported 95% interval and combine router and matched-random standard errors in
    quadrature. The bars show plus/minus one combined standard error. This is an
    explicitly approximate, unpaired quantity; a paired trajectory-level bootstrap
    remains the preferred evaluation.
    """
    fig, axis = plt.subplots(figsize=(8.8, 5.8))
    specifications = (
        (
            features_frontier,
            "guarded_value_router",
            feature_constants,
            "Structural-feature distance",
            PURPLE,
            "o",
        ),
        (
            llm_frontier,
            "llm_semantic_distance_router",
            llm_constants,
            "LLM-semantic distance",
            BLUE,
            "D",
        ),
    )
    all_lifts: list[float] = [0.0]
    all_lower: list[float] = [0.0]
    all_upper: list[float] = [0.0]
    for frontier, policy, constants, label, color, marker in specifications:
        efficient = require_one(constants, "always_efficient")
        premium = require_one(constants, "always_premium")
        router = [efficient] + policy_rows(frontier, policy) + [premium]
        random = policy_rows(frontier, "random_at_budget")

        router_x = np.asarray([numeric(row, "mean_input_cost_usd") for row in router])
        router_y = np.asarray([numeric(row, "aipw_operational_proxy") for row in router])
        router_low = np.asarray([numeric(row, "quality_ci_low") for row in router])
        router_high = np.asarray([numeric(row, "quality_ci_high") for row in router])
        random_x = np.asarray([numeric(row, "mean_input_cost_usd") for row in random])
        random_y = np.asarray([numeric(row, "aipw_operational_proxy") for row in random])
        random_low = np.asarray([numeric(row, "quality_ci_low") for row in random])
        random_high = np.asarray([numeric(row, "quality_ci_high") for row in random])
        matched_random_y = np.interp(router_x, random_x, random_y)
        lift = router_y - matched_random_y

        # Convert each marginal 95% interval to a standard error, interpolate the
        # random baseline uncertainty to the router's actual cost, then combine the
        # two unpaired estimates. Endpoints are the identical all-cheap/all-best
        # policies, so their lift and uncertainty are exactly zero.
        router_se = (router_high - router_low) / (2.0 * 1.96)
        random_se = (random_high - random_low) / (2.0 * 1.96)
        matched_random_se = np.interp(router_x, random_x, random_se)
        lift_se = np.sqrt(router_se**2 + matched_random_se**2)
        lift_se[0] = 0.0
        lift_se[-1] = 0.0
        lift_low = lift - lift_se
        lift_high = lift + lift_se
        all_lifts.extend(lift.tolist())
        all_lower.extend(lift_low.tolist())
        all_upper.extend(lift_high.tolist())

        axis.errorbar(
            router_x,
            lift,
            yerr=np.vstack((lift - lift_low, lift_high - lift)),
            color=color,
            linewidth=2.25,
            marker=marker,
            markersize=4.5,
            markerfacecolor="white",
            markeredgewidth=1.35,
            elinewidth=0.9,
            capsize=2.0,
            capthick=0.9,
            alpha=0.95,
            label=label,
            zorder=3,
        )
        axis.scatter(
            [router_x[0]], [lift[0]], marker="s", s=52, color=color,
            edgecolor="white", linewidth=0.8, zorder=5,
        )
        axis.scatter(
            [router_x[-1]], [lift[-1]], marker="*", s=125, color=color,
            edgecolor="white", linewidth=0.8, zorder=5,
        )

    lift_low = min(all_lower)
    lift_high = max(all_upper)
    lift_span = max(lift_high - lift_low, 0.0025)
    axis.set_xlim(*x_limits)
    axis.set_ylim(lift_low - 0.12 * lift_span, lift_high + 0.12 * lift_span)
    axis.axhline(0.0, color=GRAY, linewidth=1.0, zorder=1)
    axis.xaxis.set_major_locator(MultipleLocator(0.05))
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"${value:.2f}"))
    axis.yaxis.set_major_locator(MultipleLocator(0.0025))
    axis.yaxis.set_major_formatter(
        FuncFormatter(lambda value, _: f"{100 * value:+.2f} pp")
    )
    axis.set_xlabel("Mean estimated input cost per trajectory")
    axis.set_ylabel("AIPW quality lift vs random at same cost")
    axis.grid(True, color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.legend(
        loc="upper right",
        frameon=False,
        fontsize=9.5,
        title="Error bars: ±1 approximate standard error",
        title_fontsize=8.5,
    )
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)


def draw_overlay(
    *,
    features_frontier: list[dict[str, str]],
    llm_frontier: list[dict[str, str]],
    feature_constants: list[dict[str, str]],
    llm_constants: list[dict[str, str]],
    x_limits: tuple[float, float],
    y_limits: tuple[float, float],
    output: Path,
) -> None:
    fig, axis = plt.subplots(figsize=(8.8, 5.8))
    specifications = (
        (
            features_frontier,
            "guarded_value_router",
            require_one(feature_constants, "always_efficient"),
            require_one(feature_constants, "always_premium"),
            "Structural-feature distance",
            PURPLE,
            "o",
            "x",
        ),
        (
            llm_frontier,
            "llm_semantic_distance_router",
            require_one(llm_constants, "always_efficient"),
            require_one(llm_constants, "always_premium"),
            "LLM-semantic distance",
            BLUE,
            "D",
            "+",
        ),
    )
    for frontier, policy, efficient, premium, label, color, marker, random_marker in specifications:
        rows = [efficient] + policy_rows(frontier, policy) + [premium]
        x = np.asarray([numeric(row, "mean_input_cost_usd") for row in rows])
        y = np.asarray([numeric(row, "aipw_operational_proxy") for row in rows])
        low = np.asarray([numeric(row, "quality_ci_low") for row in rows])
        high = np.asarray([numeric(row, "quality_ci_high") for row in rows])
        axis.fill_between(x, low, high, color=color, alpha=0.11, linewidth=0, zorder=1)
        axis.plot(
            x,
            y,
            color=color,
            linewidth=2.25,
            marker=marker,
            markersize=4.5,
            markerfacecolor="white",
            markeredgewidth=1.35,
            label=f"{label} (95% CI shaded)",
            zorder=3,
        )

        random = policy_rows(frontier, "random_at_budget")
        random_x = np.asarray([numeric(row, "mean_input_cost_usd") for row in random])
        random_y = np.asarray([numeric(row, "aipw_operational_proxy") for row in random])
        axis.plot(
            random_x,
            random_y,
            color=color,
            alpha=0.45,
            linewidth=1.45,
            linestyle=(0, (4, 3)),
            marker=random_marker,
            markersize=4.5,
            markeredgewidth=1.15,
            label=f"Random at same cost ({label})",
            zorder=2,
        )

        for endpoint, endpoint_marker, marker_size in (
            (efficient, "s", 7.5),
            (premium, "*", 12.0),
        ):
            endpoint_y = numeric(endpoint, "aipw_operational_proxy")
            endpoint_low = numeric(endpoint, "quality_ci_low")
            endpoint_high = numeric(endpoint, "quality_ci_high")
            axis.errorbar(
                [numeric(endpoint, "mean_input_cost_usd")],
                [endpoint_y],
                yerr=[[endpoint_y - endpoint_low], [endpoint_high - endpoint_y]],
                fmt=endpoint_marker,
                markersize=marker_size,
                color=color,
                markeredgecolor="white",
                markeredgewidth=0.8,
                elinewidth=1.0,
                capsize=2.5,
                zorder=5,
            )

    axis.set_xlim(*x_limits)
    axis.set_ylim(*y_limits)
    axis.xaxis.set_major_locator(MultipleLocator(0.05))
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"${value:.2f}"))
    axis.yaxis.set_major_locator(MultipleLocator(0.005))
    axis.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{100 * value:.1f}%"))
    axis.set_xlabel("Mean estimated input cost per trajectory")
    axis.set_ylabel("Held-out AIPW operational quality proxy")
    axis.grid(True, color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    handles, labels = axis.get_legend_handles_labels()
    handles.extend(
        [
            Line2D(
                [0], [0], marker="s", linestyle="none", color=GRAY,
                markeredgecolor="white", markersize=7.5,
            ),
            Line2D(
                [0], [0], marker="*", linestyle="none", color=GRAY,
                markeredgecolor="white", markersize=11.0,
            ),
        ]
    )
    labels.extend(["Always cheapest", "Always best model"])
    axis.legend(handles, labels, loc="lower right", frameon=False, fontsize=8.2, ncol=2)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-results", default="submission/results")
    parser.add_argument("--llm-results", default="submission/results_llm_semantic")
    parser.add_argument(
        "--only-routing-lift",
        action="store_true",
        help="Write only the combined routing-lift plot.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    features_dir = Path(args.features_results)
    llm_dir = Path(args.llm_results)
    features_frontier = read_csv(features_dir / "frontier.csv")
    llm_frontier = read_csv(llm_dir / "frontier.csv")
    feature_comparison = read_csv(features_dir / "selected_policy_comparison.csv")
    feature_constants = [
        require_one(feature_comparison, "always_efficient"),
        require_one(feature_comparison, "always_premium"),
    ]
    llm_constants = [
        require_one(llm_frontier, "always_efficient"),
        require_one(llm_frontier, "always_premium"),
    ]
    feature_relevant = relevant_rows(
        features_frontier, "guarded_value_router", feature_constants
    )
    llm_relevant = relevant_rows(
        llm_frontier, "llm_semantic_distance_router", llm_constants
    )
    x_limits, y_limits = common_limits([feature_relevant, llm_relevant])
    if not args.only_routing_lift:
        draw_frontier(
            frontier=features_frontier,
            router_policy="guarded_value_router",
            router_label="Structural-feature distance router",
            constants=feature_constants,
            x_limits=x_limits,
            y_limits=y_limits,
            output=features_dir / "frontier.png",
        )
        draw_frontier(
            frontier=llm_frontier,
            router_policy="llm_semantic_distance_router",
            router_label="LLM-semantic distance router",
            constants=llm_constants,
            x_limits=x_limits,
            y_limits=y_limits,
            output=llm_dir / "frontier.png",
        )
    draw_routing_lift(
        features_frontier=features_frontier,
        llm_frontier=llm_frontier,
        feature_constants=feature_constants,
        llm_constants=llm_constants,
        x_limits=x_limits,
        output=features_dir / "routing_lift.png",
    )
    if not args.only_routing_lift:
        print(f"wrote {features_dir / 'frontier.png'}")
        print(f"wrote {llm_dir / 'frontier.png'}")
    print(f"wrote {features_dir / 'routing_lift.png'}")
    print(f"shared x limits: {x_limits[0]:.6f}, {x_limits[1]:.6f}")
    print(f"shared y limits: {y_limits[0]:.6f}, {y_limits[1]:.6f}")


if __name__ == "__main__":
    main()
