#!/usr/bin/env python3
"""Route one new OpenAI-compatible request with the fitted guarded router."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from router_core import (
    FEATURE_NAMES,
    NuisanceModels,
    extract_feature_vector,
    representative_model,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("request", help="JSON file with model/input/tools fields")
    parser.add_argument(
        "--model-config",
        default="submission/results/router_model.json",
        help="fitted aggregate router configuration",
    )
    args = parser.parse_args()
    config = json.loads(Path(args.model_config).read_text(encoding="utf-8"))
    request = json.loads(Path(args.request).read_text(encoding="utf-8"))
    if set(request) != {"model", "input", "tools"}:
        raise ValueError("request must contain exactly model, input, and tools")
    if config["feature_names"] != FEATURE_NAMES:
        raise ValueError("feature order in config does not match router code")

    features = np.asarray([extract_feature_vector(request)], dtype=float)
    model = NuisanceModels.from_jsonable(config["model"])
    _, efficient, premium = model.predict(features)
    benefit = float(premium[0] - efficient[0])
    novelty = float(model.standardizer.novelty(features)[0])
    guarded = novelty > float(config["guard_cutoff"])
    choose_premium = guarded or benefit >= float(config["benefit_threshold"])
    routed_model = representative_model(request, choose_premium)
    print(
        json.dumps(
            {
                "model": routed_model,
                "capacity": "premium" if choose_premium else "efficient",
                "structural_guard": guarded,
                "predicted_premium_minus_efficient_proxy": round(benefit, 8),
                "structural_novelty": round(novelty, 8),
                "sticky_for_trajectory": True,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

