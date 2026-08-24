import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import baseline_router
import cost_model
import load_trajectories


def call(model, input_items):
    return {"model": model, "input": input_items, "tools": []}


class CostModelTests(unittest.TestCase):
    def test_load_pricing_uses_defaults_without_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            module_path = Path(tmp) / "cost_model.py"
            module_path.touch()
            with mock.patch.object(cost_model, "__file__", str(module_path)):
                self.assertIs(cost_model.load_pricing(), cost_model.DEFAULT_PRICING)

    def test_load_pricing_reads_sibling_override(self):
        override = {"custom": [1.0, 0.1, 2.0], "_default": [3.0, 0.3, 4.0]}
        with tempfile.TemporaryDirectory() as tmp:
            module_path = Path(tmp) / "cost_model.py"
            module_path.touch()
            module_path.with_name("pricing.json").write_text(
                json.dumps(override), encoding="utf-8"
            )
            with mock.patch.object(cost_model, "__file__", str(module_path)):
                self.assertEqual(cost_model.load_pricing(), override)

    def test_price_of_prefers_exact_then_longest_prefix_then_default(self):
        pricing = {
            "claude": [3, 0.3, 0],
            "claude-opus": [2, 0.2, 0],
            "claude-opus-5": [1, 0.1, 0],
            "_default": [4, 0.4, 0],
        }

        self.assertEqual(cost_model.price_of("claude-opus-5", pricing), [1, 0.1, 0])
        self.assertEqual(
            cost_model.price_of("claude-opus-5-latest", pricing), [1, 0.1, 0]
        )
        self.assertEqual(cost_model.price_of("unknown", pricing), [4, 0.4, 0])

    def test_shared_prefix_tokens_stops_at_first_different_item(self):
        shared = {"role": "system", "content": "same"}
        previous = call("model-a", [shared, {"content": "old"}, {"content": "tail"}])
        current = call("model-a", [shared, {"content": "new"}, {"content": "tail"}])

        self.assertEqual(
            cost_model.shared_prefix_tokens(previous, current),
            load_trajectories.est_tokens(shared),
        )

    def test_trajectory_cost_applies_cache_only_without_model_switch(self):
        shared = {"role": "system", "content": "same prefix"}
        calls = [
            call("model-a", [shared]),
            call("model-a", [shared, {"role": "user", "content": "more"}]),
        ]
        pricing = {
            "model-a": [2.0, 0.5, 0],
            "model-b": [3.0, 0.25, 0],
            "_default": [4.0, 1.0, 0],
        }
        first_tokens = load_trajectories.est_tokens(calls[0]["input"])
        second_tokens = load_trajectories.est_tokens(calls[1]["input"])
        cached_tokens = load_trajectories.est_tokens(shared)

        same_cost, same_uncached = cost_model.trajectory_cost(
            calls, ["model-a", "model-a"], pricing
        )
        switched_cost, switched_uncached = cost_model.trajectory_cost(
            calls, ["model-a", "model-b"], pricing
        )

        expected_same = (
            first_tokens * 2.0
            + (second_tokens - cached_tokens) * 2.0
            + cached_tokens * 0.5
        ) / 1e6
        expected_switched = (first_tokens * 2.0 + second_tokens * 3.0) / 1e6
        self.assertAlmostEqual(same_cost, expected_same)
        self.assertEqual(
            same_uncached, first_tokens + second_tokens - cached_tokens
        )
        self.assertAlmostEqual(switched_cost, expected_switched)
        self.assertEqual(switched_uncached, first_tokens + second_tokens)

    def test_logged_route_preserves_models(self):
        calls = [call("model-a", []), call("model-b", [])]
        self.assertEqual(cost_model.logged_route(calls), ["model-a", "model-b"])


class BaselineRouterTests(unittest.TestCase):
    def test_cheap_for_selects_family_sibling(self):
        self.assertEqual(baseline_router.cheap_for("claude-opus-5"), "claude-sonnet-5")
        self.assertEqual(baseline_router.cheap_for("gpt-5.6-sol"), "gpt-5.6-luna")

    def test_route_trajectory_routes_small_tasks_and_keeps_large_tasks(self):
        small = [
            call(
                "claude-opus-5",
                [{"role": "user", "content": "short"}],
            )
        ]
        large = [
            call(
                "gpt-5.6-sol",
                [{"role": "user", "content": "x" * 60_100}],
            )
        ]

        self.assertEqual(
            baseline_router.route_trajectory(small), ["claude-sonnet-5"]
        )
        self.assertEqual(
            baseline_router.route_trajectory(large), ["gpt-5.6-sol"]
        )

    def test_main_writes_cache_aware_route_report(self):
        requests = [
            call(
                "claude-opus-5",
                [
                    {"role": "system", "content": "system"},
                    {"role": "user", "content": "task"},
                ],
            ),
            call(
                "claude-opus-5",
                [
                    {"role": "system", "content": "system"},
                    {"role": "user", "content": "task"},
                    {"type": "function_call_output", "output": "ok"},
                ],
            ),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            export = root / "export"
            export.mkdir()
            (export / "trajectories_v1_00.jsonl").write_text(
                "\n".join(json.dumps(item) for item in requests) + "\n",
                encoding="utf-8",
            )
            previous_cwd = Path.cwd()
            stdout = io.StringIO()
            try:
                os.chdir(root)
                with mock.patch.object(
                    sys, "argv", ["baseline_router.py", str(export)]
                ):
                    with mock.patch("sys.stdout", stdout):
                        baseline_router.main()
            finally:
                os.chdir(previous_cwd)

            rows = [
                json.loads(line)
                for line in (root / "results" / "routes.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["n_calls"], 2)
        self.assertEqual(rows[0]["logged_model"], "claude-opus-5")
        self.assertEqual(rows[0]["route"], ["claude-sonnet-5"] * 2)
        self.assertEqual(rows[0]["switches"], 0)
        self.assertIn("wrote results/routes.jsonl", stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
