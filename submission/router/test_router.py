#!/usr/bin/env python3
"""Small offline checks for routing leakage, model pairs, and cache pricing."""

from __future__ import annotations

import unittest

from router_core import (
    capacity_class,
    constant_route,
    extract_feature_vector,
    representative_model,
    trajectory_cost,
)


def sample_row(model: str = "gpt-5.6-terra") -> dict:
    return {
        "model": model,
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Implement two tests, then run them."}],
            },
            {"type": "function_call", "name": "shell_command", "call_id": "c1"},
            {"type": "function_call_output", "call_id": "c1", "output": "ok"},
            {"type": "message", "role": "assistant", "content": "Done."},
        ],
        "tools": [{"name": "shell_command", "description": "Run a command"}],
    }


class RouterTests(unittest.TestCase):
    def test_features_do_not_read_post_treatment_items(self) -> None:
        left = sample_row()
        right = sample_row()
        right["input"][2]["output"] = "fatal error: deliberately changed"
        right["input"][3]["content"] = "A completely different final answer"
        self.assertEqual(extract_feature_vector(left), extract_feature_vector(right))

    def test_exact_pair_cohort(self) -> None:
        self.assertEqual(capacity_class("claude-sonnet-5"), 0)
        self.assertEqual(capacity_class("claude-opus-5"), 1)
        self.assertEqual(capacity_class("gpt-5.6-terra"), 0)
        self.assertEqual(capacity_class("gpt-5.6-sol"), 1)
        self.assertIsNone(capacity_class("claude-fable-5"))
        self.assertIsNone(capacity_class("gpt-5.6-luna"))

    def test_provider_compatible_routes(self) -> None:
        row = sample_row()
        self.assertEqual(representative_model(row, False), "gpt-5.6-terra")
        self.assertEqual(representative_model(row, True), "gpt-5.6-sol")

    def test_sticky_route_has_no_switches(self) -> None:
        row = sample_row()
        route = constant_route(row, "gpt-5.6-terra")
        _, metadata = trajectory_cost(row, route)
        self.assertEqual(metadata["switches"], 0.0)
        self.assertGreater(metadata["estimated_input_tokens"], 0.0)


if __name__ == "__main__":
    unittest.main()

