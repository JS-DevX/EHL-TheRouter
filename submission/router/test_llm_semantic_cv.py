#!/usr/bin/env python3

import unittest

import numpy as np

from run_llm_semantic_cv import (
    ExtractedOpening,
    ExtractionBatch,
    FeatureScore,
    UsageBudget,
    knn_value_score,
    learned_metric,
)


class SemanticRouterTests(unittest.TestCase):
    def test_knn_prefers_nearby_effects(self) -> None:
        train = np.asarray([[0.0], [0.1], [3.0], [3.1]])
        effect = np.asarray([-1.0, -0.8, 0.8, 1.0])
        score, distance = knn_value_score(
            train, np.asarray([[0.05], [3.05]]), effect, np.ones(1), neighbors=2
        )
        self.assertLess(score[0], 0.0)
        self.assertGreater(score[1], 0.0)
        self.assertTrue(np.all(distance < 0.1))

    def test_learned_metric_is_positive_and_normalized(self) -> None:
        rng = np.random.default_rng(7)
        features = rng.normal(size=(80, 3))
        action = np.asarray([0, 1] * 40)
        outcome = np.clip(0.6 + 0.05 * features[:, 0] + 0.02 * action, 0, 1)
        folds = np.arange(80) % 4
        weights, effect = learned_metric(features, action, outcome, folds)
        self.assertTrue(np.all(weights > 0))
        self.assertAlmostEqual(float(np.sum(weights)), 3.0)
        self.assertEqual(effect.shape, (80,))

    def test_budget_pricing(self) -> None:
        self.assertAlmostEqual(
            UsageBudget.price("gpt-5.6-luna", 1_000_000, 1_000_000), 1.4
        )

    def test_structured_models_allow_validation_of_partial_batch(self) -> None:
        parsed = ExtractionBatch(
            items=[
                ExtractedOpening(
                    id="one",
                    scores=[FeatureScore(name="difficulty", score=3)],
                    confidence=0.9,
                )
            ]
        )
        self.assertEqual(len(parsed.items), 1)
        self.assertEqual(parsed.items[0].scores[0].score, 3)


if __name__ == "__main__":
    unittest.main()
