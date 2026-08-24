import csv
import io
import json
import random
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import make_synthetic_sample
import plot_frontier


class SyntheticSampleTests(unittest.TestCase):
    def test_msg_builds_responses_format_message(self):
        self.assertEqual(
            make_synthetic_sample.msg("user", "hello"),
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "hello"}],
            },
        )

    def test_make_task_requests_builds_expanding_history(self):
        requests = make_synthetic_sample.make_task_requests(
            random.Random(3), task_id=7, model="gpt-5.6-luna"
        )

        self.assertGreaterEqual(len(requests), 3)
        self.assertLessEqual(len(requests), 10)
        self.assertTrue(all(item["model"] == "gpt-5.6-luna" for item in requests))
        self.assertTrue(
            all(
                len(current["input"]) < len(next_item["input"])
                for current, next_item in zip(requests, requests[1:])
            )
        )
        self.assertTrue(all("output" not in item for item in requests))
        self.assertTrue(all("usage" not in item for item in requests))

    def test_make_task_requests_can_include_redacted_image(self):
        rng = mock.Mock()
        rng.random.return_value = 0.1
        rng.randint.side_effect = lambda low, high: 3 if (low, high) == (3, 10) else low

        requests = make_synthetic_sample.make_task_requests(
            rng, task_id=7, model="claude-opus-5"
        )

        self.assertEqual(len(requests[0]["input"][1]["content"]), 2)
        self.assertEqual(
            requests[0]["input"][1]["content"][1],
            {
                "type": "input_image",
                "image_url": make_synthetic_sample.IMG_PLACEHOLDER,
                "detail": "auto",
            },
        )

    def test_main_writes_deterministic_schema_compatible_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "sample"
            stdout = io.StringIO()
            with mock.patch.object(
                sys,
                "argv",
                [
                    "make_synthetic_sample.py",
                    "--out",
                    str(out),
                    "--n-tasks",
                    "3",
                    "--seed",
                    "11",
                ],
            ):
                with mock.patch("sys.stdout", stdout):
                    make_synthetic_sample.main()

            lines = (out / "trajectories_v1_00.jsonl").read_text(
                encoding="utf-8"
            ).splitlines()
            records = [json.loads(line) for line in lines]

        self.assertGreaterEqual(len(records), 9)
        self.assertTrue(
            all(set(record) == {"model", "input", "tools"} for record in records)
        )
        self.assertIn("Wrote synthetic sample: 3 tasks", stdout.getvalue())


class PlotFrontierTests(unittest.TestCase):
    def test_quality_returns_fraction_kept_on_logged_model(self):
        record = {
            "logged_model": "model-a",
            "route": ["model-a", "model-b", "model-a"],
        }
        self.assertAlmostEqual(plot_frontier.quality(record), 2 / 3)

    def test_main_writes_frontier_csv_without_optional_matplotlib(self):
        records = [
            {
                "n_calls": 2,
                "logged_model": "model-a",
                "route": ["model-a", "model-b"],
                "cost_logged_usd": 4.0,
                "cost_routed_usd": 2.0,
            },
            {
                "n_calls": 1,
                "logged_model": "model-b",
                "route": ["model-b"],
                "cost_logged_usd": 1.0,
                "cost_routed_usd": 0.5,
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "routes.jsonl"
            source.write_text(
                "\n".join(json.dumps(record) for record in records) + "\n",
                encoding="utf-8",
            )
            stdout = io.StringIO()
            with mock.patch.object(sys, "argv", ["plot_frontier.py", str(source)]):
                with mock.patch.dict(sys.modules, {"matplotlib": None}):
                    with mock.patch("sys.stdout", stdout):
                        plot_frontier.main()

            with (root / "frontier.csv").open(encoding="utf-8", newline="") as file:
                rows = list(csv.DictReader(file))

        self.assertEqual(len(rows), 11)
        self.assertEqual(rows[0]["adopt_frac"], "0.0")
        self.assertEqual(rows[0]["cost_usd"], "5.0")
        self.assertEqual(rows[-1]["adopt_frac"], "1.0")
        self.assertEqual(rows[-1]["cost_usd"], "2.5")
        self.assertIn("matplotlib not installed", stdout.getvalue())

    def test_main_writes_png_with_optional_matplotlib(self):
        record = {
            "n_calls": 1,
            "logged_model": "model-a",
            "route": ["model-a"],
            "cost_logged_usd": 1.0,
            "cost_routed_usd": 0.5,
        }
        matplotlib = types.ModuleType("matplotlib")
        matplotlib.use = mock.Mock()
        pyplot = types.ModuleType("matplotlib.pyplot")
        pyplot.figure = mock.Mock()
        pyplot.plot = mock.Mock()
        pyplot.xlabel = mock.Mock()
        pyplot.ylabel = mock.Mock()
        pyplot.title = mock.Mock()
        pyplot.tight_layout = mock.Mock()
        pyplot.savefig = mock.Mock()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "routes.jsonl"
            source.write_text(json.dumps(record) + "\n", encoding="utf-8")
            stdout = io.StringIO()
            modules = {
                "matplotlib": matplotlib,
                "matplotlib.pyplot": pyplot,
            }
            with mock.patch.object(sys, "argv", ["plot_frontier.py", str(source)]):
                with mock.patch.dict(sys.modules, modules):
                    with mock.patch("sys.stdout", stdout):
                        plot_frontier.main()

        matplotlib.use.assert_called_once_with("Agg")
        pyplot.savefig.assert_called_once_with(
            source.parent / "frontier.png", dpi=150
        )
        self.assertIn("wrote", stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
