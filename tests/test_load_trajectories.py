import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import load_trajectories


def request(model="claude-opus-5", user_text="Route this task", extra_input=None):
    input_items = [
        {"role": "system", "content": "You are a router."},
        {
            "role": "user",
            "content": [{"type": "input_text", "text": user_text}],
        },
    ]
    input_items.extend(extra_input or [])
    return {"model": model, "input": input_items, "tools": []}


class LoadTrajectoriesTests(unittest.TestCase):
    def test_iter_requests_reads_sorted_chunks_and_skips_blank_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            export = Path(tmp)
            first = request(user_text="first")
            second = request(user_text="second")
            (export / "trajectories_v1_02.jsonl").write_text(
                json.dumps(second) + "\n", encoding="utf-8"
            )
            (export / "trajectories_v1_01.jsonl").write_text(
                "\n" + json.dumps(first) + "\n", encoding="utf-8"
            )

            rows = list(load_trajectories.iter_requests(export))

        self.assertEqual(
            [(chunk, line) for chunk, line, _ in rows],
            [("trajectories_v1_01.jsonl", 1), ("trajectories_v1_02.jsonl", 0)],
        )
        self.assertEqual([row[2] for row in rows], [first, second])

    def test_iter_requests_exits_when_no_chunks_exist(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SystemExit) as raised:
                list(load_trajectories.iter_requests(tmp))

        self.assertIn("no *.jsonl chunks found", str(raised.exception))

    def test_first_user_text_supports_string_parts_and_missing_user(self):
        string_request = {
            "input": [{"role": "user", "content": "plain text"}],
        }
        multipart_request = {
            "input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "first"},
                        {"type": "input_image", "image_url": "redacted"},
                        {"type": "input_text", "text": "second"},
                    ],
                }
            ],
        }

        self.assertEqual(load_trajectories.first_user_text(string_request), "plain text")
        self.assertEqual(
            load_trajectories.first_user_text(multipart_request), "first second"
        )
        self.assertEqual(load_trajectories.first_user_text({"input": []}), "")

    def test_group_key_uses_system_and_first_user_message(self):
        base = request(user_text="same task")
        later = request(
            user_text="same task",
            extra_input=[{"type": "function_call_output", "output": "done"}],
        )
        other = request(user_text="different task")

        self.assertEqual(
            load_trajectories.group_key(base),
            load_trajectories.group_key(later),
        )
        self.assertNotEqual(
            load_trajectories.group_key(base),
            load_trajectories.group_key(other),
        )

    def test_group_trajectories_orders_calls_by_history_length(self):
        short = request(user_text="same task")
        long = request(
            user_text="same task",
            extra_input=[
                {"type": "function_call", "name": "run_shell"},
                {"type": "function_call_output", "output": "ok"},
            ],
        )

        groups = load_trajectories.group_trajectories([long, short])

        self.assertEqual(len(groups), 1)
        self.assertEqual(next(iter(groups.values())), [short, long])

    def test_est_tokens_handles_strings_and_serializable_objects(self):
        self.assertEqual(load_trajectories.est_tokens("12345678"), 2)
        payload = {"value": "abcdefgh"}
        self.assertEqual(
            load_trajectories.est_tokens(payload),
            len(json.dumps(payload)) // 4,
        )

    def test_main_prints_summary_and_schema_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            export = Path(tmp)
            first = request()
            second = request(
                extra_input=[{"type": "function_call_output", "output": "ok"}]
            )
            (export / "trajectories_v1_00.jsonl").write_text(
                "\n".join(json.dumps(item) for item in (second, first)) + "\n",
                encoding="utf-8",
            )
            stdout = io.StringIO()
            with mock.patch.object(sys, "argv", ["load_trajectories.py", tmp]):
                with mock.patch("sys.stdout", stdout):
                    load_trajectories.main()

        output = stdout.getvalue()
        self.assertIn("requests=2", output)
        self.assertIn("reconstructed trajectories=1", output)
        self.assertIn("trajectories with >1 model: 0", output)
        self.assertIn("missing=none extra=none", output)


if __name__ == "__main__":
    unittest.main()
