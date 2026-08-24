"""Shared helpers for the repository's command-line scripts."""

import json
import sys
from pathlib import Path


def path_arg(default):
    """Return the first command-line path argument or a default."""
    return sys.argv[1] if len(sys.argv) > 1 else default


def iter_jsonl(path):
    """Yield physical line numbers and decoded records from a JSONL file."""
    with Path(path).open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream):
            if line.strip():
                yield line_no, json.loads(line)


def read_jsonl(path):
    """Yield decoded records from a JSONL file."""
    for _, record in iter_jsonl(path):
        yield record


def write_jsonl(path, records):
    """Write records to a JSONL file, creating its parent directory."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record) + "\n")
