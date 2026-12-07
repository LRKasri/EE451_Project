#!/usr/bin/env python3
"""Build the MiniLM passage-retrieval index (artifacts/) from data/corpus.jsonl. Run once after prepare_squad.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paraqa import data  # noqa: E402

if __name__ == "__main__":
    print(data.build_index())
