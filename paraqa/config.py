"""Paths and frozen experiment constants shared by every variant."""
from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PROJECT = REPO   # models/ (downloaded snapshots) live in this repository
DATA = REPO / "data"
ARTIFACTS = REPO / "artifacts"          # regenerated binaries (index, caches); not evidence
RESULTS = REPO / "results"              # run outputs (per-request and per-iteration logs)
HF_HOME = Path(os.environ.get("PARAQA_HF_HOME", PROJECT / "models" / "hf"))

# Immutable snapshots. Revisions are pinned so every engine loads identical weights/tokenizer.
MODELS = {
    "qwen3-0.6b": ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"),
    "qwen3-1.7b": ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"),
    "qwen3-4b": ("Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c"),
}
EMBEDDER = ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41")

RETRIEVAL_K = 4
PROMPT_MAX_TOKENS = 2048
MAX_NEW_TOKENS = 128
SEED = 451

# Prompt templates: (system message or None, user template). Selected on development data only.
PROMPTS = {
    # Template from the proposal's implementation guide.
    "guide": (None,
              "Answer the question using only the passages below.\n"
              "Return a short answer without an explanation.\n"
              'If the passages do not contain the answer, return "Not found".\n\n'
              "{passages}\n\nQuestion: {question}"),
    "span": (None,
             "Answer the question using the passages below. Reply with only the answer: "
             "a short phrase copied from the passages, not a full sentence.\n\n"
             "{passages}\n\nQuestion: {question}"),
    "span_sys": ("You answer questions with a short phrase copied from the given passages. "
                 "Never write a full sentence and never explain.",
                 "{passages}\n\nQuestion: {question}\nShort answer:"),
    "span_q_first": (None,
                     "Question: {question}\n\nPassages:\n{passages}\n\n"
                     "Answer the question with only a short phrase copied from the passages "
                     "(a few words, not a full sentence).\nQuestion: {question}"),
    "span_shot": ("You answer questions with a short phrase copied from the given passages. "
                  "Never write a full sentence and never explain.\n"
                  "Example question: When was the bridge opened? Example answer: 1932",
                  "{passages}\n\nQuestion: {question}\nShort answer:"),
    # Sentence answers that quote the passage: the decode-heavier main task of the report.
    "sentence": ("You answer questions using the given passages. Answer in one or two complete "
                 "sentences and quote the supporting words from the passage.",
                 "{passages}\n\nQuestion: {question}"),
    "sentence_user": (None,
                      "{passages}\n\nQuestion: {question}\nAnswer in one or two complete sentences "
                      "and quote the supporting words from the passage."),
    "sentence_cite": ("You answer questions using the given passages. Answer in one or two complete "
                      "sentences: state the answer first, then quote the passage text that supports it.",
                      "{passages}\n\nQuestion: {question}"),
}
PROMPT = "span_sys"   # span task; the sentence task uses --prompt sentence_user


def snapshot_path(repo_id: str, revision: str | None = None) -> Path:
    """Resolve a local snapshot directory inside the project cache (no network access)."""
    base = HF_HOME / "hub" / ("models--" + repo_id.replace("/", "--")) / "snapshots"
    if revision:
        path = base / revision
        if not path.is_dir():
            raise FileNotFoundError(f"missing snapshot {path}")
        return path
    snaps = sorted(p for p in base.iterdir() if p.is_dir()) if base.is_dir() else []
    if len(snaps) != 1:
        raise FileNotFoundError(f"expected exactly one snapshot under {base}, found {len(snaps)}")
    return snaps[0]


def model_path(name: str) -> Path:
    repo_id, revision = MODELS[name]
    return snapshot_path(repo_id, revision)


def embedder_path() -> Path:
    return snapshot_path(*EMBEDDER)
