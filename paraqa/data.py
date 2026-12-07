"""Corpus/question loading and the offline exact-search index (normalised MiniLM vectors)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from . import config


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def load_corpus() -> list[dict]:
    return read_jsonl(config.DATA / "corpus.jsonl")


def load_questions(split: str) -> list[dict]:
    assert split in ("dev", "eval")
    return read_jsonl(config.DATA / f"{split}.jsonl")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def index_paths() -> tuple[Path, Path]:
    return config.ARTIFACTS / "index_minilm.npy", config.ARTIFACTS / "index_minilm.json"


def build_index(device: str = "cuda", batch_size: int = 256) -> dict:
    """Embed every corpus paragraph once. Offline; excluded from request latency."""
    from sentence_transformers import SentenceTransformer

    corpus = load_corpus()
    embedder = SentenceTransformer(str(config.embedder_path()), device=device, local_files_only=True)
    vectors = embedder.encode([d["text"] for d in corpus], normalize_embeddings=True,
                              convert_to_numpy=True, batch_size=batch_size,
                              show_progress_bar=False).astype(np.float32)
    vec_path, meta_path = index_paths()
    vec_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(vec_path, vectors)
    meta = dict(passages=len(corpus), dim=int(vectors.shape[1]), device=device,
                corpus_sha256=sha256_file(config.DATA / "corpus.jsonl"),
                embedder=config.EMBEDDER[0], embedder_revision=config.EMBEDDER[1],
                max_seq_length=int(embedder.max_seq_length),
                vectors_sha256=hashlib.sha256(vectors.tobytes()).hexdigest())
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def load_index() -> tuple[np.ndarray, dict]:
    vec_path, meta_path = index_paths()
    meta = json.loads(meta_path.read_text())
    if meta["corpus_sha256"] != sha256_file(config.DATA / "corpus.jsonl"):
        raise RuntimeError("index was built from a different corpus; rebuild it")
    return np.load(vec_path), meta
