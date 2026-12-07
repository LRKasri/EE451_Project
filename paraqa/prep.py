"""CPU request preparation: query embedding, exact top-k search, prompt rendering, tokenisation.

Every execution variant (sequential, static, continuous, vLLM) consumes the token IDs produced
here, so retrieved passages and prompt token IDs are identical across variants by construction.
Reference answers and gold passage IDs are never read by this module.
"""
from __future__ import annotations

import os
import time

import numpy as np

from . import config


def limit_native_threads(n: int = 1) -> None:
    """Call before importing torch/numpy-heavy code in a worker to avoid oversubscription."""
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = str(n)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"


class Preparer:
    def __init__(self, model_name: str = "qwen3-0.6b", k: int = config.RETRIEVAL_K,
                 prompt_cap: int = config.PROMPT_MAX_TOKENS, threads: int = 1,
                 prompt: str | None = None):
        import torch
        from sentence_transformers import SentenceTransformer
        from transformers import AutoTokenizer

        from .data import load_corpus, load_index

        torch.set_num_threads(threads)
        self.k, self.prompt_cap = k, prompt_cap
        self.prompt_name = prompt or config.PROMPT
        self.system, self.user_template = config.PROMPTS[self.prompt_name]
        self.corpus = load_corpus()
        self.vectors, self.index_meta = load_index()
        assert len(self.corpus) == self.vectors.shape[0]
        self.embedder = SentenceTransformer(str(config.embedder_path()), device="cpu",
                                            local_files_only=True)
        self.tokenizer = AutoTokenizer.from_pretrained(str(config.model_path(model_name)),
                                                       local_files_only=True)

    # --- stages -------------------------------------------------------------------------
    def embed(self, question: str) -> np.ndarray:
        return self.embedder.encode([question], normalize_embeddings=True, convert_to_numpy=True,
                                    show_progress_bar=False)[0].astype(np.float32)

    def search(self, vector: np.ndarray) -> list[int]:
        scores = self.vectors @ vector
        top = np.argpartition(-scores, self.k - 1)[: self.k]
        # Deterministic order: score descending, then stable corpus position.
        return sorted(top.tolist(), key=lambda i: (-float(scores[i]), i))

    def render(self, question: str, indices: list[int]) -> str:
        passages = "\n\n".join(f"[{rank + 1}] {self.corpus[i]['text']}"
                               for rank, i in enumerate(indices))
        messages = [{"role": "system", "content": self.system}] if self.system else []
        messages.append({"role": "user", "content": self.user_template.format(
            passages=passages, question=question)})
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    def tokenize(self, question: str, indices: list[int]) -> tuple[list[int], int]:
        """Drop lowest-ranked passages until the prompt fits; returns (ids, passages kept)."""
        kept = list(indices)
        while True:
            ids = self.tokenizer(self.render(question, kept), add_special_tokens=False)["input_ids"]
            if len(ids) <= self.prompt_cap or len(kept) == 1:
                return ids[-self.prompt_cap:], len(kept)
            kept.pop()

    # --- full request -------------------------------------------------------------------
    def prepare(self, question: str) -> dict:
        t0 = time.perf_counter()
        vector = self.embed(question)
        t1 = time.perf_counter()
        indices = self.search(vector)
        t2 = time.perf_counter()
        ids, kept = self.tokenize(question, indices)
        t3 = time.perf_counter()
        return dict(prompt_ids=ids, prompt_tokens=len(ids), passages_kept=kept,
                    passage_ids=[self.corpus[i]["id"] for i in indices],
                    embed_s=t1 - t0, search_s=t2 - t1, tokenize_s=t3 - t2, prep_s=t3 - t0)
