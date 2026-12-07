#!/usr/bin/env python3
"""Build the offline sentence index (artifacts/sent_index.npz, artifacts/sent_texts.json) for this machine.
Same code as build_index() in s4_selector_cost.py. Usage: python build_sent_index.py   (PARAQA_REPO=<repository root> if run from elsewhere)"""
import json, os, re, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, os.environ.get("PARAQA_REPO", str(HERE.parent)))
from paraqa import config  # noqa: E402
from paraqa.data import load_corpus  # noqa: E402
SPLIT = re.compile(r"(?<=[.!?])[\"')\]]?\s+(?=[A-Z0-9\"'(\[])")


def main():
    from sentence_transformers import SentenceTransformer
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(config.model_path("qwen3-0.6b")), local_files_only=True)
    corpus = load_corpus()
    owner, texts = [], []
    for n, d in enumerate(corpus):
        for s in (x.strip() for x in SPLIT.split(d["text"])):
            if s:
                owner.append(n)
                texts.append(s)
    t0 = time.perf_counter()
    emb = SentenceTransformer(str(config.embedder_path()), device="cuda", local_files_only=True)
    vec = emb.encode(texts, normalize_embeddings=True, convert_to_numpy=True, batch_size=512,
                     show_progress_bar=False).astype(np.float16)
    ntok = np.array([len(x) for x in tok(texts, add_special_tokens=False)["input_ids"]], dtype=np.int32)
    owner = np.array(owner, dtype=np.int32)
    start = np.searchsorted(owner, np.arange(len(corpus) + 1)).astype(np.int64)
    (HERE / "artifacts").mkdir(exist_ok=True)
    np.savez(HERE / "artifacts/sent_index.npz", vec=vec, ntok=ntok, start=start)
    (HERE / "artifacts/sent_texts.json").write_text(json.dumps(texts))
    print(json.dumps(dict(sentences=len(texts), seconds=time.perf_counter() - t0)))


if __name__ == "__main__":
    main()
