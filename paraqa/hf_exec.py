"""Shared Hugging Face batch executor: one left-padded `generate()` call per static batch.

The sequential reference (batch size one) and both static batching policies call this same
function, so they differ only in which requests are grouped together.
"""
from __future__ import annotations

import time

from . import config


def load_model(model_name: str = "qwen3-0.6b", device: str = "cuda", attn: str = "sdpa"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = str(config.model_path(model_name))
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, dtype=torch.float16, attn_implementation=attn).to(device).eval()
    return model, tokenizer


def eos_ids(model) -> list[int]:
    eos = model.generation_config.eos_token_id
    return list(eos) if isinstance(eos, (list, tuple)) else [eos]


def generate_batch(model, tokenizer, prompts: list[list[int]],
                   max_new_tokens: int = config.MAX_NEW_TOKENS, ignore_eos: bool = False) -> dict:
    """Greedy-decode one static batch. Returns per-row tokens/text plus batch accounting."""
    import torch

    pad = model.generation_config.pad_token_id
    stops = eos_ids(model)
    width = max(len(p) for p in prompts)
    ids = torch.full((len(prompts), width), pad, dtype=torch.long)
    mask = torch.zeros((len(prompts), width), dtype=torch.long)
    for row, p in enumerate(prompts):                      # left padding for a decoder-only model
        ids[row, width - len(p):] = torch.tensor(p, dtype=torch.long)
        mask[row, width - len(p):] = 1
    kwargs = dict(do_sample=False, temperature=None, top_p=None, top_k=None,
                  max_new_tokens=max_new_tokens, pad_token_id=pad, use_cache=True)
    if ignore_eos:
        kwargs.update(eos_token_id=None, min_new_tokens=max_new_tokens)
    else:
        kwargs.update(eos_token_id=stops)
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(input_ids=ids.to(model.device), attention_mask=mask.to(model.device),
                             **kwargs)
    new = out[:, width:].tolist()                          # slice after the PADDED width; syncs
    wall_s = time.perf_counter() - t0
    rows = []
    for tokens in new:
        if ignore_eos:
            kept, n = tokens, len(tokens)
        else:
            cut = next((i for i, t in enumerate(tokens) if t in stops), None)
            kept = tokens if cut is None else tokens[:cut]
            n = len(tokens) if cut is None else cut + 1   # the EOS step is a generated token
        rows.append(dict(token_ids=kept, generated_tokens=n,
                         text=tokenizer.decode(kept, skip_special_tokens=True).strip(),
                         hit_cap=(not ignore_eos) and cut is None))
    return dict(rows=rows, wall_s=wall_s, batch_size=len(prompts), padded_width=width,
                steps=len(new[0]) if new else 0,
                padding_fraction=1.0 - sum(len(p) for p in prompts) / (len(prompts) * width))
