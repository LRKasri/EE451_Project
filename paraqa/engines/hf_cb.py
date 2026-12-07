"""Hugging Face Transformers continuous batching engine with per-iteration tracing.

Same model class and weights as the static executor in `hf_exec.py`; only the batching discipline
(iteration-level admission with a paged KV cache) and, optionally, CUDA-graph capture differ.
Prefix/block sharing is disabled so requests never reuse each other's KV state.
"""
from __future__ import annotations

import asyncio
import time

from .. import config
from ..hf_exec import eos_ids, load_model

ITER_FIELDS = ("start_ns", "n_reqs", "q_tokens", "kv_read", "decode_fast_path")


class HFCBEngine:
    name = "hf_cb"

    def __init__(self, model_name: str = "qwen3-0.6b", cuda_graph: bool = False,
                 max_batch_tokens: int | None = None, max_requests: int | None = 256,
                 max_memory_percent: float | None = 0.5, scheduler: str = "fifo",
                 async_batching: bool | None = False, attn: str = "sdpa",
                 max_new_tokens: int = config.MAX_NEW_TOKENS):
        from transformers import ContinuousBatchingConfig, GenerationConfig

        self.model, self.tokenizer = load_model(model_name, attn=attn)
        self.stops = eos_ids(self.model)
        gen = GenerationConfig(do_sample=False, max_new_tokens=max_new_tokens,
                               eos_token_id=self.stops,
                               pad_token_id=self.model.generation_config.pad_token_id)
        cb = ContinuousBatchingConfig(
            use_cuda_graph=cuda_graph, allow_block_sharing=False, auto_switch_to_flash=False,
            scheduler_type=scheduler, max_batch_tokens=max_batch_tokens,
            max_requests_per_batch=max_requests, max_memory_percent=max_memory_percent,
            use_async_batching=async_batching)
        self.manager = self.model.init_continuous_batching(generation_config=gen,
                                                           continuous_batching_config=cb)
        self.manager.warmup()
        self.iter_rows: list[tuple] = []
        processor = self.manager.batch_processor
        scheduler_obj = processor.scheduler
        original = scheduler_obj.schedule_batch

        def traced(*args, **kwargs):
            out = original(*args, **kwargs)
            requests, fast, q_tokens, kv_read = out
            if requests:
                self.iter_rows.append((time.monotonic_ns(), len(requests), q_tokens, kv_read,
                                       bool(fast)))
            return out

        scheduler_obj.schedule_batch = traced
        self.settings = dict(
            cuda_graph=cb.use_cuda_graph, max_batch_tokens=processor.max_batch_tokens,
            max_requests=cb.max_requests_per_batch, max_memory_percent=cb.max_memory_percent,
            scheduler=scheduler, async_batching=cb.use_async_batching,
            attn=self.model.config._attn_implementation, num_blocks=cb.num_blocks,
            page_size=cb.page_size)
        self.manager.start()

    async def generate(self, request_id: str, prompt_ids: list[int], max_new_tokens: int,
                       ignore_eos: bool = False) -> dict:
        loop = asyncio.get_running_loop()
        future: asyncio.Future = loop.create_future()

        def on_result(result):
            if result.is_finished() and not future.done():
                future.set_result(result)

        self.manager.register_result_handler(request_id, on_result)
        submit_ns = time.monotonic_ns()
        accepted = self.manager.add_request(prompt_ids, request_id=request_id,
                                            max_new_tokens=max_new_tokens,
                                            eos_token_id=-1 if ignore_eos else self.stops)
        if accepted is None:
            raise RuntimeError("continuous batching manager refused the request")
        result = await future
        done_ns = time.monotonic_ns()
        if result.error:
            raise RuntimeError(f"generation failed: {result.error}")
        return dict(token_ids=list(result.generated_tokens), finish_reason=str(result.status),
                    submit_ns=submit_ns, done_ns=done_ns, core=dict(lifespan=result.lifespan))

    def iterations(self) -> list[dict]:
        return [dict(zip(ITER_FIELDS, row)) for row in self.iter_rows]

    def clear_iterations(self) -> None:
        self.iter_rows.clear()

    def shutdown(self) -> None:
        self.manager.stop(block=True, timeout=10)
        self.manager.destroy()
