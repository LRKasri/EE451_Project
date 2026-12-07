"""In-process vLLM (AsyncLLM) engine: continuous batching with per-iteration tracing.

Requests are submitted as token IDs (the same IDs every other engine receives), greedy, with
prefix caching disabled so identical or overlapping prompts never share KV state. Detokenisation
is left to the caller so all engines post-process outputs the same way.
"""
from __future__ import annotations

import os
import time

# Per-iteration INFO lines would add frontend work and huge logs; our TraceLogger still receives
# every iteration. Must be set before vllm is imported (the engine-core process inherits it).
os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARNING")

from .. import config

ITERATIONS: list[tuple] = []          # filled by the stat logger inside this (frontend) process
ITER_FIELDS = ("recv_ns", "index", "ctx_reqs", "ctx_tokens", "gen_reqs", "gen_tokens",
               "elapsed_ms", "running", "waiting", "kv_usage")


def _logger_factory():
    from vllm.v1.metrics.loggers import StatLoggerBase

    class TraceLogger(StatLoggerBase):
        """Collects the engine core's own per-iteration composition and elapsed time."""

        def __init__(self, vllm_config, engine_index: int = 0):
            self.engine_index = engine_index

        def record(self, scheduler_stats, iteration_stats, mm_cache_stats=None, engine_idx=0):
            details = getattr(scheduler_stats, "iteration_details", None)
            if details is None or details.is_dummy:
                return
            ITERATIONS.append((time.monotonic_ns(), details.iteration_index,
                               details.num_ctx_requests, details.num_ctx_tokens,
                               details.num_generation_requests, details.num_generation_tokens,
                               details.elapsed_ms, scheduler_stats.num_running_reqs,
                               scheduler_stats.num_waiting_reqs, scheduler_stats.kv_cache_usage))

        def log_engine_initialized(self):
            pass

    return TraceLogger


class VLLMEngine:
    name = "vllm"

    def __init__(self, model_name: str = "qwen3-0.6b", eager: bool = False, mem: float = 0.7,
                 max_num_seqs: int = 256, max_model_len: int = 4096,
                 max_num_batched_tokens: int | None = None,
                 speculative_config: dict | None = None, compilation_config: dict | None = None):
        from vllm import AsyncEngineArgs
        from vllm.v1.engine.async_llm import AsyncLLM

        mem = float(os.environ.get("PARAQA_VLLM_MEM", mem))   # e.g. 0.85 for Qwen3-4B on 16 GB
        kwargs = dict(model=str(config.model_path(model_name)), dtype="float16",
                      gpu_memory_utilization=mem, enforce_eager=eager,
                      max_model_len=max_model_len, enable_prefix_caching=False,
                      max_num_seqs=max_num_seqs, seed=0, disable_log_stats=False,
                      enable_logging_iteration_details=True)
        if max_num_batched_tokens is not None:
            kwargs["max_num_batched_tokens"] = max_num_batched_tokens
        if os.environ.get("PARAQA_VLLM_ASYNC") in ("on", "off"):   # probe only; default: vLLM decides
            kwargs["async_scheduling"] = os.environ["PARAQA_VLLM_ASYNC"] == "on"
        if speculative_config:
            kwargs["speculative_config"] = dict(speculative_config)
        if compilation_config:
            kwargs["compilation_config"] = dict(compilation_config)
        self.settings = dict(kwargs, eager=eager)
        ITERATIONS.clear()
        self.llm = AsyncLLM.from_engine_args(AsyncEngineArgs(**kwargs),
                                             stat_loggers=[_logger_factory()])
        sched = self.llm.vllm_config.scheduler_config
        self.settings.update(max_num_batched_tokens=sched.max_num_batched_tokens,
                             async_scheduling=sched.async_scheduling)
        try:   # KV capacity as seen by the front end (may be None when the core runs in another process)
            cache = self.llm.vllm_config.cache_config
            self.settings.update(num_gpu_blocks=cache.num_gpu_blocks, block_size=cache.block_size)
        except Exception:   # noqa: BLE001 - informational only
            pass
        self._stops = None

    async def generate(self, request_id: str, prompt_ids: list[int], max_new_tokens: int,
                       ignore_eos: bool = False) -> dict:
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind

        params = SamplingParams(temperature=0.0, max_tokens=max_new_tokens, ignore_eos=ignore_eos,
                                detokenize=False, output_kind=RequestOutputKind.FINAL_ONLY)
        submit_ns = time.monotonic_ns()
        final = None
        async for out in self.llm.generate({"prompt_token_ids": prompt_ids}, params, request_id):
            final = out
        done_ns = time.monotonic_ns()
        completion = final.outputs[0]
        stats = final.metrics
        return dict(token_ids=list(completion.token_ids), finish_reason=completion.finish_reason,
                    submit_ns=submit_ns, done_ns=done_ns,
                    core=dict(queued_ts=stats.queued_ts, scheduled_ts=stats.scheduled_ts,
                              first_token_ts=stats.first_token_ts,
                              last_token_ts=stats.last_token_ts) if stats else None)

    @staticmethod
    def iterations() -> list[dict]:
        return [dict(zip(ITER_FIELDS, row)) for row in ITERATIONS]

    @staticmethod
    def clear_iterations() -> None:
        ITERATIONS.clear()

    def shutdown(self) -> None:
        self.llm.shutdown()
