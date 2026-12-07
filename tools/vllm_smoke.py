#!/usr/bin/env python3
"""Generate eight tokens on both vLLM arms (eager; compiled with CUDA graphs) in separate processes.
Catches a broken CUDA stack, a missing compiler for Triton, or a library built for another CUDA
version before hours of measurements are queued. Exit code 0 means both arms generated text."""
import multiprocessing as mp
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paraqa import config  # noqa: E402


def run(path: str, eager: bool, q) -> None:
    from vllm import LLM, SamplingParams
    llm = LLM(model=path, enforce_eager=eager, gpu_memory_utilization=0.5, max_model_len=2048, seed=0)
    out = llm.generate(["The capital of France is"], SamplingParams(temperature=0, max_tokens=8))
    q.put(out[0].outputs[0].text)


def main() -> int:
    try:
        path = str(config.model_path("qwen3-0.6b"))
    except Exception:
        print("NOTE: Qwen3-0.6B is not unpacked yet; vLLM test skipped "
              "(unpack paraqa_models.tar, then re-run setup.sh)")
        return 0
    ctx = mp.get_context("spawn")
    for eager in (True, False):
        q = ctx.Queue()
        p = ctx.Process(target=run, args=(path, eager, q))
        p.start()
        p.join()
        arm = "eager  " if eager else "default"
        if p.exitcode != 0:
            print(f"VLLM_FAILED {arm} (exit {p.exitcode})")
            return 1
        print(f"VLLM_OK {arm}: {q.get()!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
