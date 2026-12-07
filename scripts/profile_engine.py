#!/usr/bin/env python3
"""Regime map: decode-step and prefill cost of one engine configuration over (context, batch).

One process profiles one engine configuration on one model. Every cell submits B distinct
prompts of exactly L tokens, greedy, EOS ignored:
  * prefill_ms : wall time until all B requests have produced their first token (G = 1 run)
  * step_ms    : time per decode iteration with all B requests decoding
      - continuous engines: median period of traced iterations in which all B requests decode
      - static generate()  : (T(G2) - T(G1)) / (G2 - G1), both runs sharing the same prefill
Cells whose KV footprint exceeds --kv-budget-gib are recorded as skipped, never silently dropped.
This is a controlled diagnostic, not a serving benchmark.
"""
import argparse
import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paraqa import config  # noqa: E402
from paraqa.prep import limit_native_threads  # noqa: E402

limit_native_threads(1)
ENGINES = ("hf_static", "hf_cb", "hf_cb_graph", "vllm_eager", "vllm")
G_LONG, G_MID = 65, 33


def kv_bytes_per_token(model_name: str) -> int:
    cfg = json.loads((config.model_path(model_name) / "config.json").read_text())
    return cfg["num_hidden_layers"] * 2 * cfg["num_key_value_heads"] * cfg["head_dim"] * 2  # fp16


def build_rows(model_name: str, L: int, B: int) -> list[list[int]]:
    """B distinct rows of exactly L tokens, each ending with a real generation prompt."""
    from paraqa import data
    from paraqa.prep import Preparer

    if not hasattr(build_rows, "ids"):
        prep = Preparer(model_name)
        build_rows.ids = [prep.prepare(q["question"])["prompt_ids"]
                          for q in data.load_questions("dev")]
    ids = build_rows.ids
    rows = []
    for r in range(B):
        stream, j = list(ids[r % len(ids)]), r + 1
        while len(stream) < L:
            stream = list(ids[j % len(ids)]) + stream
            j += 1
        row = stream[-L:]
        row[0] = 1000 + r            # guarantees no two rows share a prefix
        rows.append(row)
    return rows


def med(values):
    return statistics.median(values) if values else None


# --- adapters ---------------------------------------------------------------------------------
class StaticAdapter:
    def __init__(self, model_name):
        from paraqa.hf_exec import load_model
        self.model, self.tokenizer = load_model(model_name)
        self.settings = dict(attn="sdpa", executor="generate")

    def cell(self, rows, repeats):
        from paraqa.hf_exec import generate_batch
        generate_batch(self.model, self.tokenizer, rows, G_MID, ignore_eos=True)      # warm-up
        t = {G: [generate_batch(self.model, self.tokenizer, rows, G, ignore_eos=True)["wall_s"]
                 for _ in range(repeats)] for G in (1, G_MID, G_LONG)}
        m = {G: statistics.median(v) for G, v in t.items()}
        return dict(prefill_ms=1e3 * m[1], step_ms=1e3 * (m[G_LONG] - m[G_MID]) / (G_LONG - G_MID),
                    total_ms=1e3 * m[G_LONG], method="generate_difference",
                    raw_ms={str(G): [round(1e3 * x, 3) for x in v] for G, v in t.items()})

    def close(self):
        pass


class ContinuousAdapter:
    """Shared logic for traced continuous engines (HF continuous batching and vLLM)."""

    def __init__(self, engine, is_full_decode, period_key):
        self.engine, self.is_full_decode, self.period_key = engine, is_full_decode, period_key
        self.settings = engine.settings
        self.loop = asyncio.new_event_loop()
        self.counter = 0

    def _run(self, rows, G):
        async def go():
            self.counter += 1
            t0 = time.monotonic_ns()
            outs = await asyncio.gather(*[
                self.engine.generate(f"p{self.counter}_{i}", row, G, ignore_eos=True)
                for i, row in enumerate(rows)])
            assert all(len(o["token_ids"]) == G for o in outs), "wrong output length"
            return (time.monotonic_ns() - t0) / 1e9
        return self.loop.run_until_complete(go())

    def cell(self, rows, repeats):
        B = len(rows)
        self._run(rows, G_MID)                                                        # warm-up
        prefill = [self._run(rows, 1) for _ in range(repeats)]
        periods, elapsed, totals, n_full = [], [], [], []
        for _ in range(repeats):
            self.engine.clear_iterations()
            totals.append(self._run(rows, G_LONG))
            its = self.engine.iterations()
            full = [self.is_full_decode(i, B) for i in its]
            gaps = [(b[self.period_key] - a[self.period_key]) / 1e6
                    for a, b, fa, fb in zip(its, its[1:], full, full[1:]) if fa and fb]
            n_full.append(sum(full))
            if gaps:
                periods.append(statistics.median(gaps))
            el = [i["elapsed_ms"] for i, f in zip(its, full) if f and "elapsed_ms" in i]
            if el:
                elapsed.append(statistics.median(el))
        return dict(prefill_ms=1e3 * statistics.median(prefill), step_ms=med(periods),
                    core_elapsed_ms=med(elapsed), total_ms=1e3 * statistics.median(totals),
                    full_decode_iterations=n_full, method="iteration_trace",
                    raw_ms=dict(prefill=[round(1e3 * x, 3) for x in prefill],
                                step=[round(x, 4) for x in periods],
                                total=[round(1e3 * x, 3) for x in totals]))

    def close(self):
        # Shut the engine down while the loop that owns its output handler is still alive.
        async def stop():
            self.engine.shutdown()
            await asyncio.sleep(0.2)
        self.loop.run_until_complete(stop())
        self.loop.close()


def make_adapter(engine: str, model_name: str, batch_tokens: int):
    if engine == "hf_static":
        return StaticAdapter(model_name)
    if engine in ("hf_cb", "hf_cb_graph"):
        from paraqa.engines.hf_cb import HFCBEngine
        eng = HFCBEngine(model_name, cuda_graph=(engine == "hf_cb_graph"),
                         max_batch_tokens=batch_tokens, max_new_tokens=G_LONG)
        return ContinuousAdapter(eng, lambda i, B: i["n_reqs"] == B and i["q_tokens"] == B,
                                 "start_ns")
    from paraqa.engines.vllm_engine import VLLMEngine
    eng = VLLMEngine(model_name, eager=(engine == "vllm_eager"),
                     max_num_batched_tokens=batch_tokens)
    return ContinuousAdapter(eng, lambda i, B: i["ctx_reqs"] == 0 and i["gen_reqs"] == B,
                             "recv_ns")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--engine", choices=ENGINES, required=True)
    ap.add_argument("--model", default="qwen3-0.6b")
    ap.add_argument("--lengths", type=int, nargs="+", default=[128, 256, 512, 1024, 2048])
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64, 128])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--kv-budget-gib", type=float, default=4.5)
    ap.add_argument("--batch-tokens", type=int, default=16384,
                    help="per-iteration token budget of continuous engines during profiling")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    import torch
    import transformers

    torch.cuda.set_per_process_memory_fraction(0.85)   # fail with OOM instead of spilling to host
    per_token = kv_bytes_per_token(args.model)
    adapter = make_adapter(args.engine, args.model, args.batch_tokens)
    meta = dict(kind="meta", engine=args.engine, model=args.model, repeats=args.repeats,
                g_long=G_LONG, g_mid=G_MID, kv_bytes_per_token=per_token,
                kv_budget_gib=args.kv_budget_gib, torch=torch.__version__,
                transformers=transformers.__version__, gpu=torch.cuda.get_device_name(0),
                settings={k: (str(v) if not isinstance(v, (int, float, bool, str, type(None)))
                              else v) for k, v in adapter.settings.items()},
                started=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    if args.engine.startswith("vllm"):
        import vllm
        meta["vllm"] = vllm.__version__
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        f.write(json.dumps(meta) + "\n")
        f.flush()
        for L in args.lengths:
            for B in args.batches:
                rec = dict(kind="cell", engine=args.engine, model=args.model, L=L, B=B)
                footprint = B * (L + G_LONG) * per_token / 2**30
                if footprint > args.kv_budget_gib:
                    rec.update(status="skipped_kv_budget", kv_gib=round(footprint, 2))
                else:
                    try:
                        rec.update(adapter.cell(build_rows(args.model, L, B), args.repeats),
                                   status="ok", kv_gib=round(footprint, 2))
                        if rec.get("step_ms") is None:
                            # the run finished, but the B requests never decoded concurrently
                            rec["status"] = "no_full_decode_iteration"
                    except torch.OutOfMemoryError as exc:
                        rec.update(status="oom", error=str(exc)[:200])
                        torch.cuda.empty_cache()
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v)
                                  for k, v in rec.items() if k != "raw_ms"}), flush=True)
    adapter.close()


if __name__ == "__main__":
    main()
