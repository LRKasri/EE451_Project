#!/usr/bin/env python3
"""Open-loop (Poisson) or backlogged load test of one system configuration.

For every arrival rate and repetition this replays a seeded trace against the configured system
and stores (a) every per-request record and (b) one summary line. Summaries are recomputed from
the stored records; nothing is carried over between runs except the loaded engine and workers.
"""
import argparse
import gzip
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paraqa import config  # noqa: E402
from paraqa.prep import limit_native_threads  # noqa: E402

limit_native_threads(1)


def load_reference(model: str, split: str, prompt: str | None = None) -> dict | None:
    suffix = "" if prompt in (None, config.PROMPT) else f"_{prompt}"
    path = config.RESULTS / "reference" / f"{model}_{split}{suffix}" / "records.jsonl"
    if not path.exists():
        return None
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return {(split, i): r["output_ids"] for i, r in enumerate(rows)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--engine", choices=("hf", "hf_cb", "vllm", "vllm_eager"), required=True)
    ap.add_argument("--discipline", choices=("static", "gated", "continuous"), required=True)
    ap.add_argument("--model", default="qwen3-0.6b")
    ap.add_argument("--policy", choices=("fifo", "length"), default="fifo")
    ap.add_argument("--max-batch", type=int, default=8)
    ap.add_argument("--token-budget", type=int, default=None)
    ap.add_argument("--timeout-ms", type=float, default=0.0)
    ap.add_argument("--aging-ms", type=float, default=50.0)
    ap.add_argument("--buckets", type=int, nargs="+", default=[256, 512, 1024, 2048])
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--mode", choices=("full", "replay"), default="full")
    ap.add_argument("--no-overlap", action="store_true")
    ap.add_argument("--rates", type=float, nargs="*", default=[])
    ap.add_argument("--backlog", type=int, default=0, help="backlogged run with this many requests")
    ap.add_argument("--auto-rates", type=float, nargs="*", default=[],
                    help="arrival rates as fractions of the backlog throughput measured in this run")
    ap.add_argument("--min-arrivals", type=int, default=500,
                    help="extend runs at >= 75%% of capacity to reach this many arrivals")
    ap.add_argument("--max-duration", type=float, default=240.0)
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--warmup", type=float, default=10.0)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--split", choices=("dev", "eval"), default="dev")
    ap.add_argument("--slo-ms", type=float, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=config.MAX_NEW_TOKENS)
    ap.add_argument("--batched-tokens", type=int, default=None,
                    help="per-iteration token budget of a continuous engine (engine default if unset)")
    ap.add_argument("--stop-after-infeasible", type=int, default=0,
                    help="stop the rate sweep after this many consecutive infeasible rates (0 = never)")
    ap.add_argument("--prompt", default=None, help="prompt template name (default: the frozen one)")
    ap.add_argument("--spec-tokens", type=int, default=0,
                    help="n-gram copy speculation length on a vLLM engine (0 = off)")
    ap.add_argument("--inflight", type=int, default=None,
                    help="cap on requests inside a continuous engine; with --backlog this is a "
                         "closed loop with that many concurrent clients")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    import torch

    from paraqa import data, metrics
    from paraqa.batching import Policy
    from paraqa.serve import Server, backlog_trace, make_trace

    n_questions = len(data.load_questions(args.split))
    policy = Policy(kind=args.policy, max_batch=args.max_batch, token_budget=args.token_budget,
                    max_new_tokens=args.max_new_tokens, timeout_ms=args.timeout_ms,
                    aging_ms=args.aging_ms, buckets=tuple(args.buckets))
    engine_kwargs = {}
    if args.batched_tokens is not None:
        key = "max_batch_tokens" if args.engine == "hf_cb" else "max_num_batched_tokens"
        engine_kwargs[key] = args.batched_tokens
    extra = {}
    if args.spec_tokens:
        assert args.engine.startswith("vllm"), "copy speculation is only wired for vLLM engines"
        engine_kwargs["speculative_config"] = dict(method="ngram", prompt_lookup_max=3,
                                                   num_speculative_tokens=args.spec_tokens,
                                                   prompt_lookup_min=1)
    if args.prompt is not None:
        extra["prompt"] = args.prompt
    if args.inflight is not None:
        extra["inflight_cap"] = args.inflight
    server = Server(engine=args.engine, model=args.model, discipline=args.discipline, policy=policy,
                    prep_workers=args.workers if args.mode == "full" else 0,
                    max_new_tokens=args.max_new_tokens, engine_kwargs=engine_kwargs, **extra)
    server.start()
    payloads = server.prepare_all(args.split, range(n_questions)) if args.mode == "replay" else None
    reference = load_reference(args.model, args.split, args.prompt)
    args.out.mkdir(parents=True, exist_ok=True)
    meta = dict(kind="meta", argv=sys.argv[1:], torch=torch.__version__,
                gpu=torch.cuda.get_device_name(0), started=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                reference_available=reference is not None)
    summary_path = args.out / "summary.jsonl"
    with summary_path.open("w") as summary_file:
        summary_file.write(json.dumps(meta) + "\n")

        def execute(label, trace, warmup, measure, block, rate):
            result = server.run(trace, mode=args.mode, payloads=payloads,
                                overlap=not args.no_overlap, block=block,
                                timeout_s=warmup + measure + 600)
            summary = metrics.summarize(result, warmup, measure, args.slo_ms, reference)
            if block:
                summary["backlog"] = metrics.backlog(result)
            peaks = [b["peak_mib"] for b in result["batches"] if "peak_mib" in b]
            if peaks:
                summary["peak_cuda_allocated_mib"] = max(peaks)
            summary.update(kind="run", label=label, rate=rate, config=result["config"],
                           wall_s=(result["end_ns"] - result["t0_ns"]) / 1e9,
                           n_iterations=len(result["iterations"]))
            with gzip.open(args.out / f"{label}.jsonl.gz", "wt") as f:
                f.write(json.dumps(dict(kind="header", t0_ns=result["t0_ns"],
                                        end_ns=result["end_ns"], config=result["config"],
                                        missing=result["missing"])) + "\n")
                for rec in result["records"]:
                    f.write(json.dumps(dict(kind="request", **rec)) + "\n")
                for batch in result["batches"]:
                    f.write(json.dumps(dict(kind="batch", **batch)) + "\n")
                for it in result["iterations"]:
                    f.write(json.dumps(dict(kind="iteration", **it)) + "\n")
            summary_file.write(json.dumps(summary) + "\n")
            summary_file.flush()
            lat = summary["latency_ms"]
            print(json.dumps(dict(
                label=label, rate=rate, arrivals=summary["arrivals"], ok=summary["ok"],
                rejected=summary["rejected_queue"], completed_rps=round(summary["completed_rps"], 2),
                p50=None if lat["p50"] is None else round(lat["p50"], 1),
                p95=None if lat["p95"] is None else round(lat["p95"], 1),
                feasible=summary.get("slo", {}).get("feasible"),
                batch=summary.get("batches", {}).get("mean_size"),
                backlog_rps=summary.get("backlog", {}).get("throughput_rps"),
                peak_mib=summary.get("peak_cuda_allocated_mib"),
                agree=summary.get("reference_agreement"))), flush=True)
            return summary

        # short unrecorded warm-up so the first measured run does not pay one-off costs
        server.run(backlog_trace(32, seed=1, split=args.split, n_questions=n_questions, label="w"),
                   mode=args.mode, payloads=payloads, block=True)
        capacity = []
        if args.backlog:
            for rep in range(args.reps):
                trace = backlog_trace(args.backlog, seed=config.SEED + rep, split=args.split,
                                      n_questions=n_questions, label=f"b{rep}_")
                capacity.append(execute(f"backlog_rep{rep}", trace, 0.0, 1e9, True,
                                        None)["backlog"]["throughput_rps"])
        rates = list(args.rates)
        if args.auto_rates:
            assert capacity, "--auto-rates needs --backlog"
            base = sorted(capacity)[len(capacity) // 2]
            rates += [round(fraction * base, 3) for fraction in args.auto_rates]
            print(f"backlog capacity (median) {base:.3f} rps -> rates {rates}", flush=True)
        misses = 0
        for rate in rates:
            feasible = []
            near = bool(capacity) and rate >= 0.75 * sorted(capacity)[len(capacity) // 2]
            duration = args.duration
            if near or not capacity:
                duration = min(args.max_duration, max(args.duration, args.min_arrivals / rate))
            for rep in range(args.reps):
                trace = make_trace(rate, args.warmup + duration, seed=config.SEED + rep,
                                   split=args.split, n_questions=n_questions, label=f"r{rep}_")
                summary = execute(f"rate{rate:g}_rep{rep}", trace, args.warmup, duration,
                                  False, rate)
                feasible.append(summary.get("slo", {}).get("feasible"))
            misses = misses + 1 if (args.slo_ms is not None and not any(feasible)) else 0
            if args.stop_after_infeasible and misses >= args.stop_after_infeasible:
                print(f"stopping sweep: {misses} consecutive infeasible rates", flush=True)
                break
    server.close()


if __name__ == "__main__":
    main()
