#!/usr/bin/env python3
"""Open-loop load sweep of sentence-budget policies in the project's serving harness (continuous vLLM).

--policies name=theta:hiB:hiSel:loB:loSel,...  (hiB, hiSel) if load < theta else (loB, loSel);
    selector 0 = whole top-4 passages, 1 = precomputed bi-encoder, 2 = cross-encoder in the engine worker.
For every rate (ascending) the policies run back to back on the same seeded Poisson trace.
Per run: the harness summary (latency, SLO feasibility), budgets used, and containment of the answers.
"""
import argparse
import collections
import gzip
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from budget_serve import BudgetServer, config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3-0.6b")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--split", choices=("dev", "eval"), default="eval")
    ap.add_argument("--slo-ms", type=float, default=4809.0)
    ap.add_argument("--rates", type=float, nargs="+", required=True)
    ap.add_argument("--policies", required=True)
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--warmup", type=float, default=10.0)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--rep-start", type=int, default=0, help="first repetition index (seed = SEED + rep)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    import numpy as np
    import torch
    from transformers import AutoTokenizer

    from paraqa import data, metrics
    from paraqa.quality import contained
    from paraqa.serve import backlog_trace, make_trace

    policies = {}
    for item in args.policies.split(","):
        name, spec = item.split("=")
        policies[name] = [int(float(x)) for x in spec.split(":")]
    questions = data.load_questions(args.split)
    n_q = len(questions)
    tok = AutoTokenizer.from_pretrained(str(config.model_path(args.model)), local_files_only=True)
    server = BudgetServer(engine="vllm", model=args.model, discipline="continuous", prep_workers=args.workers)
    server.start()
    meta = dict(kind="meta", argv=sys.argv[1:], torch=torch.__version__, gpu=torch.cuda.get_device_name(0),
                started=time.strftime("%Y-%m-%dT%H:%M:%S%z"), settings=server.settings, policies=policies)
    summary_path = args.out / "summary.jsonl"
    with summary_path.open("w") as sf:
        sf.write(json.dumps(meta, default=str) + "\n")
        for name, pol in policies.items():                 # unrecorded warm-up per policy
            server.set_policy(*pol)
            server.run(backlog_trace(32, seed=1, split=args.split, n_questions=n_q, label="w"), block=True)
        for ri, rate in enumerate(args.rates):
            for rep in range(args.rep_start, args.rep_start + args.reps):
                names = list(policies) if (ri + rep) % 2 == 0 else list(reversed(policies))
                for name in names:
                    server.set_policy(*policies[name])
                    server.ce_log.clear()
                    trace = make_trace(rate, args.warmup + args.duration, seed=config.SEED + rep,
                                       split=args.split, n_questions=n_q, label=f"r{rep}_")
                    result = server.run(trace, mode="full", block=False,
                                        timeout_s=args.warmup + args.duration + 600)
                    for r in result["records"]:
                        extra = server.ce_log.get(r["req_id"])
                        if extra:
                            r.update(extra)
                    s = metrics.summarize(result, args.warmup, args.duration, args.slo_ms, None)
                    t0 = result["t0_ns"]
                    lo, hi = t0 + int(args.warmup * 1e9), t0 + int((args.warmup + args.duration) * 1e9)
                    win = [r for r in result["records"] if lo <= r["sched_ns"] < hi and r["status"] == "ok"]
                    hits = [contained(tok.decode(r["output_ids"], skip_special_tokens=True).strip(),
                                      questions[r["qidx"]]["answers"]) for r in win]
                    budgets = collections.Counter(f'{r.get("budget")}/{r.get("selector")}' for r in win)
                    ce_rows = [r for r in win if "ce_rpc_ms" in r]
                    loads = [r.get("load_seen", 0) for r in win]
                    s.update(kind="run", policy=name, rate=rate, rep=rep,
                             contain=float(np.mean(hits)) if hits else None,
                             budgets={str(k): v for k, v in budgets.items()},
                             load_seen=dict(p50=float(np.percentile(loads, 50)) if loads else None,
                                            p90=float(np.percentile(loads, 90)) if loads else None,
                                            p95=float(np.percentile(loads, 95)) if loads else None),
                             prompt_tokens=float(np.mean([r["prompt_tokens"] for r in win])) if win else None,
                             ce_rpc_ms=float(np.mean([r["ce_rpc_ms"] for r in ce_rows])) if ce_rows else None,
                             assemble_ms=float(np.mean([r["assemble_ms"] for r in ce_rows])) if ce_rows else None,
                             n_iterations=len(result["iterations"]))
                    sf.write(json.dumps(s, default=str) + "\n")
                    sf.flush()
                    with gzip.open(args.out / f"{name}_rate{rate:g}_rep{rep}.jsonl.gz", "wt") as f:
                        for r in result["records"]:
                            f.write(json.dumps({k: v for k, v in r.items() if k != "output_ids"}) + "\n")
                    lat = s["latency_ms"]
                    print(json.dumps(dict(policy=name, rate=rate, rep=rep, ok=s["ok"], rej=s["rejected_queue"],
                                          rps=round(s["completed_rps"], 1),
                                          p95=None if lat["p95"] is None else round(lat["p95"]),
                                          feasible=s.get("slo", {}).get("feasible"),
                                          contain=None if s["contain"] is None else round(s["contain"], 1),
                                          budgets=s["budgets"], load=s["load_seen"], ptok=s["prompt_tokens"],
                                          ce_ms=s["ce_rpc_ms"])), flush=True)
    server.close()


if __name__ == "__main__":
    main()
