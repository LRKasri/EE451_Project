#!/usr/bin/env python3
"""Sequential (batch-size-one) natural-EOS QA baseline: quality, lengths and stage times.

This is the correctness reference S0: prepare one request, generate it, then the next.
Writes per-question records and a summary; every number in the summary is recomputed from them.
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paraqa import config  # noqa: E402
from paraqa.prep import limit_native_threads  # noqa: E402

limit_native_threads(1)


def pct(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(round(q * (len(values) - 1))))]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=("dev", "eval"), default="dev")
    ap.add_argument("--model", default="qwen3-0.6b")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=config.MAX_NEW_TOKENS)
    ap.add_argument("--prompt", default=None, help="prompt template name (default: the frozen one)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    import torch
    import transformers

    from paraqa import data, quality
    from paraqa.hf_exec import generate_batch, load_model
    from paraqa.prep import Preparer

    if not data.index_paths()[0].exists():
        print("building index:", data.build_index(), flush=True)
    questions = data.load_questions(args.split)[: args.limit]
    prep = Preparer(args.model, prompt=args.prompt)
    model, tokenizer = load_model(args.model)
    for q in questions[:3]:                                  # warm-up, not recorded
        generate_batch(model, tokenizer, [prep.prepare(q["question"])["prompt_ids"]],
                       args.max_new_tokens)
    args.out.mkdir(parents=True, exist_ok=True)
    records = []
    torch.cuda.reset_peak_memory_stats()
    for q in questions:
        t0 = time.perf_counter()
        p = prep.prepare(q["question"])
        g = generate_batch(model, tokenizer, [p["prompt_ids"]], args.max_new_tokens)
        row = g["rows"][0]
        total_s = time.perf_counter() - t0
        records.append(dict(
            id=q["id"], question=q["question"], answers=q["answers"], prediction=row["text"],
            **quality.score(row["text"], q["answers"]),
            contained=quality.contained(row["text"], q["answers"]),
            recall_at_k=q["evidence_id"] in p["passage_ids"], passage_ids=p["passage_ids"],
            passages_kept=p["passages_kept"], prompt_tokens=p["prompt_tokens"],
            generated_tokens=row["generated_tokens"], hit_cap=row["hit_cap"],
            embed_s=p["embed_s"], search_s=p["search_s"], tokenize_s=p["tokenize_s"],
            generate_s=g["wall_s"], total_s=total_s, prompt_ids=p["prompt_ids"],
            output_ids=row["token_ids"]))
    (args.out / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))

    def mean(key):
        return statistics.fmean(float(r[key]) for r in records)

    gen = [r["generated_tokens"] for r in records]
    lens = [r["prompt_tokens"] for r in records]
    lat = [r["total_s"] for r in records]
    summary = dict(
        kind="sequential_batch1_natural_eos", split=args.split, model=args.model, n=len(records),
        em=mean("em"), f1=mean("f1"), containment=mean("contained"), prompt=prep.prompt_name,
        recall_at_k=100 * mean("recall_at_k"),
        not_found=sum(r["prediction"].strip().lower().startswith("not found") for r in records),
        empty=sum(not r["prediction"] for r in records), hit_cap=sum(r["hit_cap"] for r in records),
        truncated_prompts=sum(r["passages_kept"] < config.RETRIEVAL_K for r in records),
        prompt_tokens=dict(min=min(lens), p50=pct(lens, .5), p95=pct(lens, .95), max=max(lens),
                           mean=statistics.fmean(lens)),
        generated_tokens=dict(min=min(gen), p50=pct(gen, .5), p90=pct(gen, .9), p95=pct(gen, .95),
                              p99=pct(gen, .99), max=max(gen), mean=statistics.fmean(gen)),
        ms=dict(embed=1e3 * mean("embed_s"), search=1e3 * mean("search_s"),
                tokenize=1e3 * mean("tokenize_s"), generate=1e3 * mean("generate_s"),
                total_mean=1e3 * statistics.fmean(lat), total_p50=1e3 * pct(lat, .5),
                total_p95=1e3 * pct(lat, .95)),
        peak_cuda_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
        max_new_tokens=args.max_new_tokens, dtype="float16", attention="sdpa",
        versions=dict(torch=torch.__version__, transformers=transformers.__version__),
        gpu=torch.cuda.get_device_name(0), model_path=str(config.model_path(args.model)))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
