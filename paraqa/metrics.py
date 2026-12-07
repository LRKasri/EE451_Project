"""Run-level metrics computed only from per-request records (no values typed by hand)."""
from __future__ import annotations

import statistics


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = q * (len(ordered) - 1)
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def mean(values) -> float | None:
    values = list(values)
    return statistics.fmean(values) if values else None


def summarize(result: dict, warmup_s: float, measure_s: float, slo_ms: float | None = None,
              reference: dict | None = None) -> dict:
    """Statistics over requests whose SCHEDULED arrival falls in the measurement window.

    Latency is completion minus scheduled arrival, so load-generator lag counts against the
    system. `reference` maps (split, qidx) -> reference output token IDs for agreement checks.
    """
    t0 = result["t0_ns"]
    lo, hi = t0 + int(warmup_s * 1e9), t0 + int((warmup_s + measure_s) * 1e9)
    window = [r for r in result["records"] if lo <= r["sched_ns"] < hi]
    ok = [r for r in window if r["status"] == "ok"]
    count = lambda status: sum(r["status"] == status for r in window)  # noqa: E731
    latency = [(r["done_ns"] - r["sched_ns"]) / 1e6 for r in ok]
    thirds = [[], [], []]
    for r in ok:
        thirds[min(2, int(3 * (r["sched_ns"] - lo) / (hi - lo)))].append(
            (r["done_ns"] - r["sched_ns"]) / 1e6)
    done_in_window = sum(lo <= r["done_ns"] < hi for r in result["records"] if r["status"] == "ok")
    last_done = max((r["done_ns"] for r in result["records"] if "done_ns" in r), default=hi)
    last_sched = max((r["sched_ns"] for r in result["records"]), default=hi)
    arrivals = len(window)
    bad = arrivals - len(ok)
    out = dict(
        arrivals=arrivals, ok=len(ok), rejected_queue=count("rejected_queue"),
        rejected_budget=count("rejected_budget"), failed=count("failed"),
        missing=len(result.get("missing", [])),
        offered_rps=arrivals / measure_s, completed_rps=done_in_window / measure_s,
        bad_fraction=bad / arrivals if arrivals else None,
        latency_ms=dict(mean=mean(latency), p50=percentile(latency, .5),
                        p90=percentile(latency, .9), p95=percentile(latency, .95),
                        p99=percentile(latency, .99), max=max(latency, default=None)),
        p95_by_third_ms=[percentile(t, .95) for t in thirds],
        drain_s=max(0.0, (last_done - last_sched) / 1e9),
        breakdown_ms=dict(
            submit_lag=mean((r["arrive_ns"] - r["sched_ns"]) / 1e6 for r in ok),
            prep_wait=mean((r["prep_start_ns"] - r["arrive_ns"]) / 1e6 for r in ok),
            prep=mean((r["prep_end_ns"] - r["prep_start_ns"]) / 1e6 for r in ok),
            ready_wait=mean((r["dispatch_ns"] - r["prep_end_ns"]) / 1e6 for r in ok),
            gpu=mean((r["done_ns"] - r["dispatch_ns"]) / 1e6 for r in ok)),
        prompt_tokens_mean=mean(r["prompt_tokens"] for r in ok),
        generated_tokens_mean=mean(r["generated_tokens"] for r in ok),
        generated_tokens_per_s=sum(r["generated_tokens"] for r in result["records"]
                                   if r["status"] == "ok" and lo <= r["done_ns"] < hi) / measure_s)
    in_window = [b for b in result.get("batches", []) if lo <= b["dispatch_ns"] < hi]
    if in_window:
        out["batches"] = dict(
            n=len(in_window), mean_size=mean(b["size"] for b in in_window),
            max_size=max(b["size"] for b in in_window),
            padding_fraction=mean(b["padding_fraction"] for b in in_window),
            mean_steps=mean(b["steps"] for b in in_window if "steps" in b),
            mean_wall_ms=mean((b["gen_end_ns"] - b["gen_start_ns"]) / 1e6 for b in in_window))
    if reference is not None:
        checked = [r for r in ok if (r["split"], r["qidx"]) in reference]
        same = sum(r["output_ids"] == reference[(r["split"], r["qidx"])] for r in checked)
        out["reference_agreement"] = dict(checked=len(checked), token_exact=same)
    if slo_ms is not None:
        p95 = out["latency_ms"]["p95"]
        third_ok = all(t is not None and t <= slo_ms for t in out["p95_by_third_ms"])
        out["slo"] = dict(
            slo_ms=slo_ms, p95_ok=p95 is not None and p95 <= slo_ms,
            bad_ok=out["bad_fraction"] is not None and out["bad_fraction"] <= 0.01,
            no_growth_ok=third_ok, complete_ok=out["missing"] == 0)
        out["slo"]["feasible"] = all(v for k, v in out["slo"].items() if k.endswith("_ok"))
    return out


def backlog(result: dict) -> dict:
    """Finite-trace capacity: successful completions over the makespan from the first admission
    to the last completion (includes initial fill and final drain)."""
    ok = [r for r in result["records"] if r["status"] == "ok"]
    if not ok:
        return dict(ok=0, makespan_s=None, throughput_rps=None)
    start = min(r["arrive_ns"] for r in result["records"])
    makespan = (max(r["done_ns"] for r in ok) - start) / 1e9
    return dict(ok=len(ok), makespan_s=makespan, throughput_rps=len(ok) / makespan,
                generated_tokens_per_s=sum(r["generated_tokens"] for r in ok) / makespan)


def strip_stop(token_ids: list[int], stops: list[int]) -> list[int]:
    """Output tokens before the first stop token (engines differ on whether they return it)."""
    for index, token in enumerate(token_ids):
        if token in stops:
            return token_ids[:index]
    return token_ids
