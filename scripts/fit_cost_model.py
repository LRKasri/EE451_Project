#!/usr/bin/env python3
"""Fit one iteration cost model per engine configuration to its profile cells.

    iteration time = c + max(h, W)                                   (ms)
    decode  iteration, B requests at context L :  W = B * (beta + gamma * L)
    prefill iteration, n tokens at context L   :  W = pi * n + kappa * n * L

h is the host time to issue an iteration (GPU work below h is hidden), c a fixed cost.
A continuous engine prefills B prompts over ceil(B*L / budget) iterations; `generate()` uses one.
Two variants are fitted and both are reported: `max` (all six parameters) and `additive`
(h fixed to 0). Fits minimise relative error from several starting points; `--holdout` fits on a
coarse sub-grid and scores the remaining cells. Nothing is selected silently.
"""
import argparse
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
NAMES = ("h", "c", "beta", "gamma", "pi", "kappa")


def load(path: Path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    meta = next(r for r in rows if r["kind"] == "meta")
    cells = [r for r in rows if r["kind"] == "cell" and r["status"] == "ok"]
    budget = meta["settings"].get("max_num_batched_tokens") or meta["settings"].get("max_batch_tokens")
    return meta, cells, (int(budget) if budget else None)


def step_model(p, B, L):
    h, c, beta, gamma = p[0], p[1], p[2], p[3]
    return c + np.maximum(h, B * (beta + gamma * L))


def prefill_model(p, B, L, budget):
    h, c, pi, kappa = p[0], p[1], p[4], p[5]
    out = np.zeros(len(B))
    for i, (b, l) in enumerate(zip(B, L)):
        remaining, total = b * l, 0.0
        chunk_cap = remaining if budget is None else budget
        while remaining > 0:
            n = min(chunk_cap, remaining)
            total += c + max(h, pi * n + kappa * n * l)
            remaining -= n
        out[i] = total
    return out


def fit(B, L, step, pre, budget, additive: bool):
    base = float(np.median(step[B == B.min()]))
    work = B * L
    top = int(np.argmax(work))
    gamma0 = max(step[top] - (0 if additive else 0.0), 1e-3) / work[top]
    pi0 = pre[int(np.argmax(work))] / work.max()
    lower = np.zeros(6)
    upper = np.full(6, np.inf)
    if additive:
        upper[0] = 1e-9
    best = None
    starts = itertools.product((0.0, 0.5, 0.95), (0.25, 1.0, 4.0), (0.25, 1.0), (0.0, 1e-7))
    for h_frac, g_scale, pi_scale, kappa0 in starts:
        h0 = 0.0 if additive else h_frac * base
        x0 = np.array([h0, max(base - h0, 1e-3), 0.01, g_scale * gamma0, pi_scale * pi0, kappa0])
        x0 = np.clip(x0, lower, np.minimum(upper, 1e9))

        def residual(p):
            return np.concatenate([(step_model(p, B, L) - step) / step,
                                   (prefill_model(p, B, L, budget) - pre) / pre])
        try:
            res = least_squares(residual, x0, bounds=(lower, upper), x_scale="jac", max_nfev=400)
        except ValueError:
            continue
        if best is None or res.cost < best.cost:
            best = res
    return best.x


def errors(pred, y) -> dict:
    rel = np.abs(pred - y) / y
    return dict(mape_pct=float(100 * rel.mean()), max_pct=float(100 * rel.max()), n=int(len(y)))


def analyse(path: Path, holdout: bool) -> dict:
    meta, cells, budget = load(path)
    B = np.array([c["B"] for c in cells], float)
    L = np.array([c["L"] for c in cells], float)
    step = np.array([c["step_ms"] for c in cells], float)
    pre = np.array([c["prefill_ms"] for c in cells], float)
    static = meta["engine"] == "hf_static"
    budget = None if static else budget
    train = np.ones(len(cells), bool)
    if holdout:
        train = np.isin(B, [1, 4, 16, 64]) & np.isin(L, [128, 512, 2048])
    out = dict(engine=meta["engine"], model=meta["model"], cells=len(cells),
               train_cells=int(train.sum()), test_cells=int((~train).sum()),
               prefill_token_budget=budget,
               step_ms=dict(b1=float(np.median(step[B == 1])), min=float(step.min()),
                            max=float(step.max())))
    for variant in ("max", "additive"):
        p = fit(B[train], L[train], step[train], pre[train], budget, additive=(variant == "additive"))
        entry = dict(params={k: float(v) for k, v in zip(NAMES, p)},
                     step_train=errors(step_model(p, B[train], L[train]), step[train]),
                     prefill_train=errors(prefill_model(p, B[train], L[train], budget), pre[train]))
        if holdout and (~train).any():
            test = ~train
            entry["step_test"] = errors(step_model(p, B[test], L[test]), step[test])
            entry["prefill_test"] = errors(prefill_model(p, B[test], L[test], budget), pre[test])
        # batch size at which decode work equals the batch-independent cost (h + c)
        entry["knee_batch"] = {}
        for L_ref in (256, 768, 2048):
            per_request = p[2] + p[3] * L_ref
            entry["knee_batch"][str(L_ref)] = (
                float((p[0] + p[1]) / per_request) if per_request > 0 else math.inf)
        out[variant] = entry
    return out


def show(r: dict) -> None:
    print(f"\n{r['model']} / {r['engine']}: {r['cells']} cells (train {r['train_cells']}, test "
          f"{r['test_cells']}); step {r['step_ms']['min']:.2f}-{r['step_ms']['max']:.2f} ms")
    for variant in ("max", "additive"):
        e, p = r[variant], r[variant]["params"]
        line = (f"  {variant:8s} h={p['h']:.2f} c={p['c']:.2f} ms  beta={1e3 * p['beta']:.1f} us/req"
                f"  gamma={1e6 * p['gamma']:.0f} ns/req/tok  pi={1e3 * p['pi']:.2f} us/tok"
                f"  kappa={1e6 * p['kappa']:.2f} ns/tok^2")
        print(line)
        for part in ("step", "prefill"):
            tr = e[f"{part}_train"]
            text = f"    {part:8s} train MAPE {tr['mape_pct']:.1f}% max {tr['max_pct']:.1f}%"
            if f"{part}_test" in e:
                te = e[f"{part}_test"]
                text += f" | test MAPE {te['mape_pct']:.1f}% max {te['max_pct']:.1f}% (n={te['n']})"
            print(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("profiles", type=Path, nargs="+")
    ap.add_argument("--holdout", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    results = [analyse(path, args.holdout) for path in args.profiles]
    for r in results:
        show(r)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
