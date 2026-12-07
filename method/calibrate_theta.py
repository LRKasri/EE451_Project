#!/usr/bin/env python3
"""Load threshold theta of the load-adaptive policy, from a calibration sweep of the top rung on development
questions: the 90th percentile of the load seen at the highest calibration rate whose p95 latency stays within
half the SLO (if no rate qualifies, at the lowest rate). Load = requests in flight + ready queue.
Usage: calibrate_theta.py <summary.jsonl> <policy name> <slo_ms>"""
import json
import math
import sys

path, pol, slo = sys.argv[1], sys.argv[2], float(sys.argv[3])
runs = [json.loads(l) for l in open(path) if '"kind": "run"' in l]
runs = [r for r in runs if r["policy"] == pol]
ok = [r for r in runs if r["latency_ms"]["p95"] is not None and r["latency_ms"]["p95"] <= slo / 2]
pick = max(ok, key=lambda r: r["rate"]) if ok else min(runs, key=lambda r: r["rate"])
print(int(math.ceil(pick["load_seen"]["p90"])))
