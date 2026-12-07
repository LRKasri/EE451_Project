#!/usr/bin/env bash
# Host-delay dial: busy-wait d ms at the start of every engine iteration of vLLM (CUDA graphs on), so only
# host time changes. For each d, closed-loop runs at 1/4/16/64 requests in flight with and without 4-token
# copy speculation, plus run-to-completion batches of 16.
# Usage: scripts/run_dial.sh <model> [delays (ms), default "0 3 6 10"]
set -u
cd "$(dirname "$0")/.."
MODEL="${1:?model}"; DELAYS="${2:-0 3 6 10}"; PY="${PY:-.venv/bin/python}"
HOOK="$PWD/tools/delay_hook"; BASE="results/delay_dial/${MODEL}_dev"
for d in $DELAYS; do
  mkdir -p "$BASE/d$d"
  ENVS=(PARAQA_STEP_DELAY_MS="$d"); [ "$d" != 0 ] && ENVS+=(PYTHONPATH="$HOOK")
  run() {  # run <name> <args...>
    local name="$1"; shift
    env "${ENVS[@]}" "$PY" scripts/run_load.py --model "$MODEL" --prompt sentence_user --split dev --engine vllm \
      --mode replay --reps 3 --slo-ms 100000 --out "$BASE/d$d/$name" "$@" > "$BASE/d$d/$name.log" 2>&1
    echo "d=$d $name exit $?"
  }
  for C in 1 4 16 64; do
    N=$(( C * 60 )); [ "$N" -lt 120 ] && N=120; [ "$N" -gt 600 ] && N=600
    run "cl_c${C}_k0" --discipline continuous --backlog "$N" --inflight "$C"
    run "cl_c${C}_k4" --discipline continuous --backlog "$N" --inflight "$C" --spec-tokens 4
  done
  run gated_b16 --discipline gated --max-batch 16 --backlog 480
done
