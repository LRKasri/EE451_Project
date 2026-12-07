#!/usr/bin/env bash
# Profile every engine configuration for one model, one process per configuration.
# Usage: scripts/run_profile_sweep.sh <model> [kv_budget_gib]
set -u
cd "$(dirname "$0")/.."
MODEL="${1:?model name}"; BUDGET="${2:-4.5}"
OUT="results/profile/${MODEL}"; mkdir -p "$OUT"
STATUS="$OUT/sweep_status.txt"; : > "$STATUS"
for ENGINE in ${ENGINES:-vllm vllm_eager hf_static hf_cb hf_cb_graph}; do
  PYTHONUNBUFFERED=1 setsid timeout 5400 .venv/bin/python scripts/profile_engine.py \
    --engine "$ENGINE" --model "$MODEL" --kv-budget-gib "$BUDGET" \
    --out "$OUT/${ENGINE}.jsonl" > "$OUT/${ENGINE}.log" 2>&1 &
  PID=$!
  wait "$PID"; CODE=$?
  kill -- "-$PID" 2>/dev/null; sleep 3
  F="$OUT/${ENGINE}.jsonl"
  echo "${ENGINE} exit=${CODE} with_step=$(grep -c '"status": "ok"' "$F" 2>/dev/null) no_step=$(grep -c '"status": "no_full_decode_iteration"' "$F" 2>/dev/null) skipped_budget=$(grep -c '"status": "skipped_kv_budget"' "$F" 2>/dev/null) oom=$(grep -c '"status": "oom"' "$F" 2>/dev/null) $(date +%H:%M:%S)" >> "$STATUS"
done
echo "SWEEP_DONE $(date +%H:%M:%S)" >> "$STATUS"
