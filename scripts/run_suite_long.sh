#!/usr/bin/env bash
# Suite for one (model, prompt) task. Finished configurations are skipped on re-invocation.
#   closed  closed-loop concurrency sweeps on both vLLM arms, with and without copy speculation
#   open    backlog capacity + open-loop Poisson curves for gated / continuous / speculation / CPU workers
#   hf      Hugging Face generate() reference points on the same task
# CONCURRENCY="4 64" in the environment restricts the closed-loop sweep (default: 1 4 16 64).
# Usage: scripts/run_suite_long.sh <model> <prompt> <slo_ms> <blocks: closed,open,hf> [split]
set -u
cd "$(dirname "$0")/.."
MODEL="${1:?model}"; PROMPT="${2:?prompt}"; SLO="${3:?slo ms}"; BLOCKS="${4:?blocks}"; SPLIT="${5:-dev}"
OUT="results/task_${PROMPT}/${MODEL}_${SPLIT}"; mkdir -p "$OUT"
STATUS="$OUT/suite_status.txt"; touch "$STATUS"
FRACTIONS="0.25 0.5 0.7 0.85 0.95 1.05"

launch() {  # launch <name> <args...>
  local name="$1"; shift
  if grep -q "^${name} exit=0 " "$STATUS"; then echo "skip ${name} (done)"; return 0; fi
  PYTHONUNBUFFERED=1 setsid timeout 7200 .venv/bin/python scripts/run_load.py \
    --model "$MODEL" --prompt "$PROMPT" --split "$SPLIT" --slo-ms "$SLO" --reps 3 --warmup 10 --duration 60 \
    --out "$OUT/$name" "$@" > "$OUT/$name.log" 2>&1 &
  local pid=$!
  wait "$pid"; local code=$?
  kill -- "-$pid" 2>/dev/null; sleep 3
  echo "${name} exit=${code} runs=$(grep -c '"kind": "run"' "$OUT/$name/summary.jsonl" 2>/dev/null) gpu_mib_after=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) $(date +%F_%H:%M:%S)" >> "$STATUS"
}

if [[ ",$BLOCKS," == *",closed,"* ]]; then
  for C in ${CONCURRENCY:-1 4 16 64}; do
    N=$(( C * 60 )); [ "$N" -lt 120 ] && N=120; [ "$N" -gt 600 ] && N=600
    for E in vllm_eager vllm; do
      for K in 0 4; do
        SPEC=""; [ "$K" -gt 0 ] && SPEC="--spec-tokens $K"
        launch "cl_${E}_c${C}_k${K}" --engine "$E" --discipline continuous --mode replay \
          --backlog "$N" --inflight "$C" $SPEC
      done
    done
  done
fi

if [[ ",$BLOCKS," == *",open,"* ]]; then
  for E in vllm_eager vllm; do
    launch "open_${E}_gated_b32" --engine "$E" --discipline gated --max-batch 32 --mode replay --backlog 900 --auto-rates $FRACTIONS
    launch "open_${E}_cont"      --engine "$E" --discipline continuous --mode replay --backlog 900 --auto-rates $FRACTIONS
    launch "open_${E}_cont_k4"   --engine "$E" --discipline continuous --mode replay --backlog 900 --auto-rates $FRACTIONS --spec-tokens 4
  done
  launch "open_vllm_cont_w1" --engine vllm --discipline continuous --workers 1 --backlog 900 --auto-rates $FRACTIONS
  launch "open_vllm_cont_w2" --engine vllm --discipline continuous --workers 2 --backlog 900 --auto-rates $FRACTIONS
fi

if [[ ",$BLOCKS," == *",hf,"* ]]; then
  HF="--engine hf --discipline static --token-budget 32768"
  launch "hf_seq"     $HF --max-batch 1 --backlog 60  --auto-rates $FRACTIONS --max-duration 150
  launch "hf_fifo_b8" $HF --max-batch 8 --backlog 240 --auto-rates $FRACTIONS --max-duration 150
fi
echo "BLOCKS_DONE ${BLOCKS} $(date +%F_%H:%M:%S)" >> "$STATUS"
