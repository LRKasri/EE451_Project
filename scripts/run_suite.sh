#!/usr/bin/env bash
# Load-test suite for one model: one process per system configuration. `run` measures backlog
# capacity and then replays open-loop Poisson traces at fractions of it; `runb` is backlog-only.
# Finished configurations are skipped on re-invocation (status file), so the suite can resume.
# Usage: scripts/run_suite.sh <model> <slo_ms> <token_budget> [split] [name-regex]
set -u
cd "$(dirname "$0")/.."
MODEL="${1:?model}"; SLO="${2:?slo ms}"; BUDGET="${3:?token budget}"; SPLIT="${4:-dev}"; ONLY="${5:-.}"
OUT="results/load/${MODEL}_${SPLIT}"; mkdir -p "$OUT"
STATUS="$OUT/suite_status.txt"; touch "$STATUS"
FRACTIONS="0.25 0.5 0.7 0.85 0.95 1.05"
BUCKETS="${BUCKETS:-610 714 821 2048}"      # development-set prompt-length quartiles

launch() {  # launch <name> <args...>
  local name="$1"; shift
  [[ "$name" =~ $ONLY ]] || return 0
  if grep -q "^${name} exit=0 " "$STATUS"; then echo "skip ${name} (done)"; return 0; fi
  PYTHONUNBUFFERED=1 setsid timeout 7200 .venv/bin/python scripts/run_load.py \
    --model "$MODEL" --split "$SPLIT" --slo-ms "$SLO" --reps 3 --warmup 10 --duration 60 \
    --out "$OUT/$name" "$@" > "$OUT/$name.log" 2>&1 &
  local pid=$!
  wait "$pid"; local code=$?
  kill -- "-$pid" 2>/dev/null; sleep 3      # no stray worker or engine process may keep the GPU
  echo "${name} exit=${code} runs=$(grep -c '"kind": "run"' "$OUT/$name/summary.jsonl" 2>/dev/null) gpu_mib_after=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) $(date +%F_%H:%M:%S)" >> "$STATUS"
}
run()  { local name="$1" backlog="$2"; shift 2; launch "$name" --backlog "$backlog" --auto-rates $FRACTIONS "$@"; }
runb() { local name="$1" backlog="$2"; shift 2; launch "$name" --backlog "$backlog" "$@"; }

HF="--engine hf --discipline static --token-budget $BUDGET"

# ---- tier 1: full pipeline (1 CPU worker unless stated) ----------------------------------
run hf_seq        150 $HF --max-batch 1
run hf_fifo_b8    400 $HF --max-batch 8
run hf_fifo_b16   600 $HF --max-batch 16
run hf_fifo_b32   800 $HF --max-batch 32
run hf_len_b16    600 $HF --max-batch 16 --policy length --buckets $BUCKETS
for E in vllm_eager vllm; do      # same kernels; eager = host-bound iterations
  run replay_${E}_gated_b32 1500 --engine $E --discipline gated --max-batch 32 --mode replay
  run replay_${E}_cont      1500 --engine $E --discipline continuous --mode replay
done
run vllm_cont_w1        1500 --engine vllm --discipline continuous --workers 1
run vllm_cont_w2        1500 --engine vllm --discipline continuous --workers 2
run vllm_cont_w4        1500 --engine vllm --discipline continuous --workers 4
run vllm_eager_cont_w1  1500 --engine vllm_eager --discipline continuous --workers 1
run vllm_eager_cont_w2  1500 --engine vllm_eager --discipline continuous --workers 2

# ---- backlog-only ablations ---------------------------------------------------------------
for B in 1 2 4 8 16 32; do        # batch-cap scaling, generation only
  runb cap_hf_fifo_b$B 480 $HF --max-batch $B --mode replay
done
runb cap_hf_len_b8   480 $HF --max-batch 8  --mode replay --policy length --buckets $BUCKETS
runb cap_hf_len_b32  480 $HF --max-batch 32 --mode replay --policy length --buckets $BUCKETS
for E in vllm_eager vllm; do
  for B in 1 4 16 64; do runb cap_${E}_gated_b$B 960 --engine $E --discipline gated --max-batch $B --mode replay; done
done
# overlap ablation at fixed batch composition: full batches only (timer never fires)
runb ov_hf_b16_on    480 $HF --max-batch 16 --timeout-ms 1000000
runb ov_hf_b16_off   480 $HF --max-batch 16 --timeout-ms 1000000 --no-overlap
runb ov_vllm_b32_on  960 --engine vllm --discipline gated --max-batch 32 --timeout-ms 1000000
runb ov_vllm_b32_off 960 --engine vllm --discipline gated --max-batch 32 --timeout-ms 1000000 --no-overlap

# ---- tier 2 ---------------------------------------------------------------------------------
run hf_fifo_b16_t20        600 $HF --max-batch 16 --timeout-ms 20
run hf_cb                  600 --engine hf_cb --discipline continuous
run replay_hf_fifo_b16     600 $HF --max-batch 16 --mode replay
run replay_hf_len_b16      600 $HF --max-batch 16 --mode replay --policy length --buckets $BUCKETS
run replay_vllm_eager_gated_b16 1500 --engine vllm_eager --discipline gated --max-batch 16 --mode replay
run replay_vllm_gated_b16  1500 --engine vllm --discipline gated --max-batch 16 --mode replay
run vllm_cont_w4_bt8192    1500 --engine vllm --discipline continuous --workers 4 --batched-tokens 8192
echo "SUITE_DONE $(date +%F_%H:%M:%S)" >> "$STATUS"
