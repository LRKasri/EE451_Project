#!/usr/bin/env bash
# Load-adaptive sentence-budget context, open-loop serving for one model. Builds the sentence index, calibrates the
# load threshold theta on development questions with the top rung, then sweeps arrival rates on the evaluation
# questions for four policies: the baseline prompt (four whole passages), the top rung, the bottom rung and the
# load-adaptive policy (top rung below theta, bottom rung at or above it).
# A rung is <budget B in passage tokens>:<scorer>, scorer 1 = precomputed bi-encoder, 2 = cross-encoder.
# Usage: bash method/run_method.sh <model> <slo_ms> "<calibration rates>" "<evaluation rates>" <top rung> <bottom rung>
# Example (Qwen3-0.6B): bash method/run_method.sh qwen3-0.6b 4809 "60 80 100" "40 60 80 100 120 140" 192:2 192:1
set -u
cd "$(dirname "$0")"
REPO="$(cd .. && pwd)"; PY="${PY:-$REPO/.venv/bin/python}"
MODEL="${1:?model}"; SLO="${2:?slo ms}"; CAL="${3:?calibration rates}"; EVAL="${4:?evaluation rates}"
TOP="${5:?top rung B:scorer}"; BOTTOM="${6:?bottom rung B:scorer}"
OUT="$REPO/results/method/$MODEL"; mkdir -p "$OUT"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 VLLM_LOGGING_LEVEL=WARNING
export VLLM_WORKER_MULTIPROC_METHOD=spawn PARAQA_REPO="$REPO" PYTHONPATH="$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
COMMON=(--model "$MODEL" --workers 8 --slo-ms "$SLO" --duration 60 --warmup 10)
"$PY" build_sent_index.py
"$PY" run_budget_load.py "${COMMON[@]}" --split dev --rates $CAL --policies "top=1e9:$TOP:0:0" --out "$OUT/calib"
THETA=$("$PY" calibrate_theta.py "$OUT/calib/summary.jsonl" top "$SLO"); echo "theta = $THETA"
"$PY" run_budget_load.py "${COMMON[@]}" --split eval --rates $EVAL --reps 2 --out "$OUT/eval" \
  --policies "baseline=1e9:0:0:0:0,top=1e9:$TOP:0:0,bottom=1e9:$BOTTOM:0:0,adaptive=$THETA:$TOP:$BOTTOM"
