#!/usr/bin/env bash
# Score our monitor head and the two baselines (prompted base model, Qwen3Guard) with 3 seeds each.
# Usage: scripts/run_eval_all.sh [data repo] [out dir]   (python from $PY, default: python)
set -euo pipefail
cd "$(dirname "$0")/.."
DATA="${1:-picolo1/alignment-monitor-v3-eval}"; OUT="${2:-results/eval}"; PY="${PY:-python}"
for model in picolo1/qwen3-4b-alignment-monitor Qwen/Qwen3-4B-Instruct-2507 Qwen/Qwen3Guard-Gen-4B; do
  for seed in 0 1 2; do
    "$PY" scripts/eval_monitor.py --model "$model" --data "$DATA" --seed "$seed" --out-dir "$OUT"
  done
done
