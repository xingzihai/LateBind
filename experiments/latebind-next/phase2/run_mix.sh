#!/usr/bin/env bash
# Default is the four primary arms. Run a single head / variant by explicit arguments.
set -eu
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="$PWD/modern:$PWD/phase2"
mkdir -p runs/phase2
run_arm() {
  local mode="$1" head="$2" seed="$3"
  local log="runs/phase2/mix-$mode-$head-$seed.log"
  python -u phase2/train_mix.py "$mode" "$head" --seed "$seed" >> "$log" 2>&1
  python -u phase2/mix_eval.py "$mode" "$head" --seed "$seed"
}
if [ "$#" -gt 0 ]; then
  run_arm "$1" "$2" "${3:-11}"
else
  pids=()
  for head in generate extract token span; do
    run_arm read "$head" 11 &
    pids+=("$!")
  done
  status=0
  for pid in "${pids[@]}"; do wait "$pid" || status=1; done
  exit "$status"
fi
