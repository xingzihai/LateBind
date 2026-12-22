#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="$PWD/modern:$PWD/phase2"
mkdir -p runs/phase2
python modern/tests/data_checks.py
pids=()
for mode in read attention; do
  for seed in 11 23 47; do
    stem=pointer-$mode
    if [ "$seed" != 11 ]; then stem=$stem-$seed; fi
    if [ ! -e "runs/modern/$stem.npz" ]; then
      python -u modern/pointer.py "$mode" --seed "$seed" > "runs/phase2/$stem.log" 2>&1 &
      pids+=("$!")
    fi
  done
done
for pid in "${pids[@]}"; do wait "$pid"; done
python phase2/verify.py
