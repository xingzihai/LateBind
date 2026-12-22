#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="$PWD/modern:$PWD/phase2:$PWD/phase3"
python phase3/joint3.py check
pids=()
for s in 11 23 47; do
  python -u phase3/joint3.py "$s" >> "runs/phase3/read-mean-B-$s-331-joint.train.log" 2>&1 &
  pids+=("$!")
done
for p in "${pids[@]}"; do wait "$p"; done
python phase3/queue3.py dev read-mean-B-11-331-joint read-mean-B-23-331-joint read-mean-B-47-331-joint --workers 3
