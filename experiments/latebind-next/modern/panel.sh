#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
run="${LATEBIND_RUN:-runs/modern}"
mkdir -p "$run"
pids=()
for mode in post read multi attention; do
  for peak in 3e-04 8e-04; do
    python -u modern/pilot.py "$mode" "$peak" "$@" >> "$run/$mode-$peak.log" 2>&1 &
    pids+=("$!")
  done
done
status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
exit "$status"
