#!/usr/bin/env bash
set -euo pipefail
D=${1:?run root}
V=$(dirname "$0")
source .venv/bin/activate
test -s "$D/span/summary.json"
name=replay
options=()
case "${2:-private}" in
    shared) name=shared; options+=(--shared-workspace) ;;
    private) ;;
    *) echo 'expected private or shared' >&2; exit 2 ;;
esac
test ! -e "$D/$name"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,memory.used,utilization.gpu,clocks.sm,ecc.errors.uncorrected.volatile.total --format=csv -lms 500 > "$D/$name-gpu.csv" &
monitor=$!
trap 'status=$?; echo "$status" > "$D/$name.status"; kill "$monitor" 2>/dev/null || true' EXIT
date -Is
sha256sum "$V/"*.py > "$D/$name-code.sha256"
python -u "$V/pair.py" --data runs/r1-v1 --device cuda --deterministic --cuda-graphs "${options[@]}" \
    --arm candidate --binding span --seed 2702 --tokens 5000000 --interval 1000000 \
    --out "$D/$name" > "$D/$name.log" 2>&1
date -Is
python "$V/check_replay.py" "$D/span" "$D/$name"
date -Is
