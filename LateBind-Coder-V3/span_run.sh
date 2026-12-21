#!/usr/bin/env bash
# Run after both V3.0 arms are complete, in the same environment.
set -euo pipefail
source .venv/bin/activate
D=${1:?formal run root}
V=$(dirname "$0")
test -s "$D/candidate/summary.json"
test -s "$D/control/summary.json"
test ! -e "$D/span"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,memory.used,utilization.gpu,clocks.sm,ecc.errors.uncorrected.volatile.total --format=csv -l 2 > "$D/span-gpu.csv" &
monitor=$!
trap 'status=$?; echo "$status" > "$D/span.status"; kill "$monitor" 2>/dev/null || true' EXIT
date -Is
sha256sum "$V/"*.py "$V/span_run.sh" > "$D/span-code.sha256"
python "$V/test_span.py" --cuda -v
python -u "$V/pair.py" --device cuda --deterministic --binding span --arm candidate --seed 2702 \
    --tokens 5000000 --data runs/r1-v1 --interval 1000000 --out "$D/span" > "$D/span.log" 2>&1
date -Is
python "$V/compare_runs.py" "$D" | tee "$D/ablation.log"
opts=(--device cuda --data runs/r1-v1 --generate --final-only)
python -u "$V/dev.py" "${opts[@]}" --run "$D/span" --out "$D/span-dev"
python -u "$V/dev.py" "${opts[@]}" --run "$D/span" --out "$D/span-regression" --regression
for m in candidate span; do
    python -u "$V/dev.py" "${opts[@]}" --run "$D/$m" --out "$D/$m-names" --names "$D/probes.jsonl"
done
date -Is
python -u "$V/compare_speed.py" --root "$D" --out "$D/compare-speed"
nvidia-smi -q -d ECC,TEMPERATURE,POWER > "$D/end-span-gpu.log"
date -Is
