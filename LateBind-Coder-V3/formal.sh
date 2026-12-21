#!/usr/bin/env bash
# Reproduce the three paired arms in a new directory, no generated code execution here.
set -euo pipefail
D=${1:?new run directory}
V=$(dirname "$0")
source .venv/bin/activate
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
mkdir "$D"
D=$(realpath "$D")
python "$V/challenge.py" "$D/probes.jsonl"
for arm in control candidate; do
  python -u "$V/pair.py" --data runs/r1-v1 --arm "$arm" --out "$D/$arm" --device cuda \
    --deterministic --tokens 5000000 --interval 1000000 --seed 2702 > "$D/$arm.log"
done
for arm in control candidate; do
  for suite in dev regression; do
    opts=()
    if [[ "$suite" == regression ]]; then opts+=(--regression); fi
    python "$V/dev.py" --run "$D/$arm" --data runs/r1-v1 --device cuda --out "$D/$arm-$suite" \
      --generate --final-only "${opts[@]}"
  done
done
for arm in control candidate; do
  (cd LateBind-Coder-V2 && python speed.py --device cuda --weights "$D/$arm" \
    --out "$D/$arm-speed" --levels 1 8 32 128 --steps 48 --reps 6)
done
bash "$V/span_run.sh" "$D"
bash "$V/diagnose.sh" "$D"
