#!/usr/bin/env bash
# Single GPU only. No predictions are executed here.
set -euo pipefail
source .venv/bin/activate
D=$1
stage=$2
mode=$3
V=$(dirname "$0")
exec >> "$D/$stage-main.log" 2>&1
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,memory.used,utilization.gpu,clocks.sm,ecc.errors.uncorrected.volatile.total --format=csv -l 3 > "$D/$stage-gpu.csv" &
monitor=$!
trap 'rc=$?; echo "$rc" > "$D/$stage.status"; kill "$monitor" 2>/dev/null || true' EXIT
date -Is
df -h .
train32() {
  name="$1"
  shift
  date -Is
  python -u "$V/train32.py" --data "$D/data" --out "$D/$name" "$@" > "$D/$name.log" 2>&1
  tail -2 "$D/$name.log" | cut -c1-200
  date -Is
}
case "$stage" in
  test)
    for prec in amp fp32; do
      train32 "sanity-$prec" --precision "$prec" --seed 2702 --tokens 5000000 --interval 5000000 --stop-after 120
    done
    ;;
  seeds)
    for s in 2702 2703 2704; do
      train32 "seed-$s" --precision "$mode" --seed "$s" --tokens 5000000 --interval 5000000
      python -u "$V/evaluate32.py" "$D" "seed-$s" dev32
    done
    ;;
  long)
    train32 long --precision "$mode" --seed 2705 --tokens 100000000 --interval 10000000
    python -u "$V/evaluate32.py" "$D" long dev32 reg32
    ;;
  *) exit 2;;
esac
date -Is
