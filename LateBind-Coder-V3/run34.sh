#!/usr/bin/env bash
# V3.4: the seeds and long runs are launched separately, after checking results.
set -euo pipefail
source .venv/bin/activate
D=$1
stage=$2
V=$(dirname "$0")
exec >> "$D/$stage-main.log" 2>&1
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,memory.used,utilization.gpu,clocks.sm,ecc.errors.uncorrected.volatile.total --format=csv -l 3 > "$D/$stage-gpu.csv" &
monitor=$!
trap 'rc=$?; echo "$rc" > "$D/$stage.status"; kill "$monitor" 2>/dev/null || true' EXIT
date -Is
df -h .
train34() {
  name="$1"
  shift
  date -Is
  python -u "$V/train34.py" --data "$D/data" --out "$D/$name" --precision amp "$@" > "$D/$name.log" 2>&1
  tail -2 "$D/$name.log" | cut -c1-200
  date -Is
}
case "$stage" in
  seeds)
    python "$V/test34.py" --cuda -v
    for s in 2702 2703 2704; do
      train34 "seed-$s" --pilot --seed "$s" --tokens 5000000 --interval 5000000
      python -u "$V/evaluate34.py" "$D" "seed-$s" dev32 new33 extra33 novel34
    done
    ;;
  long)
    train34 long --seed 2705 --tokens 100000000 --interval 10000000
    python -u "$V/evaluate34.py" "$D" long dev32 new33 extra33 novel34 reg32 legacy32
    ;;
  *) exit 2;;
esac
date -Is
