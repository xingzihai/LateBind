#!/usr/bin/env bash
set -euo pipefail
source .venv/bin/activate
D=$1
V=$(dirname "$0")
exec >> "$D/finish.log" 2>&1
trap 'echo "$?" > "$D/finish.status"' EXIT
for i in {1..1800}; do
  if test -f "$D/long.status"; then break; fi
  sleep 2
done
grep -qx 0 "$D/long.status"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
date -Is
python -u "$V/evaluate32.py" "$D" long legacy32
date -Is
python -u "$V/speed32.py" "$D"
date -Is
nvidia-smi --query-gpu=temperature.gpu,memory.used,ecc.errors.uncorrected.volatile.total --format=csv
