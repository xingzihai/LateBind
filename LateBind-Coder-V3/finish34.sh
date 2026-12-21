#!/usr/bin/env bash
set -euo pipefail
source .venv/bin/activate
D=$1
V=$(dirname "$0")
test ! -e "$D/finish.status"
exec >> "$D/finish.log" 2>&1
trap 'echo "$?" > "$D/finish.status"' EXIT
for i in {1..900}; do
  if test -s "$D/long.status"; then break; fi
  sleep 2
done
grep -qx 0 "$D/long.status"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
test ! -e "$D/long-h1.jsonl"
test ! -e "$D/long-h2.jsonl"
test ! -e "$D/long-h3.jsonl"
date -Is
python -u "$V/evaluate34.py" "$D" long h1-prompts h2-prompts h3-prompts
for task in h1 h2 h3; do
  mv "$D/long-$task-prompts.jsonl" "$D/long-$task.jsonl"
done
python "$V/verify34.py" "$D" seed-2702 seed-2703 seed-2704 long --native-lr | tee "$D/native-lr.log"
date -Is
python -u "$V/speed34.py" "$D"
date -Is
nvidia-smi --query-gpu=temperature.gpu,memory.used,ecc.errors.uncorrected.volatile.total --format=csv
df -h .
