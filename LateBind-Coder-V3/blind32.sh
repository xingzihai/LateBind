#!/usr/bin/env bash
set -euo pipefail
source .venv/bin/activate
D=$1
V=$(dirname "$0")
exec >> "$D/blind.log" 2>&1
trap 'echo "$?" > "$D/blind.status"' EXIT
for i in {1..400}; do
  if test -f "$D/finish.status"; then break; fi
  sleep 2
done
grep -qx 0 "$D/finish.status"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
test ! -e "$D/long-h1.jsonl"
date -Is
python -u "$V/evaluate32.py" "$D" long h1-prompts
mv "$D/long-h1-prompts.jsonl" "$D/long-h1.jsonl"
python "$V/verify32.py" "$D" seed-2702 seed-2703 seed-2704 long --native-lr
date -Is
