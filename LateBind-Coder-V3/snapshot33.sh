#!/usr/bin/env bash
# CPU-only diagnostics from immutable training snapshots. Do not select on these results.
set -euo pipefail
D=$1
V=$(dirname "$0")
shift
for path in "$@"; do
  if ! test -s "$D/$(basename "$path" .pt)-dev32.jsonl"; then
    python3 "$V/evaluate33.py" "$D" long dev32 new33 --snapshot "$path" --device cpu
  fi
done
