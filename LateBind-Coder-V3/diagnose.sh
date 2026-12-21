#!/usr/bin/env bash
set -euo pipefail
D=${1:?run directory}
V=$(dirname "$0")
source .venv/bin/activate
trap 'echo "$?" > "$D/diag.status"' EXIT
for _ in {1..600}; do
  if test -f "$D/span.status"; then
    grep -qx 0 "$D/span.status"
    test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
    sha256sum "$V/inspect_binding.py" > "$D/diag.sha256"
    date -Is
    python -u "$V/inspect_binding.py" "$D"
    date -Is
    exit 0
  fi
  sleep 2
done
exit 1
