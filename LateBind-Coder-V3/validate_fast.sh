#!/usr/bin/env bash
set -euo pipefail
D=${1:?experiment directory}
source .venv/bin/activate
V=$(dirname "$0")
test -s "$D/shared/summary.json"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
trap 'echo "$?" > "$D/validate.status"' EXIT
date -Is
python -u "$V/profile_training.py" "$D"
opts=(--data runs/r1-v1 --arm candidate --seed 2702 --device cuda --binding span
      --deterministic --cuda-graphs --shared-workspace --tokens 5000000 --out "$D/restore-test")
python -u "$V/pair.py" "${opts[@]}" --stop-after 23 > "$D/stop.log"
python -u "$V/pair.py" "${opts[@]}" --resume --stop-after 51 > "$D/resume.log"
PYTHONPATH="$V" python - "$D" <<'PY'
from compare_runs import steps
from pathlib import Path
import sys
d = Path(sys.argv[1])
a, b = steps(d/'span')[:51], steps(d/'restore-test')
assert len(b) == 51
for x, y in zip(a, b, strict=True):
    for k in ('step', 'batch_id', 'seen', 'answers', 'lr', 'late', 'transformer'):
        assert x[k] == y[k], (k, x['step'])
print('Resume at 23, matched all 51 steps')
PY
date -Is
