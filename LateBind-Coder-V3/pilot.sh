#!/usr/bin/env bash
# Short, independent one-million-token pilots. Never launch the 5M protocol here.
set -euo pipefail
v3=LateBind-Coder-V3
data=runs/r1-v1
out=${1:?pass a new output directory}
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
mkdir "$out"
nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,memory.used,utilization.gpu,clocks.sm,ecc.errors.uncorrected.volatile.total --format=csv -l 1 > "$out/monitor.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
OMP_NUM_THREADS=3 python "$v3/test_r1.py" -v
for arm in control candidate; do
    opts=(--data "$data" --device cuda --arm "$arm" --deterministic --tokens 1000000 --seed 2702 --interval 1000000)
    python -u "$v3/pair.py" "${opts[@]}" --out "$out/$arm" > "$out/$arm.log" 2>&1
    tail -1 "$out/$arm.log"
done
# Restart the control after 250 updates. Compare full model and optimizer state.
opts=(--data "$data" --device cuda --arm control --deterministic --tokens 1000000 --seed 2702 --interval 1000000)
python -u "$v3/pair.py" "${opts[@]}" --out "$out/partial" --stop-after 250 > "$out/partial.log" 2>&1
mkdir "$out/replay"
cp "$out/partial/"{pair.pt,settings.json} "$out/replay/"
python -u "$v3/pair.py" "${opts[@]}" --out "$out/replay" --resume > "$out/replay.log" 2>&1
python - "$out" <<'PY' | tee "$out/compare.log"
import json, torch, sys
from pathlib import Path
d = Path(sys.argv[1])
torch.set_num_threads(3)
a,b = [torch.load(d/x/'pair.pt',map_location='cpu',weights_only=True) for x in ('control','replay')]
def steps(x):
    return [json.loads(s) for s in next((d/x).glob('steps-*.jsonl')).read_text().splitlines()]
for i,j in zip(steps('control'),steps('partial')+steps('replay'),strict=True):
    for key in ('step','batch_id','answers','lr','seen'):
        assert i[key] == j[key]
print('batch sequence matched',a['i'])
for key in ('i','seen','answers','late','transformer','late-opt','transformer-opt'):
    torch.testing.assert_close(a[key],b[key],atol=0,rtol=0)
    print('exact match',key)
PY
for arm in control candidate; do
    python -u "$v3/dev.py" --device cuda --data "$data" --run "$out/$arm" --out "$out/$arm-dev" --generate
done
