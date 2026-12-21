#!/usr/bin/env bash
# R0 only. Run from the repository root after handoff/preflight.py and speed.py.
set -euo pipefail
root=$(realpath "${1:?R0 directory containing weights/ and measure/}")
test -s "$root/measure/times.json"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
mkdir "$root/stability"
cd LateBind-Coder-V2
sha256sum -c data.sha256
nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,memory.used,utilization.gpu,clocks.sm,ecc.errors.uncorrected.volatile.total --format=csv -l 1 > "$root/monitor.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
python -u ../LateBind-Coder-V3/probe_v100.py "$root" | tee "$root/lengths.log"
dest="$root/stability"
opts=(--device cuda --precision fp32 --tokens 1000000 --seed 2702 --batch-tokens 2048 --lr 0.00065 --save-every 250)
mkdir "$dest/backup" "$dest/replay"
# Keep an immutable copy while the original process continues via atomic replaces.
python -u train.py train "${opts[@]}" --out "$dest/full" > "$dest/train.log" 2>&1 &
pid=$!
while kill -0 "$pid" 2>/dev/null && ! test -s "$dest/full/pair.pt"; do sleep 0.2; done
cp "$dest/full/"{pair.pt,settings.json,steps.jsonl} "$dest/backup/"
wait "$pid"
(cd "$dest/backup" && sha256sum pair.pt settings.json steps.jsonl > SHA256SUMS)
cp "$dest/backup/"{pair.pt,settings.json} "$dest/replay/"
(cd "$dest/replay" && sha256sum -c <(head -n 2 ../backup/SHA256SUMS))
python -u train.py train "${opts[@]}" --out "$dest/replay" --resume > "$dest/replay.log" 2>&1
# Keep system readings and recoverable weights even if strict comparison fails.
nvidia-smi -q -d ECC,TEMPERATURE,POWER > "$root/device-end.log"
(cd "$dest/full" && sha256sum *.pt *.json *.jsonl > SHA256SUMS)
python - "$dest" <<'PY' 2>&1 | tee "$dest/verified.log"
import torch, json, sys, pathlib
d = pathlib.Path(sys.argv[1])
torch.set_num_threads(3)
def load(folder):
    return torch.load(d / folder / 'pair.pt', map_location='cpu', weights_only=True)
backup = load('backup')
full, replay = load('full'), load('replay')
assert backup['i'] == 250 and backup['seen'] < 1_000_000 <= full['seen']
print('checkpoint', backup['i'], backup['seen'])
for key in ('i','seen','answers'):
    assert full[key] == replay[key]
    print(key, full[key])
for k in ('late','transformer'):
    assert all(torch.isfinite(p).all() for c in (full, replay) for p in c[k].values())
    for part in ('weight', 'exp_avg', 'exp_avg_sq'):
        def tensors(c):
            if part == 'weight':
                return c[k]
            return {j: v[part] for j, v in c[k+'-opt']['state'].items()}
        a, b = tensors(full), tensors(replay)
        print(k, part, 'max absolute delta', max((a[j]-b[j]).abs().max().item() for j in a))
for key in ('late', 'transformer', 'late-opt', 'transformer-opt'):
    torch.testing.assert_close(full[key], replay[key], rtol=0, atol=0)
    print('exact match', key)
steps = [json.loads(s) for s in (d/'full/steps.jsonl').read_text().splitlines()]
tail = [json.loads(s) for s in (d/'replay/steps.jsonl').read_text().splitlines()]
for a,b in zip(steps[backup['i']:],tail,strict=True):
    for key in ('step','source','seen','answers','late','transformer'):
        assert a[key] == b[key]
print('all replayed steps matched')
print((d/'full/summary.json').read_text())
PY
