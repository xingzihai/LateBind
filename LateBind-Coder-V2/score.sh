#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_WAIT_POLICY=PASSIVE
device=${1:?cpu or cuda}
folder=${2:?trained directory}
export output="$folder/results-$(date +%Y%m%d-%H%M%S)"
python prepare.py
sha256sum -c data.sha256
python -u evaluate.py --weights "$folder" --out "$output" --device "$device" --ablate
python -u extra_tests.py --out "$output"
python -u probe.py --weights "$folder" --out "$output" --device "$device"
python -u speed.py --weights "$folder" --out "$output" --device "$device"
python - "$folder" "$output" <<'PY'
import sys,zipfile
from pathlib import Path
w,d=map(Path,sys.argv[1:])
with zipfile.ZipFile(str(d)+'.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in sorted(d.glob('*.json*'))+[w/'settings.json',w/'summary.json',w/'steps.jsonl']:
        if f.is_file():z.write(f,arcname=f.relative_to(w))
print('Results:',str(d)+'.zip')
PY
