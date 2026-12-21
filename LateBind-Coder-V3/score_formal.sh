#!/usr/bin/env bash
# Run from repository root on the isolated grader host, outside the GPU job.
set -euo pipefail
D=${1:?run directory}
V=LateBind-Coder-V3
grader=(/usr/bin/python3.12 -I -S -c 'import sys;sys.path.insert(0,"LateBind-Coder-V3");import grade;grade.main()')
"${grader[@]}" --out "$D/v30-tests" "$D"/{control,candidate}-{dev,regression}/*.jsonl
"${grader[@]}" --extra "$D/probes.jsonl" --traffic "$D/compare-speed" --out "$D/v31-tests" \
    "$D"/span-{dev,regression}/*.jsonl "$D"/{candidate,span}-names/*.jsonl
"${grader[@]}" --out "$D/off-tests" "$D"/{candidate,span}-off/*.jsonl
/usr/bin/python3.12 -I -S "$V/formal_report.py" "$D"
