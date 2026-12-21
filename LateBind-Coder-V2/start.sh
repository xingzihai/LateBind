#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_WAIT_POLICY=PASSIVE
python prepare.py
sha256sum -c data.sha256
device="${1:-cuda}"
mode="${2:-bench}"
if [[ "$device" != "cpu" && "$device" != "cuda" ]];then echo 'Choose cpu or cuda';exit 1;fi
if [[ "$mode" == "bench" ]];then
  folder="bench-$device-$(date +%Y%m%d-%H%M%S)"
  python -u train.py bench --device "$device" --out "$folder" --batch-tokens 2048 --steps 16
  echo "Calibration only. Results in $folder/summary.json"
  exit 0
fi
if [[ "$mode" != "train" && "$mode" != "resume" ]]; then echo 'Choose bench, train or resume';exit 1;fi
if [[ $# -ne 4 || ! "$3" =~ ^[1-9][0-9]*$ || ! "$4" =~ ^[a-zA-Z0-9_-]+$ ]];then
  echo 'Example: bash start.sh cuda train 1000000 run01';exit 1
fi
folder="$4"
more=()
if [[ "$mode" == "resume" ]];then more+=(--resume);fi
python -u train.py train --device "$device" --out "$folder" --tokens "$3" --batch-tokens 2048 "${more[@]}"
echo "Weights in $folder. To measure held-out performance run: bash score.sh $device $folder"
