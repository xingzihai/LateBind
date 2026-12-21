#!/usr/bin/env bash
# Run explicitly on an existing machine. No cloud API or access keys.
set -euo pipefail
cd "$(dirname "$0")"
action="${1:-bench}"
case "$action" in
  bench|train|resume|score) ;;
  *) echo 'Choose bench, train, resume, or score.'; exit 2 ;;
esac
python - <<'PY'
import torch,sys,shutil
if not torch.cuda.is_available():
    raise SystemExit('CUDA unavailable. Select a GPU PyTorch environment.')
print('GPU',torch.cuda.get_device_name(0),'PyTorch',torch.__version__, 'CUDA', torch.version.cuda)
print('BF16',torch.cuda.is_bf16_supported(), 'Python',sys.version.split()[0])
if shutil.disk_usage('.').free<1024**3:raise SystemExit('Free up 1 GiB on the data disk first.')
PY
if [[ "$action" == "bench" ]]; then
    bash start.sh cuda
    exit
fi
run=gpu50m
if [[ "$action" != "score" ]]; then
    bash start.sh cuda "$action" 50000000 "$run"
fi
bash score.sh cuda "$run"
echo "Back up $run and the results ZIP. This script does not stop the instance."
