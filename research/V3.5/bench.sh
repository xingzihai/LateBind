set -eu
exec 8>lock
flock 8
test ! -f HALT
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
mkdir perf
for arm in late transformer base S R;do
 test "$(date +%s)" -lt 1797910103 || break
 if ! timeout 600 .venv/bin/python -Bu perf.py "$arm";then echo "failed $arm";fi
done
