set -eu
exec 8>lock
flock -n 8
for s in 2712 2713;do
 mkdir perf$s
 arms='R S base transformer late'
 if [ "$s" = 2713 ]; then arms='base late R transformer S';fi
 for k in $arms;do
 test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
 timeout 350 .venv/bin/python -Bu extra_perf.py "$k" "$s"
 echo "$s $k"
 done
done
