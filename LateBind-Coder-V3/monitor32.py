"""Reduce sampled board telemetry. Keep checkpoint pauses. Exclude the evaluation jobs."""
import csv
from collections import defaultdict
from datetime import datetime,timezone
import json
from pathlib import Path
from statistics import median,mean
import sys


def measure(d):
    # run32 prints the start of training and the instant training returns to the shell.
    lines=[s for s in (d/'long-main.log').read_text().splitlines() if s.startswith('20') and 'T' in s]
    start,end=map(datetime.fromisoformat,lines[1:3])
    samples=defaultdict(list)
    for row in list(csv.reader((d/'long-gpu.csv').open()))[1:]:
        ts=datetime.strptime(row[0],'%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=timezone.utc)
        if start<=ts<=end and int(row[3].split()[0])>=1000:
            for key,v in zip(['C','W','MiB','busy','MHz','ecc_uncorrectable'],row[1:],strict=True):
                samples[key].append(float(v.split()[0]))
    stats={k:dict(n=len(v),maximum=max(v),median=median(v),mean=mean(v)) for k,v in samples.items()}
    stats['wall_seconds']=(end-start).total_seconds()
    (d/'telemetry.json').write_text(json.dumps(stats,indent=2))
    return stats


if __name__=='__main__':
    print(measure(Path(sys.argv[1])))
