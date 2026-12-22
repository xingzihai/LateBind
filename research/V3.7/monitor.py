"""Monitor completed, verified run boundaries from the GPU working directory."""
from common import *
import time,sys
while time.time()<int(sys.argv[1]):
    for p in P('runs').glob('*/summary.json'):
        if not (P('observed')/p.parent.name).exists():
            P('observed').mkdir(exist_ok=True)
            (P('observed')/p.parent.name).touch()
            print(p.parent.name,read(p)['seconds'],flush=True)
            sys.exit(0)
    if P('dev.done').exists():sys.exit(0)
    if P('queue.jsonl').exists():
        ev=list(rows('queue.jsonl'))[-1]
        if ev.get('rc',0)!=0 or (time.time()-ev['time']>180 and len(list(P('runs').glob('*/summary.json')))<9):
            sys.exit('check queue')
    time.sleep(60)
