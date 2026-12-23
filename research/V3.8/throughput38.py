"""Recompute correct throughput from raw wall times and isolated test outcomes."""
from pathlib import Path as P
import sys,csv,math,hashlib,json
sys.path.insert(0,str(P(__file__).resolve().parent))
from judge38 import *

def run(folder):
    cmd=isolated()
    req=questions('novel34')
    summary=[]
    for path in sorted(folder.glob('bench-*.json')):
        obj=read(path)
        assert obj['suite']==sha(V.parent/'V3.5/received/M/novel34.jsonl')
        for size,rec in obj['mixed'].items():
            ids=rec['order']
            assert hashlib.sha256(json.dumps(ids).encode()).hexdigest()==rec['order_hash']
            seq=assess(cmd,[req[i] for i in ids],rec['answers'])
            write(folder/(path.stem+'-'+size+'.jsonl'),seq)
            seq.sort(key=lambda r:r['finish'])
            n=len(seq)
            assert n==int(size)
            elapsed=rec['seconds']
            drain=1-seq[math.ceil(.99*n)-1]['finish']/elapsed
            for name,items,duration in [('all',seq,elapsed),('middle',seq[n//4:3*n//4],
                        seq[3*n//4-1]['finish']-seq[n//4-1]['finish'])]:
                correct=sum(r['ok'] for r in items)
                latency=sorted(1000*(r['finish']-r['arrival']) for r in items)
                summary.append(dict(arm=obj['arm'],device=obj['device'],size=size,window=name,n=len(items),
                    passed=correct,seconds=duration,correct_per_second=correct/duration,
                    drain_full=drain,max_tokens=max(len(r['tokens']) for r in items),
                    **{f'p{q}_ms':latency[math.ceil(q*len(items)/100)-1] for q in [50,95,99,100]}))
    with (folder/'traffic.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(summary)
if __name__=='__main__':run(P(sys.argv[1]))
