"""Privileged and text-only controls. Scoring never routes their outputs into a model."""
from panels4 import *
import re,csv
from collections import defaultdict
import numpy as np
from common import atomic
from io import BytesIO
METHODS=['first_char','last_char','first_person','position13','local','truth']
def answer(t,q):
    candidates=[]
    for piece in re.split('。',t):
        # Match authored direct-name clauses, both temporal orders.
        for name,place in re.findall('今天(..)在([^，。]+)',piece):
            candidates.append((name,place))
    def match(sl):
        return next((place for name,place in candidates if name[sl]==q[:2][sl]),'')
    return [match(0),match(1),candidates[0][1],t[13:15],match(slice(None))]
def solve(split):
    dest=OUT/'rules'/split
    dest.mkdir(exist_ok=True,parents=True)
    data=get(split)
    stats=[]
    for p in FULL:
        pred=[];gold=[]
        for t,q,y,*_ in view(data,p):
            pred.append(answer(t,q)+[y])
            gold.append(y)
        a=np.array(pred).reshape(len(data),2,2,size(p),-1)
        b=np.array(gold).reshape(len(data),2,2,size(p))
        hits=a==b[...,None]
        if p not in ['mask','shuffle']:assert hits[...,-2].all()
        for i,method in enumerate(METHODS):
            ok=hits[...,i]
            stats.append([p,method,ok.sum(),ok.size,ok.all(-1).sum(),ok.all(-1).size,ok.all((2,3)).sum(),len(ok)*2])
        buf=BytesIO()
        np.savez_compressed(buf,answers=a,reference=b)
        atomic(dest/(p+'.npz'),buf.getvalue())
    with (REP/(split+'-rules.csv')).open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('panel method em n doc docs all groups'.split())
        w.writerows(stats)
if __name__=='__main__':
    import sys
    solve(sys.argv[1])
