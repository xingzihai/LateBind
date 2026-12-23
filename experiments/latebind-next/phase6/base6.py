"""Phase VI matched city reassignments. No old run directory is read or written."""
import os, json, itertools, random, hashlib, csv
from collections import Counter,defaultdict
from pathlib import Path
from common import ROOT,RUN,digest,read,dump,write,key,atomic
from segmentation import prepare
from p3data import norm,ask,CITIES,NOISE
import data4
from data4 import names,train_rows,story,rect,reserved,relation,types
from panels4 import view,size
from pilot import lr_at
DIR=ROOT/'phase6'
REP=DIR/'reports'
OUT=Path(os.environ.get('LB6_RUN',ROOT/'runs/phase6')).resolve()
assert OUT==RUN and OUT.name=='phase6' and OUT.parent.name=='runs' and __debug__
CACHE=Path(os.getenv('LB6_CACHE',OUT/'cache'))
VOC='cea9e1f7bdad96d159d8047f47682f6ba6e84ceec1690266afcd13cf876be425'

import sys,time,numpy as np
def pool(p,c=1):
    r=random.Random(6100+p)
    S,M=[r.sample(a,8) for a in [('王李周徐孙胡朱何','文伟杰强云峰华婷'),('高许郭杨曹唐刘罗','宇辉光勇丽欣娜鹏')][p-1]]
    data4.S,data4.M=S,M
    data4.SEEDS=dict(train=6200+c,dev=6501+p,confirm=6601+p)
    data4.pools={k:[] for k in data4.SEEDS}
    for i,a in enumerate(S):
        for j,b in enumerate(M):data4.pools[('train','train','dev','confirm')[(j//2-i//2)%4]].append(a+b)
    return S,M
def table(path,rows):
    import io
    rows=list(rows)
    f=io.StringIO()
    wr=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
    wr.writeheader();wr.writerows(rows)
    atomic(REP/path,f.getvalue().encode())
def readj(p):return json.loads(p.read_text())
def probeidx(rows,n=64):
    return sorted(j for typ,num in zip(types,[n//2,n//4,n//4]) for j in [i for i,d in enumerate(rows) if d['kind']==typ][:num])
def codec():
    assert digest(OUT/'vocab.json')==VOC
    return prepare('char')

def plan(g,o,k):
    a=list(range(8192))
    random.Random(6300+g+10000*k).shuffle(a)
    b=[a[i:i+64] for i in range(0,8192,64)]
    if o==2:random.Random(6402+10000*k).shuffle(b)
    return b
def grid():
    return list(itertools.product((1,2),(1,2),(1,2),(61,73),(1,2)))
def unit(g,c,p,s,o):return f'G{g}C{c}P{p}I{s}O{o}'
def factors(u):return tuple(map(int,[u[1],u[3],u[5],u[7:9],u[10]]))
def dataset(p,c,h):
    pool(p,c)
    name=f'p{p}c{c}{h}' if h.startswith('P') else f'p{p}{h}'
    path=OUT/(name+'.jsonl')
    assert readj(REP/'data.json')['sha'][name]==digest(path)
    return list(read(path))
