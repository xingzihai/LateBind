"""Can the answer follow the queried person, with the entire context fixed?"""
from shortcuts import *
from address import params,job,prepare,inputs,objective,extract
from design import pool
from scenes import NAMES
from common import dump,digest,write
from decode import load
from panel import BASE
from rules import interpret,related,last
from evaluate import nearest
import sys,itertools,json

def story():
    # Paired variants swap today's two destinations.
    for p in range(2):
        names=pool(NAMES[p])
        for n in range(128):
            rng=random.Random(99701+n+p*128)
            u,v,a,b,c,d=rng.sample(names,6)
            gap=n%32
            delay='。'
            # For the binding panel use grammatical noise, leaving exact phase sweeps separate.
            if gap:
                delay='。'+['天空放晴。','一阵清风吹过。','路边看得到老车站。','田野里开着许多小花。'][gap%4]*(1+gap//8)
            for side in (0,1):
                x,y=(a,b) if not side else (b,a)
                facts=[f'昨天{u}在{c}，今天{u}在{x}',f'昨天{v}在{d}，今天{v}在{y}']
                if n//32%2: facts.reverse()
                text=delay.join(facts)+'。'
                for person,target in [(u,x),(v,y)]:
                    yield [p,n,side,text,person+'今天在哪？',target]

def oracle(t,q):
    return re.search('今天'+q[:2]+'在(..)',t)[1]

def calc(rows,out):
    d={}
    for label,p in [('F',0),('N',1),('all',None)]:
        b=[(r,z) for r,z in zip(rows,out,strict=True) if p is None or r[0]==p]
        ok=[r[-1]==z for r,z in b]
        assert len(b)%4==0
        n=len(ok)//4
        d[label]=dict(questions=len(ok),em=sum(ok)/len(ok),
            same_story_both=sum(all(ok[i:i+2]) for i in range(0,len(ok),2))/(2*n),
            changed_query_changed_output=sum(b[i][1]!=b[i+1][1] for i in range(0,len(b),2))/(2*n),
            swapped_both=sum(ok[i] and ok[i+2] for j in range(0,len(ok),4) for i in (j,j+1))/(2*n),
            all_four=sum(all(ok[i:i+4]) for i in range(0,len(ok),4))/n)
    return d

def run(m,s):
    path=params(m,s)
    w=load(path)
    c=prepare('char')
    rows=list(story())
    out=[]
    for off in range(0,len(rows),32):
        batch=[(t,q) for p,n,side,t,q,y in rows[off:off+32]]
        pred=objective(w,m,inputs(c,batch))
        out.extend(extract(t,i,j) for (t,q),(i,j) in zip(batch,pred))
    report=calc(rows,out)
    write(OUT/f'{m}-{s}.binding',report)
    print(m,s,report['all'],flush=True)

def record():
    rows=list(story())
    for i in range(0,len(rows),4):
        a,b,c,d=rows[i:i+4]
        assert (a[5]==d[5] and b[5]==c[5] and a[5]!=b[5] and a[3]==b[3] and sorted(a[3])==sorted(c[3]) and a[4]==c[4])
    file=OUT/'binding.jsonl'
    dump(file,rows)
    table=fit(train())
    methods=dict(grammar=oracle,last=last,related=related,match=nearest,
                 position=lambda t,q:predict(table,'position',t,q))
    data={m:calc(rows,[fn(t,q) for p,n,side,t,q,y in rows]) for m,fn in methods.items()}
    assert data['grammar']['all']['all_four']==1
    for m,s,_,_ in BASE:
        f=OUT/f'{m}-{s}.binding'
        if f.exists(): data[f.stem]=json.loads(f.read_text())
    write(REPORT/'binding.json',dict(sha256=digest(file),results=data))

if __name__=='__main__':
    if len(sys.argv)>1: run(sys.argv[1],int(sys.argv[2]))
    else: record()
