"""Phase V matched city reassignments. No old run directory is read or written."""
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
DIR=ROOT/'phase5'
REP=DIR/'reports'
OUT=Path(os.environ.get('LB5_RUN',ROOT/'runs/phase5')).resolve()
assert OUT==RUN and OUT.name=='phase5' and OUT.parent.name=='runs' and __debug__
CACHE=Path(os.getenv('LB5_CACHE',OUT/'cache'))
VOC='cea9e1f7bdad96d159d8047f47682f6ba6e84ceec1690266afcd13cf876be425'
SEEDS=dict(train=53171,dev=53279,confirm=53381)
r=random.Random(53107)
S,M=[r.sample(s,8) for s in ('陈张宋赵冯吴陆马','明晴瑞月红雪芳亮')]
POOLS={s:[] for s in SEEDS}
for i,a in enumerate(S):
    for j,b in enumerate(M):POOLS[('train','train','dev','confirm')[(j//2-i//2)%4]].append(a+b)
# Keep Phase IV's generator functions, set only in-process pool and seed constants.
data4.S,data4.M,data4.pools,data4.SEEDS=S,M,POOLS,SEEDS
MAIN=['diff','first','last']
PAN=MAIN+['rect3','rect4','seen','reverse','neutral','mask']
CONFIG=[(s,o) for o in (331,907) for s in (11,23,47)]
def name(a,s,o):return f'V5-H-{a}-{s}-{o}'
NAMES=[name(a,s,o) for a in 'ABC' for s,o in CONFIG]
def info(n):
    assert n in NAMES
    a,s,o=n.split('-')[2:]
    return a,int(s),int(o),128 if a=='A' else 512
def table(path,rows):
    import io
    rows=list(rows)
    f=io.StringIO()
    wr=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
    wr.writeheader();wr.writerows(rows)
    atomic(REP/path,f.getvalue().encode())
def readj(p):return json.loads(p.read_text())
def plan(o,k):
    a=list(range(8192))
    random.Random(331+10000*k).shuffle(a)
    b=[a[i:i+64] for i in range(0,8192,64)]
    if o==907:random.Random(o+10000*k).shuffle(b)
    return b
def probeidx(rows,n=64):
    return sorted(j for typ,num in zip(types,[n//2,n//4,n//4]) for j in [i for i,d in enumerate(rows) if d['kind']==typ][:num])
def codec():
    assert digest(OUT/'vocab.json')==VOC
    return prepare('char')
def get(k):
    p=OUT/(k+'.jsonl')
    assert digest(p)==readj(REP/'data.json')['splits'][k]['sha']
    return list(read(p))
def signature(d,p):
    ns=names(d,p)
    return (tuple(sorted(zip(ns,d['cities'][4:4+len(ns)]))),tuple(sorted(d['cities'][:len(ns)])))
def audit():
    c=codec()
    # Independently rematch each city column within strata.
    d0=data4.build('train')
    groups=defaultdict(list)
    for i,d in enumerate(d0):groups[d['kind'],d['gap'],d['style']].append(i)
    blocks={'P0':d0}
    reject=Counter()
    def equivalent(d):
        return tuple(sorted(names(d,d['kind']))),tuple(sorted(d['cities'][:2]+d['cities'][4:6]))
    taken={equivalent(d) for d in d0}
    assert len(taken)==1024
    for k in range(1,4):
        rng=random.Random(53500+k)
        z=[dict(d,cities=list(d['cities'])) for d in d0]
        for g,ix in groups.items():
            for col in (0,1,4,5):
                edges={}
                for i in ix:
                    used=set(z[i]['cities'][j] for j in (0,1,4,5) if j<col)
                    day=(0,1) if col<2 else (4,5)
                    used.update(b[i]['cities'][j] for b in blocks.values() for j in day)
                    edges[i]=[j for j in ix if d0[j]['cities'][col] not in used]
                    reject['forbidden_row_edges']+=len(ix)-len(edges[i])
                    rng.shuffle(edges[i])
                pick={}
                def assign(i,vis):
                    for j in edges[i]:
                        if j in vis:continue
                        vis.add(j)
                        if j not in pick or assign(pick[j],vis):
                            pick[j]=i
                            return True
                    return False
                for i in rng.sample(ix,len(ix)):assert assign(i,set())
                for j,i in pick.items():z[i]['cities'][col]=d0[j]['cities'][col]
        for d in z:
            a=d['cities']
            cities=a[:2]+a[4:6]
            assert len(set(cities))==4 and equivalent(d) not in taken
            taken.add(equivalent(d))
            filler=rng.sample(sorted(set(CITIES)-set(cities)),8)
            a[2:4],a[6:]=filler[:2],filler[2:]
        blocks['P'+str(k)]=z
    blocks.update({s:data4.build(s) for s in ['dev','confirm']})
    spec=dict(source=digest(Path(__file__)),pool_seed=53107,seeds=SEEDS,city_seed=[53501,53502,53503],vocab=VOC,S=S,M=M,pools=POOLS,splits={},plans={},rejections=reject)
    for pool in POOLS.values():
        assert set(''.join(pool))==set(S+M)
        assert all(set(rect(a))<=set(pool) for a in pool)
    taken,allqa,alltxt=set(),set(),set()
    combos=set();facts=set();known=set()
    for k,data in blocks.items():
        f=OUT/(k+'.jsonl')
        if f.exists():assert list(read(f))==data
        else:dump(f,data)
        train=k.startswith('P')
        ps=['H'] if train else MAIN+['rect3','rect4','seen']
        record=dict(sha=digest(f),clusters=len(data),panels={})
        for p in ps:
            sig=set();pairs=Counter();local=set();qas=set();txt=set();tokens=Counter();pos=Counter();tpl=set()
            for d in data:
                u=d['kind'] if train else p
                ns=names(d,u)
                sig.add(signature(d,u));pairs[tuple(ns)]+=1
                for j,a in enumerate(ns):
                    local.add((a,'old',d['cities'][4+j]))
                    for city in d['cities'][:len(ns)]:
                        local.add((a,'today',city))
                        if train:combos.add((a,d['cities'][4+j],city))
            assert len(sig)==len(data) and not sig&taken,(k,p,len(sig),len(sig&taken))
            taken.update(sig)
            rows=train_rows(data,'H') if train else view(data,p)
            for t,q,y,i,m,s,j,ns,here in rows:
                assert t.count(y)==1 and len(c.encode(t+q))==len(t+q)
                txt.add(norm(t));qas.add((norm(t),norm(q)))
                tokens.update(t+q);pos[t.index(y)]+=1
                tpl.add((data[i]['gap'],int(q.startswith('今天')),t.index(ns[j])<16))
            assert len(txt)==4*len(data) and len(qas)==len(txt)*len(ns)
            assert not txt&alltxt and not qas&allqa
            alltxt.update(txt);allqa.update(qas)
            mapping={a:c.encode(a)[0] for a in tokens}
            if train:
                facts.update(local)
                assert Counter(d['kind'] for d in data)==dict(diff=512,first=256,last=256)
                assert all(set(Counter(a[u] for a in pairs.elements()).values())=={32} for u in [0,1])
                assert all(reserved(a)!=b for a,b in pairs)
                margins=Counter((d['kind'],d['style'],d['gap'],j,d['cities'][j]) for d in data for j in [0,1,4,5])
                checks=tokens,pos,pairs,margins
                if k=='P0':
                    ref=checks;spec.update(mapping=mapping,positions=pos,probe64=probeidx(data),probe32=probeidx(data,32))
                else:assert ref==checks
            else:assert set(mapping)<=set(spec['mapping'])
            record['panels'][p]=dict(names=len(set(itertools.chain(*pairs))),ordered=len(pairs),unordered=len({tuple(sorted(a)) for a in pairs}),mother=len(sig),facts=len(local),texts=len(txt),questions=len(qas),templates=len(tpl),chars=len(mapping))
        if train:record.update(cumulative_facts=len(facts),cumulative_events=len(combos))
        else:
            for p in ['reverse','mask','neutral']:
                for t,q,*_ in view(data,p):
                    assert len(c.encode(t+q))==46
            assert record['panels']['last']['unordered']==8 and record['panels']['rect4']['unordered']==4
        spec['splits'][k]=record
    for j in range(4):
        x,y=plan(331,j),plan(907,j)
        assert x!=y and sorted(x)==sorted(y) and sorted(sum(x,[]))==list(range(8192))
        for o,b in [(331,x),(907,y)]:spec['plans'][f'{o}-{j}']=key(json.dumps(b))
    spec.update(mask_only=sorted(set('某人')-set(spec['mapping'])),duplicate_mothers=0,duplicate_texts=0,duplicate_qa=0)
    spec['lr']={t:{i:lr_at(i,t,.0008) for i in {1,round(t*.03),128,129,256,384,512} if i<=t} for t in [128,512]}
    write(REP/'data.json',spec)
    print(spec['lr'],reject,flush=True)
if __name__=='__main__':audit()
