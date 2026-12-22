"""Balanced matching on entire 2x2 blocks. All model inputs are ordinary strings."""
from p3data import CITIES,NOISE,ask,norm
from common import ROOT,RUN,write,digest,key,read,dump
from segmentation import prepare
from collections import Counter
from pathlib import Path
import os,random,itertools,json
DIR=ROOT/'phase4'
REP=DIR/'reports'
OUT=Path(os.getenv('LB4_RUN',ROOT/'runs/phase4')).resolve()
SEEDS=dict(train=48137,dev=48239,confirm=48341)
types=('diff','first','last')
rng=random.Random(41107)
S,M=[rng.sample(s,8) for s in ('陈张宋赵冯吴陆马','明晴瑞月红雪芳亮')]
pools={s:[] for s in SEEDS}
for i,a in enumerate(S):
    for j,b in enumerate(M):
        pools[('train','train','dev','confirm')[(j//2-i//2)%4]].append(a+b)
def relation(a,b):
    assert a!=b
    return 'first' if a[0]==b[0] else 'last' if a[1]==b[1] else 'diff'
def rect(a):
    i,j=S.index(a[0]),M.index(a[1])
    return [S[i^u]+M[j^v] for u,v in ((0,0),(0,1),(1,0),(1,1))]
def reserved(a):
    i,j=S.index(a[0]),M.index(a[1])
    return S[i^4]+M[j^4]
def match(names,k,r,train=False):
    edges={a:[b for b in names if a!=b and relation(a,b)==k and (not train or b!=reserved(a))] for a in names}
    for e in edges.values(): r.shuffle(e)
    owners={}
    def augment(a,used):
        for b in edges[a]:
            if b in used:continue
            used.add(b)
            if b not in owners or augment(owners[b],used):
                owners[b]=a
                return True
        return False
    for a in r.sample(names,len(names)):assert augment(a,set())
    return {a:b for b,a in owners.items()}
def build(split):
    r=random.Random(SEEDS[split])
    tr=split=='train'
    pool=pools[split]
    rows=[]
    for j in range(32 if tr else 16):
        k='diff' if j<16 else 'first' if j<24 else 'last'
        f={z:match(pool,z,r,tr) for z in types}
        for a in pool:rows.append(dict(anchor=a,partners={z:f[z][a] for z in types},kind=k))
    r.shuffle(rows)
    for field,n in [('gap',3),('style',2),('noise',4),('orient',2)]:
        v=[i%n for i in range(len(rows))]
        r.shuffle(v)
        for d,x in zip(rows,v):d[field]=x
    known=pools['train']*(len(rows)//32)
    r.shuffle(known)
    for a,d in zip(known,rows):
        d.update(known=a,cities=r.sample(CITIES,12),perm3=r.sample(range(3),3),perm4=r.sample(range(4),4))
    return rows
def names(d,p):
    a=d['anchor']
    if p in types: return [a,d['partners'][p]]
    if p=='seen': return [d['known'],reserved(d['known'])]
    if p.startswith(('rect','seenrect')):
        return rect(d['known'] if p.startswith('seen') else a)[:int(p[-1])]
    return names(d,'diff')
def story(d,p,m,s,arm=None):
    ns=names(d,p)
    k=len(ns)
    cities=d['cities']
    old=cities[4:4+k] if p!='yesterday' else cities[8:8+k]
    here=cities[:k]
    if p=='length':here=[here[0],here[1]+'市']
    here=here[s:]+here[:s]
    order=[0,1] if k==2 else d['perm'+str(k)]
    if m:order=order[::-1]
    pieces=[]
    for j in order:
        a,b,t=ns[j],old[j],here[j]
        u,v=f'昨天{a}在{b}',f'今天{a}在{t}'
        pieces.append((v+'，'+u if p=='reverse' else u+'，'+v)+'。')
    z=NOISE[(d['noise']+int(p=='neutral'))%4]
    filler={'X':'来读书啦。','Y':'去读书了。'}.get(arm,'喜欢看书。')
    pieces.insert(d['gap'] if k==2 else (d['gap']*(k+1)//3),z+filler)
    return ''.join(pieces),ns,here
def train_rows(data,arm):
    rows=[]
    for i,d in enumerate(data):
        p='diff' if arm=='D' else d['kind']
        for m,s in itertools.product(range(2),repeat=2):
            t,n,y=story(d,p,m,s,arm)
            for typ in range(2):
                pos=typ^s^d['style']
                j=pos^m
                rows.append((t,ask(n[j],typ),y[j],i,m,s,j,n,y))
    return rows
def get(split):
    path=OUT/(split+'.jsonl')
    lock=json.loads((REP/'data.json').read_text())
    assert digest(path)==lock['splits'][split]['sha'] and digest(RUN/'vocab.json')==lock['vocab']
    assert digest(Path(__file__))==lock['source']
    return list(read(path))
def check():
    OUT.mkdir(parents=True,exist_ok=True)
    codec=prepare('char')
    summary=dict(vocab=digest(RUN/'vocab.json'),source=digest(Path(__file__)),S=S,M=M,pools=pools,splits={},arms={})
    seen=set()
    for split,pool in pools.items():
        assert all(set(rect(a))<=set(pool) for a in pool)
        assert set(''.join(pool))==set(S+M)
        items=build(split)
        path=OUT/(split+'.jsonl')
        if path.exists():assert list(read(path))==items
        else:dump(path,items)
        pair={}
        for p in (types if split=='train' else (*types,'seen','rect3','rect4','seenrect3','seenrect4','length','reverse','neutral','yesterday')):
            c=Counter(tuple(names(d,p)) for d in items)
            pair[p]=dict(unique=len(c),max=max(c.values()),repeated=sum(c.values())-len(c))
            for j in range(2):
                assert len(set(Counter(z[j] for z in map(lambda d:names(d,p),items)).values()))==1
            new=set()
            for d in items:
                for m,s in itertools.product(range(2),repeat=2):
                    t,n,y=story(d,p,m,s)
                    assert len(t)==len(codec.encode(t)) and all(t.count(z)==1 for z in y)
                    u=norm(t)
                    assert u not in seen and u not in new
                    new.add(u)
            if p==types[0]:hold=set()
            hold.update(new)
        seen.update(hold)
        summary['splits'][split]=dict(sha=digest(path),n=len(items),seed=SEEDS[split],pairs=pair)
    learned=set()
    for arm in 'DHXY':
        data=build('train')
        rows=train_rows(data,arm)
        assert len(set((norm(t),norm(q)) for t,q,*_ in rows))==8192
        cn=Counter();pos=Counter();ans=Counter();tokens=Counter();style=Counter();gaps=Counter()
        pairs=Counter(tuple(x[7]) for x in rows[::8])
        learned.update(tuple(sorted(k)) for k in pairs)
        for j in range(2):assert set(Counter(x[7][j] for x in rows[::8]).values())=={32}
        for t,q,y,i,m,s,j,n,loc in rows:
            cn[n[j]]+=1
            tokens.update(t+q)
            ans[y]+=1
            pos[t.index(y)]+=1
            style[f'{int(q.startswith("今天"))}/{j^m}']+=1
            gaps[f'{data[i]["gap"]}/{j^m}/{t.index(y)}']+=1
            assert t.count(y)==1 and len(codec.encode(t+q))==len(t+q)==46
        assert set(cn.values())=={256} and set(style.values())=={2048}
        assert all(len(codec.encode(a))==1 for a in tokens)
        if arm=='Y':assert all('去了' not in t for t,*_ in rows)
        summary['arms'][arm]=dict(names=cn,counts=tokens,positions=pos,answers=ans,questions=style,gaps=gaps,
          kinds=Counter(relation(*x[7]) for x in rows[::8]),unique_pairs=len(pairs),pair_repeats=1024-len(pairs),
          max_repeat=max(pairs.values()),min_partners=min(len({b for a,b in pairs if a==u}) for u in pools['train']),
          inputs=409600,labels=16384,rows=key(json.dumps(rows)),mapping={a:codec.encode(a)[0] for a in tokens})
    for u in pools['train']:assert tuple(sorted([u,reserved(u)])) not in learned
    for k in ['positions','answers','names','questions','gaps','inputs','labels','mapping','counts']:
        ds=summary['arms']
        assert ds['D'][k]==ds['H'][k]
        if k not in ('mapping','counts'):assert ds['H'][k]==ds['X'][k]==ds['Y'][k]
    write(REP/'data.json',summary)
    print('locked',[(k,v['kinds'],v['unique_pairs']) for k,v in ds.items()])
if __name__=='__main__':check()
