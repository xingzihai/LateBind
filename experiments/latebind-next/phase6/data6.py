"""Row-aligned H, nested Hamilton quotas, two independent seed axes."""
from step6 import *
def layer(d):return d['kind']+str(d['style'])+str(d['gap'])
def mix(D,c):
    groups=defaultdict(list)
    for j,d in enumerate(D):groups[layer(d)].append(j)
    rng=random.Random(6800+c)
    for x in groups.values():rng.shuffle(x)
    out={}
    for k in [1,2,3]:
        prev=set()
        for rate in [0,25,50,75,100]:
            quotas={a:len(v)*rate//100 for a,v in groups.items()}
            for a in sorted(groups,key=lambda a:(-len(groups[a])*rate%100 if len(groups[a])*rate%100 else 101,a))[:1024*rate//100-sum(quotas.values())]:quotas[a]+=1
            use=set()
            for a,v in groups.items():
                off=(k-1)*len(v)//3
                use.update((v[off:]+v[:off])[:quotas[a]])
            assert len(use)==1024*rate//100 and prev<=use
            out[k,rate]=use
            prev=use
    return out
def matching(c,retry=0):
    assert retry<32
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
        rng=random.Random(6200+c+10000*k+100000*retry)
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
            assert len(set(cities))==4
            if equivalent(d) in taken:return matching(c,retry+1)
            taken.add(equivalent(d))
            filler=rng.sample(sorted(set(CITIES)-set(cities)),8)
            a[2:4],a[6:]=filler[:2],filler[2:]
        blocks['P'+str(k)]=z

    return list(blocks.values()),retry
def make():
    C=codec()
    meta=dict(vocab=VOC,sha={},pools={},plans={},mix={},history_overlap=0)
    audit=[]
    def put(n,rows):
        path=OUT/(n+'.jsonl')
        if path.exists():assert rows==list(read(path))
        else:dump(path,rows)
        meta['sha'][n]=digest(path)
    taken=set('陈张宋赵冯吴陆马明晴瑞月红雪芳亮'+''.join(CITIES+NOISE)+'昨天在今喜欢看书哪')
    for p in (1,2):
        S,M=pool(p)
        assert len(set(S+M))==16 and not taken.intersection(S+M)
        taken.update(S+M)
        assert all(len(C.encode(x))==1 for x in S+M)
        meta['pools'][p]=dict(S=S,M=M,split=data4.pools)
        assert len(set(sum(data4.pools.values(),[])))==64
        union=set();trainchars=set();sign=set()
        def checksplit(D,which,train):
            text=set()
            for panel in (['H'] if train else ['rect4','last','reverse','diff','first']):
                samples=train_rows(D,'H') if train else list(view(D,panel))
                for t,q,y,i,m,s,j,ns,here in samples:
                    assert t.count(y)==1 and ns[j] in q and len(t+q)==len(C.encode(t+q))
                    if train:trainchars.update(t+q)
                    else:assert set(t+q)<=trainchars
                    text.add(norm(t))
                if panel=='reverse':continue
                for d in D:
                    ns=names(d,d['kind'] if train else panel)
                    a=tuple(sorted(ns)),tuple(sorted(d['cities'][:len(ns)]+d['cities'][4:4+len(ns)]))
                    assert a not in sign,(which,panel,a)
                    sign.add(a)
            assert not text&union and len(text)==len(D)*4*(1 if train else 5)
            union.update(text)
            put(which,D)
        for c in (1,2):
            pool(p,c)
            B,retry=matching(c)
            meta.setdefault("city_retries",{})[f"{p}{c}"]=retry
            root=f'p{p}c{c}'
            for k,D in enumerate(B):
                checksplit(D,root+f'P{k}',True)
                b,y,rows=validate(C,D)
                m=Counter((layer(d),j,d['cities'][j]) for d in D for j in [0,1,4,5])
                if not k:base=m,y,np.unique(b[0])
                assert base[0]==m and np.array_equal(base[1],y) and np.array_equal(base[2],np.unique(b[0]))
            select=mix(B[0],c)
            for rate in [0,25,50,75,100]:
                count=Counter(range(1024))
                for k in range(4):
                    ix=select.get((k,rate),set())
                    if k:count.update(set(range(1024))-ix)
                    D=[B[k if j in ix else 0][j] for j in range(1024)]
                    rows=train_rows(D,'H')
                    assert Counter(d['kind'] for d in D)==dict(diff=512,first=256,last=256)
                    nm=Counter(r[7][r[6]] for r in rows)
                    assert len(nm)==32 and set(nm.values())=={256}
                    meta['mix'][f'{root}R{rate}K{k}']=key(json.dumps(rows,ensure_ascii=False))
                    rec=dict(pool=p,corpus=c,rate=rate,stage=k,new=len(ix))
                    for a,x in dict(layer=Counter(layer(d) for d in D),replaced=Counter(layer(D[j]) for j in ix),names=nm,today=Counter(r[2] for r in rows),yesterday=Counter(d['cities'][j] for d in D for j in [4,5]),position=Counter(r[0].index(r[2]) for r in rows),P0_exposures=Counter(count.values())).items():
                        rec[a]=json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'))
                    audit.append(rec)
            print(root,len(sign),flush=True)
        for split in ('dev','confirm'):
            D=data4.build(split)
            used=set(sign)
            rng=random.Random(data4.SEEDS[split])
            repairs=0
            for d in D:
                while True:
                    items=[]
                    for panel in ['last','first','diff','rect4']:
                        ns=names(d,panel)
                        items.append((tuple(sorted(ns)),tuple(sorted(d['cities'][:len(ns)]+d['cities'][4:4+len(ns)]))))
                    if not used.intersection(items):break
                    repairs+=1
                    d['cities']=rng.sample(CITIES,12)
                used.update(items)
            meta.setdefault('eval_repairs',{})[str(p)+split]=repairs
            checksplit(D,f'p{p}{split}',False)
    for g in [1,2]:
        for k in range(4):
            x,y=plan(g,1,k),plan(g,2,k)
            assert x!=y and sorted(x)==sorted(y) and sorted(sum(x,[]))==list(range(8192))
            for o,b in enumerate([x,y],1):meta['plans'][f'{g}{o}{k}']=key(json.dumps(b))
    write(REP/'data.json',meta)
    table('margins.csv',audit)
if __name__=='__main__':make()
