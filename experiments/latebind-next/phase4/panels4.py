"""Deterministic views of the Phase IV clusters. Never exposed to the network as metadata."""
from data4 import *
MAIN=['diff','first','last']
FULL=MAIN+['seen','reverse','length','rect3','rect4','seenrect3','seenrect4','neutral','yesterday','mask','shuffle']
# Cross predicate, time words, order within clauses and position. A move is not residence.
VERBS={'在':'在','居':'在','住在':'在','去':'去','赴':'去','去了':'去','前往':'去'}
def grids():
    for verb,when,order,gap in itertools.product(VERBS,range(2),range(2),(0,2)):
        yield f'v-{verb}-{when}-{order}-{gap}-plain'
    for verb,gap in itertools.product(VERBS,(0,2)):
        yield f'v-{verb}-0-0-{gap}-aligned'
    for verb in ['去','去了','住在','在']:
        yield f'v-{verb}-0-0-2-both'
    for verb in ['去','去了','前往']:
        yield f'v-{verb}-0-0-2-ask'
GRID=list(grids())
def predicate(d,p,m,s):
    _,v,t,o,g,suffix=p.split('-')
    ns=names(d,'diff')
    cities=d['cities']
    here=[cities[s],cities[1-s]]
    old=cities[4:6]
    yesterday,today=('昨日','今日') if t=='1' else ('昨天','今天')
    def clause(time,name,verb,place):
        who=time+name if o=='0' else name+time
        return who+verb+place
    parts=[]
    for j in [m,1-m]:
        a=clause(yesterday,ns[j],v if suffix=='both' else '在',old[j])
        extra='，' if suffix=='aligned' and len(v)==1 else ''
        b=clause(today,ns[j],extra+v,here[j])
        parts.append(a+'，'+b+'。')
    parts.insert(int(g),NOISE[d['noise']]+'喜欢看书。')
    q='到' if suffix=='ask' else VERBS[v]
    return ''.join(parts),ns,here,q
def size(p):
    return int(p[-1]) if 'rect' in p else 2
def view(data,p):
    k=size(p)
    isgrid=p in GRID
    for i,d in enumerate(data[:32] if isgrid else data):
        for m,s in itertools.product(range(2),repeat=2):
            if isgrid:
                t,n,y,qv=predicate(d,p,m,s)
            else:
                t,n,y=story(d,p,m,s)
                qv='在'
            for j in range(k):
                person='某人' if p=='mask' else n[1-j] if p=='shuffle' else n[j]
                q=f'{person}今天{qv}哪？'
                yield t,q,y[j],i,m,s,j,n,y
def panels(name):
    if 'tiny' in name:return []
    if name.startswith(('multi','attention')):return MAIN+['rect3','rect4']
    if name.split('-')[2] in ['X','Y'] or name.endswith('gate'):return MAIN+GRID
    if name.endswith('query'):return FULL
    return FULL+(GRID if name.endswith('331') else [])
def audit():
    c=prepare('char')
    stats={}
    for split in ('dev','confirm'):
        data=get(split)
        for p in FULL+GRID:
            chars=set();position=Counter();length=Counter()
            for t,q,y,i,m,s,j,n,loc in view(data,p):
                chars.update(t+q)
                assert t.count(y)==1 and len(q)==7 and len(t)<250
                position[t.index(y)]+=1
                length[len(t)]+=1
            assert all(len(c.encode(a))==1 for a in chars),[a for a in chars if len(c.encode(a))>1]
            if split=='dev':
                maps=json.loads((REP/'data.json').read_text())['arms']
                stats[p]=dict(length=length,start=position,missing={k:''.join(sorted(chars-set(r['mapping']))) for k,r in maps.items()})
    for g in (0,2):
        assert len(set(str(stats[f'v-{v}-0-0-{g}-aligned']['start']) for v in VERBS))==1
    write(REP/'panels.json',stats)
if __name__=='__main__':audit()
