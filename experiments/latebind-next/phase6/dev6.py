"""Decision and development diagnostics before confirmation."""
from train6 import *
def rows(path):
    with path.open() as f:return list(csv.DictReader(f))
def fac(n):
    u,a=n.split('-')
    g,c,p,s,o=factors(u)
    return dict(model=n,arm=a,g=g,corpus=c,pool=p,init=s,order=o)
def avg(v):return float(np.mean(list(v)))
def names_done():
    return sorted(d.parent.name for d in OUT.glob('G*/done.json') if d.parent.name.split('-')[1].startswith(('R','Q')))
def cohort(ns,full=False):
    units=[unit(*f) for f in grid()]
    arms=('R0','R100','R50','R25','R75','Q1','Q2')
    cells={a:{n.split('-')[0] for n in ns if n.endswith('-'+a)} for a in arms}
    assert ns and len(set(ns))==len(ns) and set(ns)=={u+'-'+a for a in arms for u in cells[a]}
    for a,x in cells.items():
        assert len(x)%8==0 and x==set(units[:len(x)])
        if full:assert len(x)==(8 if a.startswith('Q') else 32),a
    assert cells['R0']==cells['R100']>=cells['R50']>=cells['R25']==cells['R75']
    assert cells['Q1']==cells['Q2']<=set(units[:8]) and cells['R0']
    return cells
def ready(ns,full=False):
    cells=cohort(ns,full)
    lock=digest(REP/'lock.json')
    initial={s:ids(state(s)) for s in (61,73)}
    for u in sorted(cells['R0']):
        h={}
        for a in ['P']+[a for a,x in cells.items() if u in x]:
            n=u+'-'+a
            t=readj(OUT/n/'done.json')
            h[a]=readj(OUT/n/'curve.json')
            assert t['name']==n and t['lock']==lock and t['initial']==initial[factors(u)[3]],n
            assert len(h[a])==t['end']==(128 if a=='P' else 512),n
            if a.startswith('R'):
                assert all({k:v for k,v in x.items() if k not in ('seconds','peak_kib')}==
                           {k:v for k,v in y.items() if k not in ('seconds','peak_kib')}
                           for x,y in zip(h['P'],h[a][:128])),n
            if a.startswith('Q'):
                assert all(x['batch']==y['batch'] and y['extra_positions']==576 and y['second']
                           for x,y in zip(h['R0'],h[a])),n
        for k in ['batch','state']:assert h['R0'][128][k]!=h['R100'][128][k],u
        if 'Q1' in h:assert all(x['second']!=y['second'] for x,y in zip(h['Q1'],h['Q2'])),u
def check_inputs(ns):
    # Replay the registered rows and ordering, once per shared input, without gradient steps.
    from query6 import second
    for c,p in itertools.product((1,2),repeat=2):
        sub=[n for n in ns if factors(n.split('-')[0])[1:3]==(c,p)]
        hist={n:readj(OUT/n/'curve.json') for n in sub}
        for k in range(4):
            groups=defaultdict(list)
            for n in sub:
                u,a=n.split('-')
                groups[int(a[1:]) if k and a.startswith('R') else 0].append(n)
            for rate,names in groups.items():
                b,y,_=make_batch(names[0].split('-')[0],k,rate)
                for n in names:
                    u,a=n.split('-')
                    g,_,_,_,o=factors(u)
                    for i,idx in enumerate(plan(g,o,k),128*k):
                        x,t=batch(b,y,idx)
                        assert hashbatch((*x,t))==hist[n][i]['batch'],(n,i+1)
                        if a.startswith('Q'):assert hashbatch([second(x,a)])==hist[n][i]['second'],(n,i+1)
def flatten(d,prefix=''):
    for k,v in d.items():
        if k in ('s','sample'):continue
        if isinstance(v,dict):yield from flatten(v,prefix+k+'_')
        else:yield prefix+k,v
def dev(ns):
    stats=[];geo=[];tr=[];timing=[];first=[]
    for n in ns:
        u,a=n.split('-')
        hit=[]
        for i in (128,256,384,512):
            z=u+'-P' if a.startswith('R') and i==128 else n
            ev=readj(OUT/z/f'dev{i}.json')
            for p,r in ev.items():
                stats.append(dict(**fac(n),step=i,panel=p,**r))
            hit.append(ev['rect4']['all']/512>=.9)
            if not a.startswith('Q'):
                g=readj(OUT/z/f'geo{i}.json')
                geo.append(dict(**fac(n),step=i,rect4=ev['rect4']['all'],**dict(flatten(g))))
        first.append(dict(**fac(n),first_sustained=next((128*(i+1) for i in range(4) if all(hit[i:])),0)))
        hist=readj(OUT/n/'curve.json')
        assert all(r['step']==j and r['positions']==3200 and r['labels']==128 and r['lr']==lr_at(j,512,.0008) for j,r in enumerate(hist,1))
        assert len(hist)==512
        fit=ev['fit']['em']
        t=readj(OUT/n/'done.json')
        extra=sum(r.get('extra_positions',0) for r in hist)
        timing.append(dict(**fac(n),fit=fit,fit_n=512,seconds=t['seconds'],rss_kib=t['rss'],
          extra_positions=extra,total_positions=1638400+extra,total_positions_per_second=(1638400+extra)/t['seconds'],
          positions_per_second=1638400/t['seconds'],incremental_seconds=sum(r['seconds'] for r in hist[0 if a.startswith('Q') else 128:])))
        for j in range(0,512,16):
            block=hist[j:j+16]
            tr.append(dict(model=n,through=j+16,loss=avg(r['loss'] for r in block),gradient=avg(r['gn'] for r in block),lr_end=block[-1]['lr'],seconds=sum(r['seconds'] for r in block)))
    for f,d in [('dev',stats),('geometry',geo),('timing',timing),('sustained',first),('curve',tr)]:table('closure-'+f+'.csv',d)
    r0=[r for r in stats if r['arm']=='R0' and r['step']==512]
    fit=[avg(r['em']/r['questions'] for r in r0 if r['pool']==p and r['panel']=='fit') for p in [1,2]]
    four=[r for r in r0 if r['panel']=='rect4']
    perf=avg(r['all']/512 for r in four)
    order=[avg(r['all']/512 for r in four if r['order']==o) for o in [1,2]]
    bad=sum(512-r['all'] for r in four)
    wrong=sum(r['fail_rank'] for r in four)
    triggered=min(fit)>=.95 and (perf<.9 or min(order)<.8) and bad>0 and 2*wrong>=bad
    low=[r['model'] for r in timing if r['fit']<.8*512]
    gate=dict(pools_fit=fit,rect4=perf,orders=order,failed=bad,rank_failed=wrong,triggered=triggered,underfit=low)
    write(REP/'gate.json',gate)
    print(gate,flush=True)
    return gate
def trajectories():
    out=[]
    data=rows(REP/'closure-dev.csv')
    active=any(r['arm']=='Q1' for r in data)
    for a in ('R0','R100','R50','R25','R75','Q0','Q1','Q2'):
        for i in (128,256,384,512):
            sub=[r for r in data if int(r['step'])==i and (r['arm']==a or
                 (active and a=='Q0' and r['arm']=='R0' and r['g']==r['corpus']=='1'))]
            if not sub:continue
            rec=dict(arm=a,step=i)
            for p in ('fit','last','rect4','reverse'):
                sel=[r for r in sub if r['panel']==p]
                for top,bot in [('em','questions'),('all','groups'),('rank','docs'),('lost','rank')]:
                    den=sum(int(r[bot]) for r in sel)
                    rec[p+'_'+top]=100*sum(int(r[top]) for r in sel)/den if den else ''
            out.append(rec)
    table('closure-trajectory.csv',out)
def diagnostic(gate):
    if gate['underfit']:
        ref=min(gate['underfit'],key=lambda n:(grid().index(factors(n.split('-')[0])),n))
        u=ref.split('-')[0]
        pipeline(u,['tiny'])
        write(REP/'diagnosis.json',dict(reference=ref,**readj(OUT/(u+'-tiny')/'dev128.json')))
if __name__=='__main__':
    ns=names_done()
    ready(ns)
    gate=dev(ns)
    trajectories()
    if 'diagnose' in sys.argv:diagnostic(gate)
