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
def ready(ns):
    units={n.split('-')[0] for n in ns}
    assert len(units)%8==0 and units=={unit(*f) for f in grid()[:len(units)]}
    for u in units:
        assert all(u+'-'+a in ns for a in ('R0','R100'))
        q,r=(readj(OUT/(u+'-'+a)/'curve.json') for a in ('R0','R100'))
        assert q[:128]==r[:128] and q[128]['batch']!=r[128]['batch']
        assert q[128]['state']!=r[128]['state']
        assert len(q)==len(r)==512
    assert {n[:-2] for n in ns if n.endswith('25')}=={n[:-2] for n in ns if n.endswith('75')}
    for a in ('R25','R50','Q1','Q2'):
        subset={n.split('-')[0] for n in ns if n.endswith(a)}
        assert len(subset)%8==0 and subset=={unit(*f) for f in grid()[:len(subset)]}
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
        timing.append(dict(**fac(n),fit=fit,fit_n=512,seconds=t['seconds'],rss_kib=t['rss'],
          positions_per_second=1638400/t['seconds'],incremental_seconds=sum(r['seconds'] for r in hist[128:])))
        for j in range(0,512,16):
            block=hist[j:j+16]
            tr.append(dict(model=n,through=j+16,loss=avg(r['loss'] for r in block),gradient=avg(r['gn'] for r in block),lr_end=block[-1]['lr'],seconds=sum(r['seconds'] for r in block)))
    for f,d in [('dev',stats),('geometry',geo),('timing',timing),('sustained',first),('curve',tr)]:table(f+'.csv',d)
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
    for a in ('R0','R100','R50','R25','R75','Q1','Q2'):
        for i in (128,256,384,512):
            sub=[r for r in rows(REP/'dev.csv') if r['arm']==a and int(r['step'])==i]
            if not sub:continue
            rec=dict(arm=a,step=i)
            for p in ('fit','last','rect4','reverse'):
                sel=[r for r in sub if r['panel']==p]
                for top,bot in [('em','questions'),('all','groups'),('rank','docs'),('lost','rank')]:
                    den=sum(int(r[bot]) for r in sel)
                    rec[p+'_'+top]=100*sum(int(r[top]) for r in sel)/den if den else ''
            out.append(rec)
    table('trajectory.csv',out)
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
