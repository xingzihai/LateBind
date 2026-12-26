"""Paired development comparisons. Only complete, consecutively scheduled 8-unit blocks."""
from dev6 import *
from statistics import median,stdev
AXES=('g','corpus','init','pool','order')
OLD=OUT/'original'
def prev(kind):
    return [r for f in ('','b21-','b22-') for r in rows((OLD if OLD.exists() else REP)/(f+kind+'.csv')) if r['arm'] in ['R0','R100']]
def baseline():
    return {(r['model'],int(r['step']),r['panel']):r for r in prev('dev')}
def audit(uu):
    h={(r['model'],int(r['through'])):r for tag in ('','b21-','b22-')
       for r in rows((OLD if OLD.exists() else REP)/(tag+'curve.csv'))}
    data=baseline()
    geom={(r['model'],int(r['step'])):r for r in prev('geometry')}
    records=[]
    for u in uu:
        for a in ['P','R0','R100']:
            n=u+'-'+a
            end=128 if a=='P' else 512
            d=OUT/n
            if not (d/'done.json').exists():continue
            s=readj(d/'done.json')
            assert s['lock']==digest(REP/'lock.json') and s['name']==n
            hist=readj(d/'curve.json')
            assert len(hist)==end
            for arm in (['R0','R100'] if a=='P' else [a]):
                base=u+'-'+arm
                for j in range(16,end+1,16):
                    r=h[base,j];b=hist[j-16:j]
                    assert avg(x['loss'] for x in b)==float(r['loss']) and avg(x['gn'] for x in b)==float(r['gradient']) and b[-1]['lr']==float(r['lr_end']),(base,j)
                for j in range(128,end+1,128):
                    p=OUT/(u+'-P') if j==128 else d
                    for panel,v in readj(p/f'dev{j}.json').items():
                        r=data[base,j,panel]
                        assert all(str(val)==r[k] for k,val in v.items() if k!='seconds'),(base,j,panel)
                    if (p/f'geo{j}.json').exists():
                        geo=geom[base,j]
                        assert all(float(geo[k])==val for k,val in flatten(readj(p/f'geo{j}.json')))
            records.append(dict(model=n,end=end,blocks=end//16,stages=end//128,matches=True))
    return records
def stage(arm,count):
    assert arm in ('R50','R25','R75','Q1','Q2')
    assert count in [8,16,24,32] and (arm[0]!='Q' or count==8)
    uu=[unit(*x) for x in grid()[:count]]
    data=baseline()
    check=audit(uu)
    assert sum(r['end']==128 for r in check)==count
    pre=arm.lower()
    table(f'{pre}-audit.csv',check)
    curves=[];full=[];geo=[];cost=[]
    for u in uu:
        name=u+'-'+arm;d=OUT/name
        hist=readj(d/'curve.json')
        done=readj(d/'done.json')
        start=128 if arm[0]=='R' else 0
        assert done['name']==name and done['lock']==digest(REP/'lock.json')
        assert len(hist)==512 and all(r['step']==j and r['positions']==3200 and r['labels']==128 and r['lr']==lr_at(j,512,.0008) for j,r in enumerate(hist,1))
        if start:assert hist[:128]==readj(OUT/(u+'-P')/'curve.json')
        cost.append(dict(**fac(name),incremental_s=sum(r['seconds'] for r in hist[start:]),logical_s=done['seconds'],peak_kib=done['rss'],extra=sum(r.get('extra_positions',0) for r in hist)))
        for j in range(16,513,16):
            b=hist[j-16:j]
            curves.append(dict(model=name,through=j,loss=avg(x['loss'] for x in b),gradient=avg(x['gn'] for x in b),lr_end=b[-1]['lr'],seconds=sum(x['seconds'] for x in b)))
        for j in [128,256,384,512]:
            p=OUT/(u+'-P') if start and j==128 else d
            a=readj(p/f'dev{j}.json')
            for panel,v in a.items():
                r=dict(**fac(name),step=j,panel=panel,**v)
                full.append(r);data[name,j,panel]=r
            if arm[0]=='R':
                geo.append(dict(**fac(name),step=j,rect4=a['rect4']['all'],**dict(flatten(readj(p/f'geo{j}.json')))))
    for tag,arr in [('curve',curves),('time',cost),('dev',full),('geometry',geo)]:
        if arr:table(f'{pre}-{tag}.csv',arr)
    return compare(arm,uu,data)
def compare(arm,uu,data):
    effects=[];pairs=[];sens=[]
    arms=['R0','R100',arm] if arm[0]=='R' else ['R0',arm]
    for panel in ['rect4','last','reverse','fit']:
        key='em' if panel=='fit' else 'all'
        for u in uu:
            v={a:int(data[u+'-'+a,512,panel][key]) for a in arms}
            pairs.append(dict(unit=u,panel=panel,**v,n=512))
        sub=[r for r in pairs if r['panel']==panel]
        row=lambda x:fac(x['unit']+'-'+arm)
        for ax in ['total',*AXES]:
            levels=['all'] if ax=='total' else sorted({row(r)[ax] for r in sub})
            for level in levels:
                q=[r for r in sub if ax=='total' or row(r)[ax]==level]
                for a in arms[:-1]:
                    diff=[(r[arm]-r[a])/5.12 for r in q]
                    effects.append(dict(panel=panel,factor=ax,level=level,left=arm,right=a,n=len(q)*512,
                        l=sum(r[arm] for r in q),r=sum(r[a] for r in q),points=avg(diff),median=median(diff),
                        sd=stdev(diff),win=sum(x>0 for x in diff),tie=diff.count(0),loss=sum(x<0 for x in diff)))
            if len(levels)!=2:continue
            for a in arms:
                blocks=defaultdict(dict)
                for r in sub:blocks[tuple(row(r)[k] for k in AXES if k!=ax)][row(r)[ax]]=r[a]
                val=[(b[levels[1]]-b[levels[0]])/5.12 for b in blocks.values() if len(b)==2]
                assert len(val)==(8 if len(uu)==24 and ax in ("g","corpus") else len(uu)//2)
                sens.append(dict(panel=panel,factor=ax,arm=a,pairs=len(val),signed=avg(val),mean_abs=avg(map(abs,val)),median_abs=median(map(abs,val)),max_abs=max(map(abs,val))))
    for tag,t in [('pairs',pairs),('effects',effects),('sensitivity',sens)]:table(arm.lower()+'-'+tag+'.csv',t)
    print([r for r in effects if r['panel']=='rect4' and r['factor']=='total'])
if __name__=='__main__':stage(sys.argv[1],int(sys.argv[2]))
