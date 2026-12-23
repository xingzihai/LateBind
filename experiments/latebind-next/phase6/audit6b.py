"""Cross-environment replay and interim development records, no confirmation calls."""
from dev6 import *
def snapshot(g,c):
    subset=[unit(*x) for x in grid() if x[0]==g and x[1]==c]
    cl=[];ge=[];daily=[];loss=[];rt=[]
    for u in subset:
        for a in ['R0','R100']:
            n=u+'-'+a
            d=OUT/n
            h=readj(d/'curve.json')
            assert len(h)==512 and (d/'done.json').exists()
            rt.append(dict(model=n,position=1638400,labels=65536,logical=sum(x['seconds'] for x in h),after=sum(x['seconds'] for x in h[128:]),peak=max(x['peak_kib'] for x in h)))
            for k in (128,256,384,512):
                p=OUT/(u+'-P') if k==128 else d
                q=readj(p/f'dev{k}.json')
                v=readj(p/f'geo{k}.json')
                for key,f in q.items():cl.append(dict(**fac(n),step=k,panel=key,**f))
                ge.append(dict(**fac(n),step=k,rect4=q['rect4']['all'],**dict(flatten(v))))
                for endpoint in ('start','end'):
                    for role in ('q','k'):
                        s=v[endpoint][role]['s']
                        daily.append(dict(model=n,step=k,vector=endpoint+'_'+role,pr=v[endpoint][role]['pr'],**{f's{j+1}':round(z,6) for j,z in enumerate(s)}))
            for j in range(0,512,16):
                block=h[j:j+16]
                loss.append(dict(model=n,through=j+16,loss=avg(r['loss'] for r in block),gradient=avg(r['gn'] for r in block),lr_end=block[-1]['lr'],seconds=sum(r['seconds'] for r in block)))
    for q,r in [('dev',cl),('geometry',ge),('timing',rt),('curve',loss)]:
        table(f'b{g}{c}-{q}.csv',r)
    for e in ('start_q','start_k','end_q','end_k'):
        table(f'b{g}{c}-{e}.csv',[r for r in daily if r['vector']==e])
    if g==1:
        counts={}
        for name,last in [('dev',['step','panel']),('geometry',['step']),('curve',['through'])]:
            def parse(path):
                return {tuple(r[k] for k in ['model']+last):{k:v for k,v in r.items() if k!='seconds'} for r in rows(path) if r['model'].split('-')[0] in subset}
            ref=parse(OUT/'original'/(name+'.csv'))
            new=parse(REP/f'b{g}{c}-{name}.csv')
            assert ref.keys()==new.keys()
            counts[name]=dict(rows=len(ref),unequal=sum(ref[k]!=new[k] for k in ref))
        write(REP/f'replay-g1c{c}.json',counts)
        print(counts)
    for k in [128,256,384,512]:
        for arm in ['R0','R100']:
            t=[x for x in cl if x['step']==k and x['arm']==arm]
            print(k,arm,*(round(avg(r[key]/5.12 for r in t if r['panel']==p),3) for p,key in [('fit','em'),('last','all'),('rect4','all'),('reverse','all')]))
if __name__=='__main__':snapshot(*map(int,sys.argv[1:]))
