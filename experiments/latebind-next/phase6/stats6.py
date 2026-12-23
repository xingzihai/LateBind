"""Reconstruct counts and paired estimands from immutable FP32 endpoint arrays."""
from dev6 import *
from score6 import free,summarize,examples,PAN
def intervals(z,ident):
    # z: pool -> vector of mean differences per mother. Sample units once per pool.
    out={}
    for mode in ['mother','identity']:
        vals=[]
        rng=np.random.default_rng(6701)
        for p,y in sorted(z.items()):
            if mode=='mother':
                sy=y
                ny=np.ones(len(y))
            else:
                _,inv=np.unique(ident[p],return_inverse=True)
                sy=np.bincount(inv,weights=y)
                ny=np.bincount(inv)
            ix=rng.integers(len(sy),size=(10000,len(sy)))
            vals.append(sy[ix].sum(1)/ny[ix].sum(1))
        left,right=np.percentile(np.mean(vals,axis=0),[2.5,97.5])
        out.update({mode+'_lo':left,mode+'_hi':right})
    return out
def cases(a,b,rows,cache,output):
    for sign in (1,-1):
        for j in np.flatnonzero((cache[a]['group'].astype(int)-cache[b]['group'])*sign>0)[:1]:
            if any(r['winner']==(a if sign==1 else b).split('-')[1] and r['panel']==rows[0] for r in output):continue
            p,data=rows
            k=size(p)
            for w in range(2*k):
                l=j*2*k+w
                t,q,y,*_=data[l]
                output.append(dict(panel=p,winner=(a if sign==1 else b).split('-')[1],unit=a.split('-')[0],mirror=int(j),
                  body=t,question=q,reference=y,R100=cache[a]['answer'].ravel()[l],R0=cache[b]['answer'].ravel()[l]))
def collect():
    ns=readj(REP/'freeze.json')['names']
    main=[];units=[];pair=[];sensitivity=[];summary=[];ex=[];identity=[];fail=[];factors_table=[];stable=[]
    arms=sorted(set(n.split('-')[1] for n in ns))
    contrasts=[('R100','R0')]+[(a,b) for a in ['R50','R25','R75'] if a in arms for b in ['R0','R100']]+([('Q1','Q2'),('Q1','R0')] if 'Q1' in arms else [])
    for panel in PAN:
        idx={};cache={};refs={}
        for n in ns:
            f=fac(n);p=f['pool']
            if p not in refs:
                refs[p]=examples(n.split('-')[0],panel,'confirm')
                idx[p]=np.array(['+'.join(sorted(x[7])) for x in refs[p][::4*size(panel)]])
                assert len(idx[p])==256
            with np.load(CACHE/n/'confirm'/('512-'+panel+'.npz'),allow_pickle=False) as a:
                pred=a['pred']
                assert np.array_equal(free(a['z']),pred)
                assert str(a['fingerprint'])==readj(OUT/n/'curve.json')[-1]['state']['w']
                r,t=summarize(refs[p],a['z'],pred,panel)
            stored=readj(OUT/n/'confirm512.json')[panel]
            assert all(r[k]==stored[k] for k in r)
            cache[n]=t
            main.append(dict(**f,panel=panel,**r,seconds=stored['seconds']))
            fail.append(dict(model=n,panel=panel,n_failed=512-r['all'],failed_mirror_index=' '.join(map(str,np.flatnonzero(~t['group'])))))
            if panel in ('rect4','last'):
                for name in np.unique(idx[p]):
                    mask=idx[p]==name
                    units.append(dict(**f,panel=panel,identity=name,clusters=mask.sum(),
                         **{k:t[k][mask].sum() for k in ['group','doc','rank','correct']},group_n=2*mask.sum()))
        for arm in arms:
            sub=[r for r in main if r['panel']==panel and r['arm']==arm]
            vals=np.array([r['all'] for r in sub])
            v={key:sum(r[key] for r in sub) for key in ['questions','em','docs','both','rank','lost','groups','all','person','yesterday','endpoint','punctuation','other','special','fail_rank']}
            per=[avg(r['all']/5.12 for r in sub if r['order']==o) for o in [1,2]]
            stable.append(dict(panel=panel,arm=arm,n=len(sub),**v,pct=vals.mean()/5.12,minimum=vals.min(),maximum=vals.max(),
              median=np.median(vals)/5.12,sd=vals.std(ddof=1)/5.12,zeros=int(sum(vals==0)),order1=per[0],order2=per[1],worst_order=min(per)))
        for a,b in contrasts:
            config=sorted({n.split('-')[0] for n in ns if n.endswith('-'+a)} & {n.split('-')[0] for n in ns if n.endswith('-'+b)})
            mat=defaultdict(list);part=[]
            for u in config:
                l,r=u+'-'+a,u+'-'+b
                p=fac(l)['pool']
                x,y=[cache[t]['group'].astype(int) for t in (l,r)]
                diff=x-y
                mat[p].append(diff)
                rec=dict(panel=panel,contrast=a+'-'+b,**fac(l),left=x.sum(),right=y.sum(),n=x.size,
                       win=(diff>0).sum(),loss=(diff<0).sum(),delta=100*diff.mean())
                pair.append(rec);part.append(rec)
                if a=='R100' and b=='R0' and panel in ('rect4','last','reverse'):cases(l,r,(panel,refs[p]),cache,ex)
            contrasts_id=a+'-'+b
            for factor in ['pool','corpus','init','g','order']:
                for v in sorted(set(r[factor] for r in part)):
                    sub=[r for r in part if r[factor]==v]
                    factors_table.append(dict(panel=panel,contrast=contrasts_id,factor=factor,value=v,pairs=len(sub),
                      **{key:sum(r[key] for r in sub) for key in ['left','right','n','win','loss']},
                      left_zero=sum(int(r['left']==0) for r in sub),right_zero=sum(int(r['right']==0) for r in sub),
                      delta=avg(r['delta'] for r in sub)))
            z={p:100*np.mean(x,axis=(0,2)) for p,x in mat.items()}
            vals=np.array([r['delta'] for r in part])
            assert abs(vals.mean()-avg(x.mean() for x in z.values()))<1e-9
            summary.append(dict(panel=panel,contrast=contrasts_id,pairs=len(part),avg=vals.mean(),median=np.median(vals),sd=vals.std(ddof=1),
                      minimum=vals.min(),maximum=vals.max(),positive=(vals>0).sum(),zero=(vals==0).sum(),negative=(vals<0).sum(),**intervals(z,idx)))
            if panel not in ('rect4','last'):continue
            for p,mothers in z.items():
                for idn in np.unique(idx[p]):
                    mask=idx[p]==idn
                    raw=np.asarray(mat[p])[:,mask,:]
                    identity.append(dict(panel=panel,contrast=contrasts_id,pool=p,identity=idn,n=raw.size,net=raw.sum(),
                           win=(raw>0).sum(),loss=(raw<0).sum(),delta=100*raw.mean()))
                    rest=mothers[~mask]
                    sensitivity.append(dict(panel=panel,contrast=contrasts_id,pool=p,excluded=idn,within=rest.mean(),
                      equal_pool=avg(rest.mean() if j==p else v.mean() for j,v in z.items()),remaining_weighted=(sum(v.sum() for v in z.values())-mothers[mask].sum())/(512-mask.sum())))
    for label,d in dict(main=main,units=units,paired=pair,sensitivity=sensitivity,summary=summary,
             identity=identity,factors=factors_table,stable=stable,examples=ex,failures=fail).items():
        table(label+'.csv',d)
    for x in summary:
        if x['panel']=='rect4':print(x)
if __name__=='__main__':collect()
