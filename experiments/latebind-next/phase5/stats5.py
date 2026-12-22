"""One summary pass over immutable records. Literal output is never post-edited."""
from eval5 import *
import statistics as stats
def paired_ci(x,labels):
    # x has shape (# paired runs, # mother stories). Same cluster picks across all runs.
    _,g=np.unique(labels,return_inverse=True)
    counts=np.bincount(g)
    sums=np.zeros((len(counts),len(x)),dtype=float)
    np.add.at(sums,g,x.T)
    rng=np.random.default_rng(55109)
    w=rng.multinomial(len(counts),np.ones(len(counts))/len(counts),10000)
    sims=(w@sums)/(w@counts)[:,None]
    return sims
def select(z):
    yield 'all',range(6)
    for o in (331,907):yield str(o),[j for j,(s,t) in enumerate(CONFIG) if t==o]
    for s in (11,23,47):yield 'seed'+str(s),[j for j,(u,t) in enumerate(CONFIG) if s==u]
    for j,(s,o) in enumerate(CONFIG):yield f'{s}-{o}',[j]
def pairs(split,store,data):
    out=[]
    for p in MAIN+['rect3','rect4']:
        names0=['+'.join(sorted(names(d,p) if 'rect' not in p else rect(d['anchor']))) for d in data]
        for k in ['group','rank','doc','correct']:
            arr={a:np.stack([store[name(a,s,o),p][k].reshape(len(data),-1).mean(1) for s,o in CONFIG]) for a in 'ABC'}
            for x,y in [('C','B'),('B','A'),('C','A')]:
                d=100*(arr[x]-arr[y])
                for unit,labels in [('story',np.arange(len(data))),('rectangle' if 'rect' in p else 'pair',names0)]:
                    sims=paired_ci(d,labels)
                    for desc,ix in select(d):
                        if p!='last' and desc!='all':continue
                        l,h=np.quantile(sims[:,ix].mean(1),[.025,.975])
                        out.append(dict(panel=p,metric=k,contrast=x+'-'+y,unit=unit,n=len(set(labels)),subset=desc,
                                estimate=d[ix,:].mean(),low=l,high=h))
    table(split+'-paired.csv',out)
def stable(split,store):
    out=[]
    for p in PAN:
        for k in ['group','rank','doc','correct']:
            for arm in 'ABC':
                counts=np.array([store[name(arm,s,o),p][k].sum() for s,o in CONFIG])
                n=store[name(arm,*CONFIG[0]),p][k].size
                z=100*counts/n
                gaps=np.abs(z[:3]-z[3:])
                out.append(dict(panel=p,metric=k,arm=arm,n=n,total=int(counts.sum()),mean=z.mean(),median=np.median(z),min=z.min(),max=z.max(),
                       zero=int((z==0).sum()),order331=z[:3].mean(),order907=z[3:].mean(),worst=min(z[:3].mean(),z[3:].mean()),
                       gap11=gaps[0],gap23=gaps[1],gap47=gaps[2],gap_median=np.median(gaps),sd=z.std(ddof=1),
                       top_share=100*counts.max()/counts.sum() if counts.sum() else 'undefined'))
    table(split+'-stable.csv',out)
def cases(split,store):
    doc=['# '+('开发' if split=='dev' else '内部确认')+'原始案例','',
         '先按 331、907，再按初值 11、23、47，取第一个符合条件的同末字四问组。若不存在则注明。输出直接取自解码地址，未修订标点、截断或误答。']
    p='last'
    for x,y in [('B','C'),('C','B')]:
        doc.extend(['','## '+x+' 四问全对、'+y+' 未全对',''])
        for s,o in CONFIG:
            l,r=name(x,s,o),name(y,s,o)
            match=store[l,p]['group'] & ~store[r,p]['group']
            if not match.any():continue
            i,m=np.argwhere(match)[0]
            doc.append(f'初值 {s}，批序 {o}，母题 {i}，镜像 {m}。')
            for v in range(2):
                rows=examples(p,split)
                z=((i*2+m)*2+v)*2
                doc.extend(['',rows[z][0],'','|问题|参考|B|C|','|---|---|---|---|'])
                for j in range(2):
                    t,q,a,*_=rows[z+j]
                    h=[store[name(b,s,o),p]['answer'][i,m,v,j] for b in 'BC']
                    doc.append('|'+'|'.join([q,a,*h])+'|')
            break
        else:doc.append('在该分区同末字面板中不存在这一方向的四问例。')
    (DIR/(split.upper()+'-CASES.md')).write_text('\n'.join(doc)+'\n')
def summarize(split):
    data=get(split);store={};rows=[];groups=[];cost=[];progress=[];fit=[]
    for n in NAMES:
        a,s,o,t=info(n)
        for i in (range(128,t+1,128) if split=='dev' else [t]):
            for p in eval_panels(n,i,split):
                r,z,pred,rec,d,m=retrieve(n,i,p,split)
                meta=dict(model=n,step=i,panel=p)
                cost.append(dict(**meta,seconds=m['seconds'],peak_kib=m['peak'],questions=len(r),sha=m['sha'],rawsmall=m['small']))
                if p.startswith('P'):
                    fit.append(dict(**meta,hits=rec['em'],questions=len(r),under80=int(rec['em']<.8*len(r))))
                    continue
                if p in STAGES:progress.append(dict(**meta,**rec))
                if i!=t:continue
                store[n,p]=d
                if p=='neutral':
                    base=store[n,'diff']['correct']
                    rec['kept']=(d['correct']&base).sum()
                    rec['kept_n']=base.sum()
                if p=='last':rec['diff_minus_last']=store[n,'diff']['group'].sum()-rec['all']
                rows.append(dict(**meta,**rec))
                if p in ['last','rect3','rect4']:
                    ids=np.array(['+'.join(sorted(names(u,p) if p=='last' else rect(u['anchor']))) for u in data])
                    for ident in sorted(set(ids)):
                        index=ids==ident
                        groups.append(dict(**meta,identity=ident,clusters=index.sum(),
                            **{k:d[k][index].sum() for k in ['correct','doc','group','rank']},
                            **{k+'_n':d[k][index].size for k in ['correct','doc','group','rank']}))
    table(split+'-main.csv',rows);table(split+'-units.csv',groups)
    table(split+'-cost.csv',cost)
    if split=='dev':
        table('fit.csv',fit);table('trajectory.csv',progress)
    pairs(split,store,data);stable(split,store);cases(split,store)
    print(split,'complete',len(cost),sum(r['questions'] for r in cost))
if __name__=='__main__':summarize(sys.argv[1])
