"""Supplementary diagnostics exclusively on stored development predictions."""
from eval5 import *
def explore():
    split='dev'
    data=get(split)
    by=[];paths=[]
    for n in NAMES:
        a,s,o,t=info(n)
        for i in range(128,t+1,128):
            for p in STAGES:
                meta=dict(model=n,step=i,panel=p)
                with np.load(marker(n,i,p,split).with_suffix('.npz')) as f:
                    answer=f['pred'];margin=f['margin']
                rows=examples(p,split)
                correct=np.array([extract(r[0],int(l),int(e))==r[2] for r,(l,e) in zip(rows,answer)]).reshape(margin.shape)
                allok=correct.all((2,3))
                for g in [0,1,2]:
                    ids=np.array([d['gap']==g for d in data])
                    by.append(dict(**meta,gap=g,n=allok[ids].size,hits=allok[ids].sum(),rank=(margin[ids]>0).all(-1).sum(),
                              docs=margin[ids].shape[0]*4,em=correct[ids].sum(),questions=correct[ids].size))
                if p=='last':
                    for pair in sorted({tuple(sorted(names(d,p))) for d in data}):
                        ix=np.array([tuple(sorted(names(d,p)))==pair for d in data])
                        paths.append(dict(**meta,pair='+'.join(pair),hits=allok[ix].sum(),groups=allok[ix].size))
    table('dev-gap.csv',by);table('dev-name-trajectory.csv',paths)
if __name__=='__main__':explore()
