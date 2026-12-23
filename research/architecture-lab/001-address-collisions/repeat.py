"""Post-selection replication, more baselines and different loads."""
from guard import calc
from lab import *
from multiprocessing import Pool
def job(args):
    seed,r,kind,sd=args
    data=draw(seed,B=48,r=r,kind=kind,q=sd,w=sd)
    out=[]
    for label,opts in [('core',{}),('cap05',.5),('cap1',1.),('raw_pre',dict(mode='nov4',lam=.12))]+[('ia'+str(a),dict(ia=a)) for a in (.02,.1,.2,.5,1.,2.)]:
        row=calc(data,2.4,opts) if type(opts)==float else evaluate(data,g=2.4,**opts)
        out.append(dict(seed=seed,n=r*r,kind=kind,sd=sd,model=label,**{k:row[k] for k in ('all','acc','joint','edit','keep','wnorm')}))
    return out
if __name__=='__main__':
    cond=[(4,'pairs',.25),(4,'grid',.25),(4,'grid',.6),(4,'pairs',.6),(6,'pairs',.25),(6,'grid',.6)]
    with Pool(4) as p:
        save('repeat.csv',(row for batch in p.imap(job,[(s,*c) for s in range(24001,24013) for c in cond]) for row in batch))
