from lab import *
from multiprocessing import Pool
# Read/write regularizer chosen in exploratory pilot, novel edit gate. New seeds.
cand=dict(mode='nov4',lam=.12,g=2.4)
arms={'linear':dict(g=0),'core20':{},'core24':dict(g=2.4),'wide20':dict(width=96),
      'wide24':dict(width=96,g=2.4),'IA20':dict(ia=.2),'IA24':dict(ia=.2,g=2.4),
      'recent64':dict(mode='recent',g=2.4),'pre20':dict(cand,g=2.),'pre24':cand,
      'pre-read':dict(cand,side='read'),'pre-write':dict(cand,side='write')}
conditions={
 'grid':dict(),'clean':dict(q=.25,w=0.),'q-only':dict(w=0.),'w-only':dict(q=.25),
 'initial':dict(initial=.35),'four-edits':dict(m=4),'gap64':dict(gap=64),
 'size36':dict(r=6),'iid':dict(kind='iid'),'same':dict(kind='same'),
 'near':dict(kind='close'),'pairs':dict(kind='pairs'),'rank8':dict(kind='manifold'),
 'nonlinear':dict(kind='nonlinear'),'twin':dict(kind='twins',q=0.,w=0.)}
def task(item):
    seed,scenario=item
    opts=dict(dict(q=.6,w=.6),**conditions[scenario])
    data=draw(seed,B=48,**opts)
    return [dict(condition=scenario,seed=seed,model=m,**evaluate(data,**v)) for m,v in arms.items()]
if __name__=='__main__':
    with Pool(5) as pool:
        save('panel.csv',(row for batch in pool.imap(task,[(s,c) for s in range(9301,9313) for c in conditions]) for row in batch))
