"""Post-confirmation exploration only on the 32 development mothers."""
from common import *
from scope import prompt
import re

def variants(r):
    # Replace one part at a time without changing the tested variable.
    args=(r['rule'],r['version'],r['form'],int(r['mother'].split('-')[-1]))
    a=prompt(*args,False);b=prompt(*args,True)
    assert a==r['task']
    slots=[('define',r'For each .*?\.',r'Let .*?\. Define .*?\.'),
           ('test',r'Test .*?\.',r'Use .*?\.'),
           ('condition',r'(?:Keep|Discard) .*?\.',r'(?:Keep|Discard) .*?\.')]
    for name,x,y in slots:
        t=re.sub(x,lambda m:re.search(y,b)[0],a)
        assert t!=a
        yield dict(r,task=t,edit=name)
    yield dict(r,task=b,edit='all')

def prepare(sets):
    tasks=list(rows(sets/'dev.jsonl'))
    edits=[r for g in zip(*(list(variants(t)) for t in tasks)) for r in g]
    assert len(edits)==1024
    return edits
if __name__=='__main__':
    from predict import *
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    sets=P(sys.argv[1]);root=P(sys.argv[2]);dest=P(sys.argv[3]);dest.mkdir(exist_ok=True)
    tasks=prepare(sets);c=codec(sets.parent/'data')
    for seed in range(3711,3714):
        for arm in ['TD','TV','LD','LV']:
            f=dest/f'{seed}-{arm}.jsonl'
            if not f.exists():evaluate(load(root/f'mix-{seed}',arm,'cpu'),c,tasks,f)
