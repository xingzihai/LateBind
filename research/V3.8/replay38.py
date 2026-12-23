from run38 import *

def identical(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:identical(a[k],b[k])
    elif isinstance(a,(tuple,list)):
        for u,v in zip(a,b,strict=True):identical(u,v)
    elif torch.is_tensor(a):assert torch.equal(a,b)
    else:assert a==b

def load(folder):
    d=torch.load(folder/'resume.pt',weights_only=True,map_location='cpu')
    d.pop('seconds')
    log=[]
    for f in sorted(folder.glob('log-*.jsonl')):
        for row in rows(f):
            row.pop('seconds')
            log.append(row)
    assert len(log)==d['i']
    return d,log
if __name__=='__main__':
    x,y=map(P,sys.argv[1:])
    d,log=load(x)
    identical((d,log),load(y))
    result=dict(steps=d['i'],device=d['cfg']['device'],seen=d['seen'],answers=d['answers'],identical=True,
        trajectory=d['trajectory'],batches=[{k:r[k] for k in ('step','source','batch','ce','grad','g')} for r in log])
    print(result)
    dump('replay-'+result['device']+'.json',result)
