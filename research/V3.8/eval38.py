"""Prepare a single content lock locally before running confirmation generation."""
from probe38 import load,narrow
from run38 import *
from collections import Counter

def jobname(job):
    k,s,d,b=job
    return f'{b}-{d}-{s}-{k}'

def predict(folder,device,labels,out):
    m=load(folder,device)
    c=codec('data')
    g=gain(m.arm,1.) if m.arm.startswith('C') else 0.
    out.mkdir(exist_ok=True,parents=True)
    for label in labels:
        dest=out/(label+'-normal.jsonl')
        if dest.exists():continue
        tasks=narrow() if label=='narrow' else suite(label)
        answers=generate(m,c,tasks,g,batch=64 if label in ('dev','narrow') else 256)
        write(dest.with_suffix('.part'),answers)
        dest.with_suffix('.part').rename(dest)

def lock():
    gate=read('gate38.json')
    assert gate['protocol']==sha(V/'PROTOCOL.md') and gate['approved']
    files={str(p.name):sha(p) for p in V.glob('*.py')}
    assert all(files[n]==h for n,h in gate['files'].items() if n.endswith('.py'))
    hashes={}
    streams={}
    for job in gate['jobs']:
        k,s,d,b=job
        name=jobname(job)
        folder=P('jobs')/name
        meta=read(folder/'summary.json')
        cfg=meta['cfg']
        assert [cfg[z] for z in ('arm','seed','data','budget')]==job
        assert meta['seen']>=b and meta['hashes']['end.pt']==sha(folder/'end.pt')
        hashes[name]=meta['hashes']['end.pt']
        log={}
        for f in sorted(folder.glob('log-*.jsonl')):
            for r in rows(f):
                entry=[r[z] for z in ('seen','answers','ids','source','padded','batch')]
                if r['step'] in log:assert entry==log[r['step']]
                log[r['step']]=entry
        assert sorted(log)==list(range(1,meta['steps']+1))
        key=(s,d,b)
        assert log==streams.setdefault(key,log)
        if d=='D0':
            d1=streams[s,'D1',b]
            assert log.keys()==d1.keys()
            for i,x in log.items():assert x[:-1]==d1[i][:-1] and (x[3]=='scope' or x==d1[i])
    assert sha('sets/confirm.jsonl')==read(V/'splits38.json')['confirm']['sha256']
    return dict(gate=sha('gate38.json'),protocol=gate['protocol'],files=files,
                data={p.name:sha(p) for p in [P('data/vocab.json'),P('data/manifest.json'),
                P('sets37/confirm.jsonl'),V.parent/'V3.5/received/M/novel34.jsonl']},
                groups=gate['jobs'],bootstrap_seed=3881,
                splits=sha(V/'splits38.json'),weights=hashes,command='python3 -B eval38.py confirm')

if __name__=='__main__':
    action=sys.argv[1]
    torch.backends.cuda.matmul.allow_tf32=False
    if action=='seal':
        assert not P('seal38.json').exists()
        dump('seal38.json',lock())
    elif action=='confirm':
        assert lock()==read('seal38.json')
        for name in read('seal38.json')['weights']:
            predict(P('jobs')/name,'cuda',['confirm'],P('outputs')/name)
    elif action=='dev':
        for job in read('gate38.json')['jobs']:
            name=jobname(job)
            predict(P('jobs')/name,'cuda',['narrow','dev','extra','old','novel34'],P('outputs')/name)
