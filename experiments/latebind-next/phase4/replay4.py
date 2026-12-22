"""Recover primary weights by exact replay after a temporary run volume was lost."""
from analyze4 import *
from private4 import pack as archive
def verify(n):
    d=OUT/n
    r=json.loads((d/'done.json').read_text())
    old=next(t for t in csv.DictReader((REP/'core-fit.csv').open()) if t['model']==n)
    assert all(old[k]==r[k] for k in ('full','sha'))
    assert old['batch']==r['meta']['batch'] and old['initial']==r['meta']['initial']
    trace=[x for x in csv.DictReader((REP/'core-trace.csv').open()) if x['model']==n]
    current=json.loads((d/'curve.json').read_text())
    assert len(current)==len(trace)==128
    for a,b in zip(trace,current):
        for key0 in ('step','lr','gn','loss','positions','labels'):assert float(a[key0])==b[key0]
    assert fingerprint(load(n))==old['full']
    return dict(model=n,archive_member_sha=r['sha'],full=r['full'],steps=len(trace),second_run_seconds=r['seconds'])
def proceed():
    while not all((OUT/n/'done.json').exists() for n in CORE):
        time.sleep(4)
    write(REP/'replay.json',[verify(n) for n in CORE])
    print('exact recovery',flush=True)
    for n in CORE:archive(n)
    archive('Adam')
    for n in underfit(CORE):
        assert (OUT/n/'done.json').exists()
        archive(n)
    train_summary(underfit(CORE),'read-tiny')
    from dispatch4 import continuation
    continuation(sys.argv[1:])
if __name__=='__main__':proceed()
