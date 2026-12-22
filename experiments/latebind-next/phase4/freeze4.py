"""Lock fitted candidates, command and files. Re-entry after interruption resumes missing records only."""
from analyze4 import *
from rules4 import solve
from probe4 import run as probe_run,report
def freeze():
    lock=REP/'freeze.json'
    assert not lock.exists() and not list(OUT.glob('*/confirm/index.json'))
    branch=json.loads((REP/'branch.json').read_text())
    names=CORE+OTHER+(COVER if branch['coverage'] else [])+branch['models']
    models={};seen={}
    for n in names:
        r=json.loads((OUT/n/'done.json').read_text())
        assert r['params']==7082240+int(n.endswith('gate'))
        assert r['labels']==16384 and r['inputs']==409600
        assert fingerprint(load(n))==r['full']
        models[n]=r['full']
        seen[n]=digest(OUT/n/'dev/index.json')
        assert set(json.loads((OUT/n/'dev/index.json').read_text()))==set(panels(n))
        for p in panels(n):fetch(n,'dev',p)
        if n.split('-')[2] in ['D','X']:
            other=n.replace('-D-','-H-').replace('-X-','-Y-')
            b=json.loads((OUT/other/'done.json').read_text())
            for k in ['initial','batch']:assert r['meta'][k]==b['meta'][k]
        if n.endswith('907'):
            orig=json.loads((OUT/(n[:-3]+'331')/'done.json').read_text())
            for k in ['initial','input']:assert r['meta'][k]==orig['meta'][k]
    paths=[DIR/f for f in ('data4.py','panels4.py','score4.py','fork4.py','rules4.py','train4.py','analyze4.py','freeze4.py','probe4.py','PROTOCOL.md','PLAN-DETAIL.md','reports/route.json','reports/branch.json','reports/data.json')]
    if branch['models']:paths.append(DIR/'head4.py')
    paths.extend(ROOT/k for k in json.loads((REP/'inputs.json').read_text()) if not k.endswith(('.csv','.md')))
    write(lock,dict(models=models,dev=seen,files={os.path.relpath(p,DIR):digest(p) for p in paths},confirm=digest(OUT/'confirm.jsonl'),
        command='python phase4/freeze4.py confirm',primary='delta_four',replicates=5000,seed=44113))
    print('frozen',len(names),digest(lock))
def confirm():
    lock=json.loads((REP/'freeze.json').read_text())
    assert all(digest(DIR/k)==v for k,v in lock['files'].items())
    assert digest(OUT/'confirm.jsonl')==lock['confirm']
    for n,v in lock['dev'].items():assert digest(OUT/n/'dev/index.json')==v
    if not (REP/'confirm-rules.csv').exists():solve('confirm')
    ns=list(lock['models'])
    def cost(n):return sum(1.7 if 'rect' in p else .125 if p in GRID else 1 for p in panels(n))
    ns.sort(key=cost,reverse=True)
    batch('confirm',ns,8)
    for n in CORE[:6]:
        if not (OUT/n/'confirm/probe.json').exists():probe_run(n,'confirm')
    report('confirm')
    panel_results('confirm',ns)
    for m in ('read','attention','multi'):matched('confirm',ns,m)
    print('validated',sum(len(panels(n)) for n in ns))
if __name__=='__main__':{'freeze':freeze,'confirm':confirm}[sys.argv[1]]()
