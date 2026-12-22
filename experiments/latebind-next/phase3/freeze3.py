"""Validate trial inclusion and freeze before the one confirmation pass."""
from analysis3 import *
from common import ROOT
JOINT=[f'read-mean-B-{seed}-331-joint' for seed in SEED]
ALL=MAIN+PLUS+CARM+JOINT+REORDER
def freeze():
    dest=REP/'freeze.json'
    if dest.exists() or list(OUT.glob('*/confirm/metrics.json')):raise RuntimeError('already frozen or confirmation opened')
    decision=json.loads((REP/'decision.json').read_text())
    assert decision['c'] and 'read-mean' in decision['competition']
    records={}
    for name in ALL:
        path=OUT/name
        info=json.loads((path/'done.json').read_text())
        assert info['inputs']==409600 and info['labels']==16384
        assert info['meta']['parameters']==7082240
        assert fingerprint(load_weight(name))==info['full']
        metrics=json.loads((path/'dev/metrics.json').read_text())
        assert metrics['name']==name and len(metrics['panels'])==(4 if name.endswith('907') else 11)
        for p,v in metrics['panels'].items():
            assert digest(path/'dev'/(p+'.npz'))==v['sha256']
        records[name]=dict(hash=info['full'],seed=name.split('-')[3],batch=info['meta']['batch'],input=info['meta']['input_hash'],
           initial=info['meta']['initial'],dev=digest(path/'dev/metrics.json'))
    for n in ALL:
        m=n.split('-')
        if m[2]=='A':
            other=n.replace('-A-','-B-')
            assert records[n]['initial']==records[other]['initial']
        if n.endswith('907'):
            orig=n[:-3]+'331'
            assert records[n]['initial']==records[orig]['initial'] and records[n]['input']==records[orig]['input']
        if n.endswith('-joint'):
            for k in ('initial','input','batch'):assert records[n][k]==records[n[:-6]][k]
    assert len({x['batch'] for x in records.values()})==2
    assert sorted(fit_plan(331))==sorted(fit_plan(907)) and fit_plan(331)!=fit_plan(907)
    src=['score3.py','p3data.py','fit3.py','metrics3.py','simple3.py','analysis3.py','queue3.py','joint3.py','freeze3.py',
         '../modern/net.py','../modern/pointer.py','../phase2/address.py','../modern/pilot.py','reports/data.json','../next.json']
    write(dest,dict(models=ALL,code={f:digest(DIR/f) for f in src},runs=records,primary='novel.four',bootstrap=39711,
                    confirmation_data=digest(OUT/'confirm.jsonl'),commands=['python phase3/freeze3.py confirm']))
    print(len(ALL),digest(dest))
def fit_plan(order):
    from fit3 import plan
    return plan(order)
def confirm():
    import subprocess
    lock=json.loads((REP/'freeze.json').read_text())
    assert lock['models']==ALL and lock['confirmation_data']==digest(OUT/'confirm.jsonl')
    assert all(digest(DIR/f)==v for f,v in lock['code'].items())
    for n,r in lock['runs'].items():
        ref=json.loads((OUT/n/'done.json').read_text())
        assert ref['full']==r['hash'] and digest(OUT/n/'dev/metrics.json')==r['dev']
    if not (OUT/'rules/confirm/metrics.json').exists():baseline('confirm')
    pending=[n for n in ALL if not (OUT/n/'confirm/metrics.json').exists()]
    if pending:
        subprocess.run([sys.executable,'phase3/queue3.py','confirm',*pending,'--workers','8'],cwd=ROOT,check=True)
    for n in ALL:
        base=OUT/n/'confirm'
        data=json.loads((base/'metrics.json').read_text())
        for p,res in data['panels'].items():assert digest(base/(p+'.npz'))==res['sha256']
    run('confirm',ALL)
if __name__=='__main__':
    {'freeze':freeze,'confirm':confirm}[sys.argv[1]]()
