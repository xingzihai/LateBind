"""Confirmation is fixed-step only. Validated completed records cannot be silently replaced."""
from eval5 import *
def freeze():
    assert not (REP/'freeze.json').exists()
    assert not list(OUT.glob('V5-H-*/confirm/*/*.json'))
    setup=readj(REP/'setup.json')
    files=setup['files']
    for k,v in files.items():assert digest(ROOT/k)==v
    for p in list(DIR.glob('*.py'))+[REP/f for f in ['setup.json','prefix.csv','training.csv','recovery.json','trajectory.csv','fit.csv','dev-main.csv','dev-stable.csv']]:
        files[str(p.relative_to(ROOT))]=digest(p)
    models={}
    for n in NAMES:
        a,s,o,t=info(n)
        done=readj(OUT/n/'done.json')
        w=load(n,t)
        assert done['w']==fingerprint(w)
        assert done['steps']==t and done['ckpt']==digest(CACHE/n/'resume.npz')
        for i in range(128,t+1,128):
            for p in eval_panels(n,i,'dev'):
                m=readj(marker(n,i,p,'dev'))
                assert m['sha']==digest(raw(n,i,p,'dev'))
        models[n]=dict(sha=done['weight'],full=done['w'],step=t)
    get('confirm')
    write(REP/'freeze.json',dict(files=files,models=models,panels=PAN,confirmed_data=digest(OUT/'confirm.jsonl'),
          command='python phase5/freeze5.py confirm 8',primary='C-B last group',seed=55109,replicates=10000))
    print('locked',digest(REP/'freeze.json'),flush=True)
def verify(n):
    lock=readj(REP/'freeze.json')
    assert lock['panels']==PAN and lock['confirmed_data']==digest(OUT/'confirm.jsonl')
    assert all(digest(ROOT/p)==v for p,v in lock['files'].items())
    assert n in NAMES and lock['models'][n]['sha']==digest(OUT/n/'model.npz')
    assert lock['models'][n]['full']==readj(OUT/n/'done.json')['w']
def confirm(workers):
    for n in NAMES:verify(n)
    f=OUT/'confirm-clock.json'
    if not f.exists():write(f,dict(start=time.time()))
    tasks=[]
    for n in NAMES:
        t=info(n)[3]
        for p in PAN:
            m=marker(n,t,p,'confirm')
            if not m.exists():
                tasks.append((n,t));break
            assert digest(raw(n,t,p,'confirm'))==readj(m)['sha']
    if tasks:
        schedule_eval('confirm',tasks,workers)
        write(f,dict(start=readj(f)['start'],end=time.time()))
    for n in NAMES:
        t=info(n)[3]
        for p in PAN:assert digest(raw(n,t,p,'confirm'))==readj(marker(n,t,p,'confirm'))['sha']
    print('complete',len(tasks),'new or resumed')
if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='confirm':confirm(int(sys.argv[2]))
