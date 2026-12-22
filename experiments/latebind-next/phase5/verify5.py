"""Validate numerical prefixes, optimizer continuity and clean restart on B 11/331."""
from train5 import *
from archive5 import install,BASE,TemporaryDirectory
def equal_prefix(s,o):
    a,b,c=[name(x,s,o) for x in 'ABC']
    x,y=[readj(OUT/n/'curve.json') for n in (b,c)]
    for l,r in zip(x[:128],y[:128],strict=True):
        assert all(l[k]==r[k] for k in ['step','batch','lr','loss','gn','positions','labels'])
    assert x[127]['state']==y[127]['state'] and x[127]['weights']==y[127]['weights']
    assert all(l['batch']!=r['batch'] and l['lr']==r['lr'] for l,r in zip(x[128:],y[128:]))
    assert x[128]['state']!=y[128]['state']
    if (OUT/a/'done.json').exists():
        z=readj(OUT/a/'curve.json')
        assert [l['batch'] for l in z]==[l['batch'] for l in x[:128]]
        assert all(readj(OUT/t/'done.json')['initial']==readj(OUT/a/'done.json')['initial'] for t in [b,c])
    return dict(seed=s,order=o,**x[127]['state'],w_file=x[127]['weights'],identical=128,
                B129=x[128]['batch'],C129=y[128]['batch'],lr=x[128]['lr'])
def restore129():
    n=name('B',11,331)
    m=dict(model=n,total=512,initial=ids(state(11)),setup=digest(REP/'setup.json'))
    S=state(11)
    path=CACHE/n/'mid.npz'
    h=resume(path,m,S)
    curve=readj(OUT/n/'curve.json')
    assert len(h)==128 and curve[:128]==h and ids(S)==h[-1]['state']
    assert digest(OUT/'vocab.json')==VOC
    b,y,rows=prepare_rows('P0')
    index=plan(331,1)[0]
    rec=advance(S,tuple(x[index] for x in b),y[index],129,512)
    rec['state']=ids(S)
    for k in ('state','step','gn','batch','lr','loss','positions','labels'):assert rec[k]==curve[128][k]
    from fit3 import probe
    hits=probe(S[0],'read','mean',codec(),rows[:64])
    write(OUT/'recovery.json',dict(**rec,from128=h[-1]['state'],probe=hits,sha=digest(path)))
def clean_replay():
    n=name('B',11,331)
    with TemporaryDirectory(dir=CACHE) as d:
        work=Path(d)/'runs/phase5';cache=Path(d)/'cache'
        for label in ['Data','Restart']:install(BASE/('LB5-'+label+'.zip'),work,cache)
        (work/n).mkdir()
        shutil.copy(OUT/n/'curve.json',work/n/'curve.json')
        env=dict(os.environ,LB5_RUN=str(work),LATEBIND_RUN=str(work),LB5_CACHE=str(cache))
        subprocess.run([sys.executable,__file__,'129'],env=env,check=True)
        write(REP/'recovery.json',readj(work/'recovery.json'))
    print('verified cross-segment restart')
def final():
    prefix=[equal_prefix(s,o) for s,o in CONFIG]
    table('prefix.csv',prefix)
    runs=[];traces=defaultdict(list)
    for n in NAMES:
        a,s,o,t=info(n)
        f=readj(OUT/n/'done.json')
        logs=readj(OUT/n/'curve.json')
        assert len(logs)==f['steps']==t
        assert f['setup']==digest(REP/'setup.json')
        for i,r in enumerate(logs,1):
            assert (r['step'],r['positions'],r['labels'])==(i,3200,128)
            assert r['lr']==lr_at(i,t,.0008) and np.isfinite(r['loss']+r['gn'])
            traces[n].append(dict(model=n,**{k:r[k] for k in ['step','loss','lr','gn','seconds','peak_kib','batch','positions','labels']},**r.get('state',{})))
        assert f['w']==logs[-1]['state']['w'] and digest(OUT/n/'model.npz')==f['weight']
        runs.append(dict(model=n,params=7082240,steps=t,positions=t*3200,labels=t*128,
                   initial=f['initial']['w'],w=f['w'],m=f['m'],v=f['v'],seconds=f['seconds'],rate=t*3200/f['seconds'],
                   peak_kib=f['peak'],snapshot=f['weight'],checkpoint=f['ckpt'],finished=f['process_end']))
    for n in NAMES:table('curve-'+n+'.csv',traces[n])
    table('training.csv',runs)
    assert sum(r['steps'] for r in runs)==6912
    write(REP/'timing.json',dict(start=readj(OUT/'start.json'),end=max(x['finished'] for x in runs),
          wall=max(x['finished'] for x in runs)-readj(OUT/'start.json')['start'],cumulative=sum(x['seconds'] for x in runs),
          short_seconds=max(sum(r['seconds'] for r in a) for a in readj(REP/'short.json').values())))
    print('checked',len(runs))
if __name__=='__main__':
    if sys.argv[1]=='129':restore129()
    elif sys.argv[1]=='restart':clean_replay()
    elif sys.argv[1]=='pair':print(equal_prefix(int(sys.argv[2]),int(sys.argv[3])))
    else:final()
