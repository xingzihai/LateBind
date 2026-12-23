"""Run before confirmation or on a clean installation of the private prefix."""
from train6 import *
from tempfile import TemporaryDirectory
def replay(u,a):
    g,c,p,s,o=factors(u)
    assert a in ('R0','R100')
    with TemporaryDirectory(dir=OUT) as td:
        td=Path(td)
        original=CACHE/(u+'-P')/'resume.npz'
        f=td/'resume.npz'
        shutil.copyfile(original,f)
        assert digest(original)==digest(f)
        S=state(s)
        meta,h=restore(f,S)
        assert meta['name']==u+'-P' and len(h)==128
        real=readj(OUT/(u+'-'+a)/'curve.json')
        assert real[:128]==h
        b,y,batches=make_batch(u,1,int(a[1:]))
        r=advance(S,*batch(b,y,batches[0]),129,512)
        assert ids(S)==real[128]['state']
        for k in ['loss','gn','lr','batch','step']:assert r[k]==real[128][k]
    return dict(unit=u,arm=a,step=129,state_equal=True,record_equal=True,seconds=r['seconds'])
if __name__=='__main__':
    u=unit(*grid()[0])
    print(replay(u,sys.argv[1]))
    write(REP/('recovery-'+sys.argv[1]+'.json'),dict(unit=u,arm=sys.argv[1],previous=128,replayed=129,state_equal=True,record_equal=True))
