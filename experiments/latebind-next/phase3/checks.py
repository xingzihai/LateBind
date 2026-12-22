import tempfile
from fit3 import *
from address import check
from net import encode
from metrics3 import checks
def run():
    checks()
    c=prepare('char')
    d=get('train')
    rows=train_rows(d,'B')
    b,y=pack(c,rows[:64])
    assert ((y>=2)&(y<b[1][:,None])).all()
    assert all(extract(r[0],*xy)==r[2] and xy[1]==xy[0]+1 for r,xy in zip(rows,y))
    assert (b[0][::2,:41]==b[0][1::2,:41]).all()
    results={}
    for mode in ['read','multi','attention']:
        for off in ['mean','next']:
            results[mode+'-'+off]=check(mode,off)
        w=init(f'{mode}-next-B-11-331')
        x=b[0][:4]
        h=encode(w,mode,x,np.zeros_like(x))[0]
        end=b[1][0]+1
        assert np.array_equal(h[::2,:end],h[1::2,:end])
        b1=(np.pad(b[0][:4],((0,0),(0,9)),constant_values=19),b[1][:4],b[2][:4])
        b2=tuple(t[:4] for t in b)
        for off in ['mean','next']:
            assert objective(w,mode,b1,offset=off)==objective(w,mode,b2,offset=off)
            assert all((2<=s<=e<l and e-s<10) or s==e<2 for (s,e),l in zip(objective(w,mode,b1,offset=off),b1[1]))
    name=MAIN[1]
    w=init(name)
    m,v=[{k:np.zeros_like(t) for k,t in w.items()} for _ in range(2)]
    ix=np.unique(b[0])
    meta=dict(name=name)
    with tempfile.TemporaryDirectory(dir=OUT) as td:
        p=Path(td)/'state.npz'
        s=step(w,m,v,b,y,'read','mean',1)
        checkpoint(p,meta,[s],ix,[w,m,v])
        step(w,m,v,b,y,'read','mean',2)
        expected=list(map(fingerprint,[w,m,v]))
        w=init(name)
        m,v=[{k:np.zeros_like(t) for k,t in w.items()} for _ in range(2)]
        assert resume(p,meta,[w,m,v])==[s]
        step(w,m,v,b,y,'read','mean',2)
        assert list(map(fingerprint,[w,m,v]))==expected
    write(REP/'checks.json',dict(grad=results,resume_step2=expected,causal=True,padding=True,scorer=True,labels=128))
    print(results)
if __name__=='__main__': run()
