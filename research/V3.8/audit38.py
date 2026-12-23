"""Verify treatment alignment and the historical 10/16-column convention."""
from train38 import *
from stream37 import stream as oldstream
from collections import Counter

def audit():
    streams=[stream(3800,d) for d in ('D1','D0')]
    seen=new=answers=0
    sources=Counter()
    changed=0
    details=[]
    for i in range(128):
        s,x,y,ids,h=streams[0](i,seen,new)
        t,u,v,jds,h0=streams[1](i,seen,new)
        assert (s,ids)==(t,jds) and torch.equal(y,v)
        assert torch.equal(x!=0,u!=0)
        if s!='scope':assert h==h0
        sources[s]+=1
        if s=='scope':
            new+=int(x.count_nonzero())
            changed+=int((x!=u).any(1).sum())
        seen+=int(x.count_nonzero())
        answers+=int((y!=-100).sum())
        if i<2:
            go=(x[0]==3).nonzero().item()
            eos=(y[0]==4).nonzero().item()
            assert y[0,:go].eq(-100).all() and y[0,go:eos].equal(x[0,go+1:eos+1])
            details.append(dict(source=s,go=go,eos_target=eos,first_target=int(y[0,go]),batch=h))
    del streams
    for phase,n in [('O',10),('P1',16)]:
        get,_=oldstream(P('data'),3800,phase,None)
        s,x,y,tail,ids=get(0,0,0)
        assert tail.size(1)==n
        digest=hashlib.sha256(json.dumps([x.tolist(),y.tolist()],separators=(',',':')).encode()).hexdigest()
        assert digest==details[0]['batch']
        del get
    dump('alignment.json',dict(batches=128,seen=seen,answers=answers,new=new,changed=changed,
        counts=sources,samples=details,old_metadata=[10,16],network_metadata=0))
if __name__=='__main__':audit()
