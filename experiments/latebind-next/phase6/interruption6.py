"""Audit replays without adding duplicate optimizer updates to sample counts."""
from dev6 import *
def audit_restarts(arm):
    out=[]
    for p in sorted(OUT.glob(f'G*-{arm}/done.json')):
        n=p.parent.name
        a=readj(p)
        start=0 if arm.startswith('Q') else 128
        hist=readj(p.parent/'curve.json')
        assert len(hist)==512
        log=(OUT/(n+'.log')).read_text().splitlines()
        seen=Counter()
        for line in log:
            bits=line.split()
            if bits[:1]!=[n]:continue
            step=int(bits[1])
            assert round(hist[step-1]['loss'],5)==float(bits[2]),(n,step)
            seen[step]+=1
        expected=sorted(list(range(start+16,513,16))+([129] if start else []))
        assert sorted(seen)==expected,(n,seen)
        if a['restored']>start or max(seen.values())>1:
            out.append(dict(model=n,resumed_from=a['restored'],last_checkpoint=hist[-1]['step'],
                repeated_logged_steps=' '.join(str(i) for i,t in seen.items() if t>1),
                logged_losses_match=True,logical_steps=len(hist)))
    if out:table(arm.lower()+'-restarts.csv',out)
    print(len(out))
if __name__=='__main__':audit_restarts(sys.argv[1])
