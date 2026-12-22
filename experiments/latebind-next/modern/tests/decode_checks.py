import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from decode import *
from net import init,encode

c=Codec.load()
prompts=[prompt(c,'甲乙在杭州。','乙在哪里？')[0],prompt(c,'甲在乙与丙之间。'*8,'谁在中间？')[0]]
for mode in CFG['models']:
    w=init(mode,11)
    seqs=[list(x) for x in prompts]
    cache=Cache(w,mode,seqs)
    reserved=Cache(w,mode,seqs) if mode=="attention" else None
    if reserved: reserved.reserve_attention(cache.pos+6)
    peak=0
    for j in range(6):
        for b,x in enumerate(seqs):
            data=np.array([x])
            ref=encode(w,mode,data,np.zeros_like(data))[0][0,-1]@w['E'].T
            err=float(np.max(abs(cache.logits[b]-ref)))
            peak=max(peak,err)
            assert err<1e-4,(mode,b,j,err)
        ids=[777+j,111+j]
        cache.step(ids)
        if reserved:
            assert np.max(abs(cache.logits-reserved.step(ids)))<1e-4
        for seq,i in zip(seqs,ids):seq.append(i)
    print(mode,peak)
