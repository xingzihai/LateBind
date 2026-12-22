"""Teacher-forced scope controls. No injected signals in free evaluation."""
import csv
from predict import *

def decompose(m,x,p):
    h=m.emb(x)
    for i,b in enumerate(m.blocks):
        h=b(h)
        if i==1:mem=m.slots(h,(x==2).long().argmax(1),(x==3).long().argmax(1))
    return h[torch.arange(len(x)),p].unsqueeze(1),mem

@torch.inference_mode()
def test(net,tasks,codec):
    results=[]
    for n in range(0,len(tasks),32):
        g=tasks[n:n+32]
        prompts=[];tokens=[]
        for i,q in enumerate(g):
            a,b=[codec.encode(r['body'],names(q['sig']))+[4] for r in (q,g[i^1])]
            j=next(j for j,(x,y) in enumerate(zip(a,b)) if x!=y)
            tokens.append([a[j],b[j]])
            prompts.append(torch.tensor(codec.prompt(q)+a[:j]))
        x=pad_sequence(prompts,batch_first=True)
        p=torch.tensor([len(t)-1 for t in prompts])
        h,m=decompose(net,x,p)
        t=torch.tensor(tokens);ix=torch.arange(len(g))
        native=net(x)[ix,p]
        for action in ['native','off','opposite','renamed','unrelated','swap_prompt','swap_signature','opposite_hidden']:
            slot=m.clone()
            state=h
            if action=='opposite_hidden':state=h[ix^1]
            if action=='opposite':slot=m[ix^1]
            if action=='renamed':slot=m[ix^2]
            if action=='unrelated':slot=m[ix^8]
            if action=='swap_prompt':slot[:,:,:2]=m[ix^1,:,:2]
            if action=='swap_signature':slot[:,:,4:]=m[ix^1,:,4:]
            delta=net.read(net.final(state),slot) if action!='off' else torch.zeros_like(state)
            z=F.linear(net.final(state+delta),net.emb.weight)[:,0]
            if action=='native':torch.testing.assert_close(z,native,rtol=1e-4,atol=5e-5)
            for i,q in enumerate(g):
                a,b=t[i]
                results.append(dict(id=q['id'],action=action,margin=float(z[i,a]-z[i,b]),top=int(z[i].argmax()),
                    right=int(a),wrong=int(b),native_top=int(native[i].argmax()),
                    native_margin=float(native[i,a]-native[i,b])))
    return results

if __name__=='__main__':
    torch.set_num_threads(3)
    root,sets=map(P,sys.argv[1:])
    dev=list(rows(sets/'dev.jsonl'))
    c=codec(sets.parent/'data')
    with open('intervention.csv','w') as out:
        w=None
        for seed in range(3711,3714):
            for phase,k in [('P1','S'),('P1','base'),('mix','LD'),('mix','LV'),('mix','LN')]:
                d=root/f'{phase}-{seed}'
                if not (d/'summary.json').exists():continue
                for r in test(load(d,k,'cpu'),dev,c):
                    row=dict(seed=seed,arm=k,**r)
                    if w is None:w=csv.DictWriter(out,fieldnames=list(row),lineterminator='\n');w.writeheader()
                    w.writerow(row)
