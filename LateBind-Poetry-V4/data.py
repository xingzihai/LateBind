from network import *
import argparse,time,os,csv,math
def tag(t,groups):
    scores=[sum(v in chars for v in t) for chars in groups.values()]
    return scores.index(max(scores)) if max(scores)>=2 else -1
def banks():
    db=corpus()
    chars=json.loads(Path('training-rhyme.json').read_text())
    out={}
    for name,values in db['train'].items():
        if name=='五言四句':
            old=np.load('replay.npz')['x']
            values=values*5+[''.join(VOC[c] for c in row) for row in old]
        layout_=layout(name)
        stages=[[i for i,k in enumerate(layout_) if k[5]==s and k[2]] for s in range(4)]
        pos=[i for i,k in enumerate(layout_) if k[2]==1 and k[4]>=0]
        labels=[]
        for t in values:
            a,b=tag(t,THEMES),tag(t,MOODS)
            rh=[chars.get(t[i],0) for i in pos] if name.startswith(('七言','五言')) else []
            r=collections.Counter(i for i in rh if i).most_common(1)
            labels.append([7940+a if a>=0 else 0,7960+b if b>=0 else 0,7979+r[0][0] if r else 0])
        out[name]=(torch.tensor([ids(t) for t in values]),torch.tensor(labels),stages)
    valid={k:torch.tensor([ids(t) for t in v[:min(len(v),max(4,540//len(layout(k))))]]) for k,v in db['val'].items()}
    return out,valid
def minibatch(name,bank,n):
    texts,labels,stages=bank
    idx=torch.randint(len(texts),(n,))
    y=texts[idx]
    a=labels[idx]*(torch.rand(n,3)<torch.tensor([.78,.7,.64]))
    b=torch.stack([y[torch.arange(n),torch.tensor(stage)[torch.randint(len(stage),(n,))]] for stage in stages],dim=1)
    b*=torch.rand(n,4)<.55
    a=torch.cat([a,b],1)
    a[torch.rand(n)<.30]=0
    c=tensorize(name,a)
    return y,c
@torch.no_grad()
def evaluate(m,valid):
    m.eval()
    sums=np.zeros(6)
    for name,x in valid.items():
        out,_=m(prefix(x),neutral(name,len(x)))
        mask=(x!=I['，'])&(x!=I['。'])
        losses=F.cross_entropy(out.flatten(0,1),x.flatten(),reduction='none').view(x.shape)
        sums+=[losses.sum().item(),x.numel(),losses[mask].sum().item(),mask.sum().item(),((out.argmax(2)==x)&mask).sum().item(),((out.argmax(2)==x)&~mask).sum().item()]
    return [float(sums[0]/sums[1]),float(sums[2]/sums[3]),float(sums[4]/sums[3]),float(sums[5]/(sums[1]-sums[3]))]
