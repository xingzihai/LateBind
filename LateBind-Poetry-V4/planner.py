"""Four-stage recurrent latent plan. Planner tensors live in unused embedding rows."""
from concepts import *
from verse import Verse,load3,structure
from functools import lru_cache
FNUM=len(FIELDS)
SLICES=[(7660,7899),(8016,8131)] # 354 rows
def unpack(w):
    return (w[:128],w[128:192].reshape(128,128),w[192:226].reshape(68,128),w[226:])
def pack(m):return torch.cat([m.emb.weight[a:b] for a,b in SLICES])
@lru_cache(None)
def slots(name):
    k=torch.tensor([s[-1] for s in layout(name)])
    return k,torch.tensor([int((k==j).nonzero()[0]) for j in range(4)])
def features(fi,topic,mood,anchors,opening,sem):
    n=topic.size(0)
    carry=LOOK[opening].sum(1)
    clues=LOOK[anchors]
    f=torch.zeros(n,4,256)
    f[:,:,:68]=carry[:,None,:].clamp(max=2)
    f[:,:,68:136]=clues
    f[:,:,136:204]=clues.sum(1)[:,None,:].clamp(max=2)*.55
    mask=topic>0
    f[mask,:,(topic[mask]-7940)]=f[mask,:,(topic[mask]-7940)]+2.4
    f[torch.arange(n),:,204+fi]=1
    f[:,:,217:221]=torch.eye(4)
    mask=mood>0
    f[mask,:,221+mood[mask]-7960]=1
    f[:,:,225:255]=sem[opening].sum(1)[:,None,:]*.16
    f[:,:,255]=1
    return f
def forecast(w,feat):
    enter,transition,readout,head=unpack(w)
    z=F.linear(feat,enter);h=0;seq=[]
    for j in range(4):
        h=torch.tanh(z[:,j]+(F.linear(h,transition) if j else 0))
        seq.append(h)
    states=torch.stack(seq,1)
    return states,F.linear(states,readout)
def semantic(m):
    z=F.normalize(m.scene(m.emb.weight)[:,:30],dim=1)*5.48
    z=z.detach().clone();z[0]=0
    return z
def dataset():
    db=corpus()['train']
    out=[]
    for j,(name,ts) in enumerate(db.items()):
        y=torch.tensor([ids(s) for s in ts])
        steps=stage_ids(name)
        bag=torch.stack([LOOK[y[:,idx]].sum(1) for idx in steps],dim=1)
        pool=torch.stack([F.pad(y[:,idx],(0,28-len(idx))) for idx in steps],dim=1)
        opening=F.pad(y[:,:FORMS[name][0][0]],(0,7-FORMS[name][0][0]))
        topic=bag.sum(1)[:,:10];hi,tag=topic.max(1);tag=(7940+tag)*(hi>=2)
        moodlist=list(MOODS.values());md=torch.zeros(8192,4)
        for r,chars in enumerate(moodlist):md[ids(chars),r]=1
        hi,mm=md[y].sum(1).max(1)
        out.append([torch.full((len(y),),j),tag,(7960+mm)*(hi>=2),pool,opening,bag])
    return [torch.cat(field) for field in zip(*out)]
if __name__=='__main__':
    import time
    torch.set_num_threads(4);torch.manual_seed(4128)
    d=dataset();m=load3();sem=semantic(m);n=256
    print('train works',len(d[0]),'parameters',sum(p.numel() for p in m.parameters()),flush=True)
    w=torch.nn.Parameter(torch.randn(354,256)*.065)
    with torch.no_grad():w[226:].normal_(0,.002)
    opt=torch.optim.AdamW([w],lr=.005,weight_decay=.008)
    t0=time.monotonic()
    for step in range(1600):
        idx=torch.randint(len(d[0]),(n,))
        a,b,c,p,r,y=[z[idx] for z in d]
        g=torch.rand_like(p.float()).masked_fill_(p==0,-1).argmax(-1,keepdim=True)
        ex=p.gather(-1,g).squeeze(-1)*(torch.rand(n,4)<.36)
        ex[torch.rand(n)<.52]=0
        b=b*(torch.rand(n)<.49);c=c*(torch.rand(n)<.35)
        known=(torch.rand(n)<.65)
        f=features(a,b,c,ex,r*known[:,None],sem)
        h,score=forecast(w,f)
        loss=F.binary_cross_entropy_with_logits(score,(y>0).float(),reduction='none')
        mask=torch.ones(n,4);mask[known,0]=.15
        loss=(loss.mean(2)*mask).sum()/mask.sum()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step==1199:opt.param_groups[0]['lr']=.001
        if (step+1)%200==0:print(step+1,round(loss.item(),5),time.monotonic()-t0,flush=True)
    torch.save(w.detach(),'initial-plan.pt')
