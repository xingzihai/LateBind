"""Greedy evaluation. Saves raw tokens before any grading."""
import time
from common import *
from models37 import *
from binding32 import codec,names
from speed import select_active
from ragged34 import prefill_many,step_many
from torch.nn.utils.rnn import pad_sequence
from collections import defaultdict

def load(directory,arm,device,snapshot=None):
    path=snapshot or directory/(arm+'.pt')
    assert sha(path)==read(directory/'summary.json')['sha256'][path.name]
    state=torch.load(path,map_location='cpu',weights_only=True)
    net=make(arm)
    net.load_state_dict(state[arm] if snapshot else state)
    assert all(torch.isfinite(t).all() for t in net.parameters())
    return net.eval().to(device)

def generate(m,c,tasks):
    prompts=[c.prompt(r) for r in tasks]
    logits,state=prefill_many(m,prompts)
    live=list(range(len(tasks)))
    out=[dict(tokens=[],eos=False,id=r['id'],split=r['split']) for r in tasks]
    for step in range(128):
        ids=logits.argmax(1)
        keep=[]
        for i,(ix,t) in enumerate(zip(live,ids.tolist(),strict=True)):
            if t==4:out[ix]['eos']=True
            else:
                out[ix]['tokens'].append(t)
                keep.append(i)
        if not keep or step==127:break
        if len(keep)!=len(live):
            select_active(state,keep)
            ids=ids[keep]
            live=[live[i] for i in keep]
        logits=step_many(m,ids,state)
    for r,q in zip(out,tasks):r['code']=q['sig']+'\n'+c.decode(r['tokens'],q['sig'])
    return out

def probe(m,c,tasks,out):
    # Both candidates use the same prompt and canonical variable names.
    seq=[];offset=[];diff=[]
    for j,r in enumerate(tasks):
        for z in (r,tasks[j^1]):
            a,p=c.pair(dict(r,body=z['body']))
            seq.append(torch.tensor(a))
            offset.append(p)
        k=next(i for i,(x,y) in enumerate(zip(seq[-2].tolist(),seq[-1].tolist())) if x!=y)
        assert k>=p
        diff.append(k)
    ids=pad_sequence(seq,batch_first=True).to(m.emb.weight.device)
    if isinstance(m,CommonHead):m.trace=True
    logits=m(ids[:,:-1])
    ce=F.cross_entropy(logits.transpose(1,2),ids[:,1:],reduction='none')
    for i,r in enumerate(out):
        j=i*2;k=diff[i]
        ll=[-ce[l,offset[l]-1:len(seq[l])-1].mean().item() for l in (j,j+1)]
        a,b=seq[j][k].item(),seq[j+1][k].item()
        score=logits[j,k-1]
        r.update(ll=ll,margin=(score[a]-score[b]).item(),symbols=[a,b],position=k-offset[j],top=int(score.argmax()))
        if isinstance(m,CommonHead):r['version_logits']=m.version[j].tolist()
    if isinstance(m,CommonHead):m.trace=False

@torch.inference_mode()
def evaluate(m,c,tasks,dest):
    if dest.exists():raise FileExistsError(dest)
    out=[]
    for i in range(0,len(tasks),32):
        part=tasks[i:i+32]
        ans=generate(m,c,part)
        if 'version' in part[0]:probe(m,c,part,ans)
        out+=ans
    write(dest.with_suffix('.tmp'),out)
    dest.with_suffix('.tmp').rename(dest)
    print(dest,len(out),flush=True)

def select(m,c,tasks):
    total=n=0
    for i in range(0,len(tasks),32):
        pairs=[c.pair(t) for t in tasks[i:i+32]]
        ids=pad_sequence([torch.tensor(t) for t,_ in pairs],batch_first=True).to(m.emb.weight.device)
        target=ids[:,1:].clone()
        target[torch.arange(1,ids.size(1),device=ids.device)[None,:]<torch.tensor([p for _,p in pairs],device=ids.device)[:,None]]=-100
        target[target==0]=-100
        total+=F.cross_entropy(m(ids[:,:-1]).transpose(1,2),target,reduction='sum').item()
        n+=int((target!=-100).sum())
    return total/n

def legacy(root,sets,dest):
    dev=list(rows(sets/'dev.jsonl'));c=codec(sets.parent/'data')
    for g in 'MF':
        for s in range(2711,2714):
            for k in ['transformer','Taux','S','late','pre17']:
                d=root/(('P' if k=='pre17' else 'S')+g+str(s)[2:])/f'seed-{s}'
                p=dest/f'{g}-{s}-{k}-dev.jsonl'
                if not p.exists():evaluate(load(d,k,'cpu'),c,dev,p)

if __name__=='__main__':
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32=False
    if sys.argv[1]=='legacy':legacy(*map(P,sys.argv[2:]))
