"""Verify a private endpoint and AdamW state, then reproduce the archived raw generation."""
from probe38 import narrow
from run38 import *

def main(job,device):
    folder=P('jobs')/job
    meta=read(folder/'summary.json')
    for name,digest in meta['hashes'].items():assert sha(folder/name)==digest
    ck=torch.load(folder/'resume.pt',weights_only=True,map_location='cpu')
    end=torch.load(folder/'end.pt',weights_only=True,map_location='cpu')
    for key in ('seen','answers','new','trajectory','cfg'):assert ck[key]==meta[key]
    assert ck['i']==meta['steps'] and ck['scale']==1. and ck['seen']>=ck['cfg']['budget']
    assert ck['weights'].keys()==end.keys()
    assert all(torch.equal(v,ck['weights'][name]) for name,v in end.items())
    k=meta['cfg']['arm']
    model=make(k,meta['cfg']['seed'],device).eval()
    model.load_state_dict(ck['weights'])
    opt=optimizer(model)
    opt.load_state_dict(ck['optimizer'])
    assert all(int(opt.state[p]['step'])==ck['i'] for p in model.parameters())
    torch.set_rng_state(ck['rng'])
    random.setstate(ck['python'])
    if device=='cuda':torch.cuda.set_rng_state(ck['cuda_rng'])
    generated=generate(model,codec('data'),narrow(),ck['next_g'])
    original=list(rows(P('outputs')/job/'narrow-normal.jsonl'))
    assert len(generated)==len(original)==64
    matches=sum(x==y for x,y in zip(generated,original,strict=True))
    result=dict(job=job,device=device,torch=str(torch.__version__),sha256=meta['hashes'],steps=ck['i'],
          optimizer_verified=True,identical_weights=True,matching_generations=matches,total=64)
    dump('restored-'+job+'-'+device+'.json',result)
    print(result)
    if device=='cuda':assert generated==original
if __name__=='__main__':main(*sys.argv[1:])
