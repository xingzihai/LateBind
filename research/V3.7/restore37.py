"""Verify a Release ZIP and load a single arm on CPU from a clean checkout."""
from common import *
from predict import make,generate,codec
from io import BytesIO
from zipfile import ZipFile
import torch

def check(file,arm):
    torch.set_num_threads(2)
    m,=[r for r in read(HERE/'assets_manifest.json') if r['name']==file.name]
    assert file.stat().st_size==m['bytes'] and sha(file)==m['sha256']
    job=m['job']
    root=HERE/'supplement'/job.replace('F1','P1') if job.startswith('F1') else HERE/'runs'/job
    settings=read(root/'settings.json')
    assert arm in settings['arms'] and m['members']==read(root/'summary.json')['sha256']
    with ZipFile(file) as z:
        assert sorted(z.namelist())==sorted(m['members'])
        for name,h in m['members'].items():assert hashlib.sha256(z.read(name)).hexdigest()==h
        def get(name):return torch.load(BytesIO(z.read(name)),weights_only=True,map_location='cpu')
        p=get('pair.pt')
        assert p['options']==settings
        state=get(arm+'.pt')
        torch.testing.assert_close(state,p[arm],rtol=0,atol=0)
        net=make(arm).eval()
        net.load_state_dict(state)
        opt=torch.optim.AdamW(net.parameters(),fused=True)
        opt.load_state_dict(p[arm+'-opt'])
        assert all(int(v['step'])==p['i'] for v in opt.state.values())
        assert sum(v.numel() for v in net.parameters())==7137920
    d=OLD.parent/'V3.5/received/M'
    c=codec(d/'data')
    tasks=list(rows(d/'novel34.jsonl'))[:32]
    with torch.inference_mode():pred=generate(net,c,tasks)
    folder=HERE/'supplement' if job.startswith('F1') else HERE
    expected=list(rows(folder/'scores'/f'{job}-{arm}-novel34.jsonl'))[:32]
    same=sum(x['tokens']==y['tokens'] and x['eos']==y['eos'] for x,y in zip(pred,expected,strict=True))
    print(file.name,arm,p['seen'],p['i'],'verified; first 32 CPU vs V100 exact',same)
if __name__=='__main__':check(P(sys.argv[1]),sys.argv[2])
