"""Verify complete paired checkpoints and package only the public model tensors."""
from common import *
import zipfile,torch,shutil
from compare_runs import steps
from models37 import ARMS,make

def package(d,dest,public):
    torch.set_num_threads(3)
    job=d.name
    opt=read(d/'settings.json')
    rep=read(d/'summary.json')
    assert job==opt['phase']+'-'+str(opt['seed'])
    assert opt['arms']==ARMS[opt['phase']]
    assert set(p.name for p in d.glob('*.pt'))==set(rep['sha256'])
    for name,h in rep['sha256'].items():
        assert name.endswith('.pt') and P(name).name==name and not (d/name).is_symlink()
        assert sha(d/name)==h
    ck=torch.load(d/'pair.pt',weights_only=True,map_location='cpu')
    assert ck['options']==opt and ck['seen']==rep['seen'] and ck['i']==rep['steps']
    snap=torch.load(d/f"snapshot-{rep['seen']}.pt",map_location='cpu',weights_only=True)
    for k in opt['arms']:
        net=make(k)
        state=torch.load(d/(k+'.pt'),map_location='cpu',weights_only=True)
        net.load_state_dict(state)
        for t in (ck,snap):torch.testing.assert_close(state,t[k],rtol=0,atol=0)
        assert all(torch.isfinite(p).all() for p in net.parameters())
        adam=torch.optim.AdamW(net.parameters(),fused=True)
        adam.load_state_dict(ck[k+'-opt'])
        assert len(adam.state)==len(list(net.parameters()))
        assert all(int(v['step'])==rep['steps'] for v in adam.state.values())
    assert len(steps(d))==rep['steps']
    public.mkdir(exist_ok=True,parents=True)
    for file in [d/'settings.json',d/'summary.json',*d.glob('steps*.jsonl')]:
        shutil.copyfile(file,public/file.name)
    dest.mkdir(exist_ok=True)
    p=dest/f'V37-{job}.zip'
    if not p.exists():
        with zipfile.ZipFile(p.with_suffix('.part'),'x',compression=zipfile.ZIP_STORED) as z:
            for name in sorted(rep['sha256']):z.write(d/name,name)
        p.with_suffix('.part').rename(p)
    with zipfile.ZipFile(p) as z:
        assert set(z.namelist())==set(rep['sha256'])
        for name,h in rep['sha256'].items():assert hashlib.sha256(z.read(name)).hexdigest()==h
    dump(dest/(job+'.json'),dict(job=job,name=p.name,bytes=p.stat().st_size,sha256=sha(p),members=rep['sha256']))
    print('verified',p,flush=True)
if __name__=='__main__':
    root,dest=map(P,sys.argv[1:])
    for d in sorted(root.iterdir()):
        if (d/'summary.json').exists() and not (dest/(d.name+'.json')).exists():package(d,dest,P('runs')/d.name)
    dump('assets_manifest.json',[read(p) for p in sorted(dest.glob('*.json'))])
