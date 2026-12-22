from predict import *
from compare_runs import steps

def weights(root):
    paths={}
    for phase,kinds in ARMS.items():
        for seed in range(3711,3714):
            d=root/f'{phase}-{seed}'
            rep=read(d/'summary.json')
            assert rep['seen']>=(100000000 if phase=='P1' else 40000000)
            for k in kinds:
                p=d/(k+'.pt')
                assert sha(p)==rep['sha256'][p.name]
                if phase!='P1':paths[f'{phase}-{seed}-{k}']=sha(p)
    return paths

@torch.inference_mode()
def main(mode):
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    c=codec('data')
    dest=P('raw')
    dest.mkdir(exist_ok=True)
    root=P('runs')
    if mode=='confirm':
        seal=read(HERE/'seal.json')
        assert seal['weights']==weights(root) and seal['confirm']==sha('confirm.jsonl')
        for s,h in seal['scripts'].items():assert sha(HERE/s)==h
        tasks=list(rows(P('confirm.jsonl')))
        for key in sorted(seal['weights']):
            job,k=key.rsplit('-',1)
            p=dest/(key+'-confirm.jsonl')
            if p.exists():
                assert len(list(rows(p)))==2048
                continue
            evaluate(load(root/job,k,'cuda'),c,tasks,p)
        return
    assert mode=='dev'
    assert sha('dev.jsonl')==read(HERE/'splits.json')['dev']['sha256']
    dev=list(rows('dev.jsonl'));novel=list(rows('novel34.jsonl'))
    for phase,kinds in ARMS.items():
        for seed in range(3711,3714):
            d=root/f'{phase}-{seed}'
            if not (d/'summary.json').exists():continue
            for k in kinds:
                key=f'{phase}-{seed}-{k}'
                net=load(d,k,'cuda')
                for label,tasks in [('novel34',novel),('dev',dev)]:
                    p=dest/(key+'-'+label+'.jsonl')
                    if not p.exists():evaluate(net,c,tasks,p)
                if phase=='P1':
                    snaps=sorted(d.glob('snapshot-*.pt'),key=lambda p:int(p.stem[9:]))
                    assert len(snaps)==5
                    ce=[select(load(d,k,'cuda',snap),c,dev) for snap in snaps]
                    best=ce.index(min(ce))
                    dump(dest/(key+'.json'),dict(ce=ce,selected=(best+1)*20,sha256=sha(snaps[best])))
                    for i,snap in enumerate(snaps[:-1]):
                        p=dest/f'{key}-{(i+1)*20}-novel34.jsonl'
                        if not p.exists():evaluate(load(d,k,'cuda',snap),c,novel,p)
                elif k[1] in 'DVN':
                    p=dest/(key+'-train.jsonl')
                    if not p.exists():evaluate(net,c,list(rows('train.jsonl'))[:256],p)
if __name__=='__main__':main(sys.argv[1])
