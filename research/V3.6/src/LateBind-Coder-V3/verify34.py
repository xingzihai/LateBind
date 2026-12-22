"""Verify weights and independently regenerate the paired sampling log with no GPU."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import torch
from compare_runs import check_arm,steps
from pair import schedule,sha,kinds,V2
from train36 import HERE,batches


def check(root,tag):
    folder=root/tag
    state=check_arm(folder)
    cfg=state['options']
    assert cfg['pack']==sha(root/'data/manifest.json')
    for name,h in cfg['code'].items():
        assert sha((V2 if name in ['train.py','model.py'] else HERE)/name)==h,name
    records=steps(folder)
    assert len(records)==state['i']
    for arm in cfg['arms'][2:]:
        base=torch.load(folder/(arm+'.pt'),map_location='cpu',weights_only=True)
        snap=torch.load(folder/f"snapshot-{state['seen']}.pt",map_location='cpu',weights_only=True)
        assert sum(t.numel() for t in base.values())==7137920
        assert all(torch.isfinite(t).all() for t in base.values())
        torch.testing.assert_close(base,snap[arm],atol=0,rtol=0)
        torch.testing.assert_close(base,state[arm],atol=0,rtol=0)
    for k in cfg['arms']:
        for layer in state[k+'-opt']['state'].values():
            assert layer['step'].item()==state['i']
            assert torch.isfinite(layer['exp_avg']).all() and torch.isfinite(layer['exp_avg_sq']).all()
    get=batches(root/'data',cfg['seed'],cfg['batch_tokens'])
    seen=answers=0
    usage=Counter()
    snapshots=[]
    max_ulp=0
    lr_roundoff=0
    for i,row in enumerate(records):
        src,x,y,targets=get(i)
        before=seen
        seen+=int(x.count_nonzero())
        answers+=int((y!=-100).sum())
        assert src==row['source'] and seen==row['seen'] and answers==row['answers']
        expected_lr=schedule(cfg['lr'],seen,cfg['tokens'])
        # Local Python 3.12 and trainer Python 3.14 use different libm builds.
        # Also run --native-lr on the training host with zero tolerance.
        delta=abs(row['lr']-expected_lr)/math.ulp(expected_lr)
        max_ulp=max(max_ulp,delta)
        lr_roundoff+=int(delta>0)
        assert delta<=8
        expected=hashlib.sha256(json.dumps([x.tolist(),y.tolist(),targets.tolist()],separators=(',',':')).encode()).hexdigest()
        assert row['batch_id']==expected and row['step']==i+1
        usage[src]+=seen-before
        if seen//cfg['interval']!=before//cfg['interval'] or seen>=cfg['tokens']:
            snapshots.append(seen)
    assert sorted(int(p.stem.split('-')[1]) for p in folder.glob('snapshot-*.pt'))==snapshots
    assert before<cfg['tokens']<=seen and answers==state['answers']
    print(tag,len(records),seen,answers,dict(usage),flush=True)
    return dict(steps=len(records),seen=seen,answers=answers,sources=usage,snapshots=snapshots,
                local_lr_max_ulp=max_ulp,local_lr_roundoff=lr_roundoff)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('tags',nargs='+')
    p.add_argument('--native-lr',action='store_true')
    a=p.parse_args()
    torch.set_num_threads(3)
    for tag in a.tags:
        if a.native_lr:
            folder=a.root/tag
            cfg=json.loads((folder/'settings.json').read_text())
            seq=steps(folder)
            assert seq[-1]['seen']>=cfg['tokens']
            assert all(r['lr']==schedule(cfg['lr'],r['seen'],cfg['tokens']) for r in seq)
            print(tag,'exact native learning rates',len(seq))
            continue
        report=check(a.root,tag)
        (a.root/(tag+'-verified.json')).write_text(json.dumps(report,indent=2))

