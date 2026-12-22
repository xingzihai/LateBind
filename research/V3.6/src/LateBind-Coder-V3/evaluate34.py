"""Single greedy completion per task, raw token log plus reversible decoding."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import torch
from pair import kinds,sha
from binding32 import codec
from plan34 import model
from infer import greedy


def rows(p):
    return list(map(json.loads,p.read_text().splitlines()))


def load(folder,kind,device='cuda',snapshot=None):
    conf=json.loads((folder/'settings.json').read_text())
    assert conf['code']['binding32.py']==sha(Path(__file__).with_name('binding32.py'))
    assert conf['code']['plan34.py']==sha(Path(__file__).with_name('plan34.py'))
    net=model(kind)
    if snapshot:
        state=torch.load(snapshot,weights_only=True,map_location='cpu')[kind]
    else:
        file=folder/(kind+'.pt')
        summary=json.loads((folder/'summary.json').read_text())
        assert sha(file)==summary['sha256'][file.name]
        state=torch.load(file,weights_only=True,map_location='cpu')
    net.load_state_dict(state,strict=True)
    assert sum(p.numel() for p in net.parameters() if p.requires_grad)==7137920
    assert all(torch.isfinite(p).all() for p in net.parameters())
    return net.to(device).eval()


def run(nets,c,examples):
    groups=defaultdict(list)
    outputs=[]
    for r in examples:
        prompt=c.prompt(r)
        groups[len(prompt)].append((len(outputs),prompt))
        outputs.append(dict(id=r['id'],split=r.get('change',r['split']),task=r['task'],sig=r['sig']))
    for kind,net in nets.items():
        if hasattr(net,'trace'):
            net.trace=True
        for bucket in groups.values():
            for i in range(0,len(bucket),64):
                group=bucket[i:i+64]
                pred=greedy(net,[p for _,p in group],limit=128)
                traced=getattr(net,'trace',False) and not net.skip_plan
                if traced:
                    plans=net.plan_logits.argmax(-1).tolist()
                for idx,((j,_),(tokens,eos)) in enumerate(zip(group,pred,strict=True)):
                    sig=outputs[j]['sig']
                    outputs[j][kind]=dict(code=sig+'\n'+c.decode(tokens,sig),tokens=tokens,eos=eos,
                                         symbolic=c.decode(tokens,sig,symbolic=True))
                    if traced:
                        outputs[j][kind]['plan']=plans[idx]
    return outputs


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('run')
    p.add_argument('suites',nargs='+')
    p.add_argument('--device',default='cuda')
    p.add_argument('--snapshot',type=Path)
    args=p.parse_args()
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    folder=args.root/args.run
    c=codec(args.root/'data')
    assert json.loads((folder/'settings.json').read_text())['pack']==sha(args.root/'data/manifest.json')
    labels=json.loads((folder/'settings.json').read_text())['arms']
    nets={k:load(folder,k,args.device,args.snapshot) for k in labels}
    for label in args.suites:
        suite=args.root/(label+'.jsonl')
        tag=args.snapshot.stem if args.snapshot else args.run
        outputs=run(nets,c,rows(suite))
        path=args.root/(tag+'-'+label+'.jsonl')
        with path.open('x') as f:
            for r in outputs:
                print(json.dumps(r),file=f)
        print(path,len(outputs),sha(path),flush=True)


if __name__=='__main__':
    main()
