"""Recover a locally authorized pilot snapshot in a fresh process and verify generation."""
import sys
from run38 import *
from probe38 import narrow
if __name__=='__main__':
    name=sys.argv[1]
    folder=P(sys.argv[2])
    meta=read(V/'evidence'/name/'CR/summary.json')
    weight=folder/'CR/end.pt'
    assert sha(weight)==meta['sha256']
    model=make('CR',3800,'cpu').eval()
    model.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True))
    steps=meta['steps']
    c=codec('data')
    preds=generate(model,c,narrow(),gain('CR',1.))
    samples=list(rows(V/'evidence'/name/'scored'/f'CR-gen-{steps}.jsonl'))
    for r,q in zip(preds,samples,strict=True):
        assert r=={k:q[k] for k in r}
    print(json.dumps(dict(group=name,hash=sha(weight),count=len(preds),tokens_identical=True,
                           torch=str(torch.__version__))))
