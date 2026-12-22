"""Check ragged vs original unpadded streams on frozen weights. No candidate execution."""
from pathlib import Path
import sys,asyncio
import torch
from ragged34 import prefill_many,step_many
from speed34 import wave
from evaluate34 import load,rows
from binding32 import codec
from pair import kinds
from speed import select_active
from infer import prefill


@torch.inference_mode()
def compare(net,seqs):
    scores,state=prefill_many(net,seqs)
    separate=[prefill(net,torch.tensor([s],device=scores.device)) for s in seqs]
    for step in range(12):
        ref=torch.cat([part[0] for part in separate])
        torch.testing.assert_close(scores,ref,rtol=2e-5,atol=3e-4)
        if step in (2,6):
            keep=list(reversed(range(1,len(separate))))
            select_active(state,keep)
            separate=[separate[i] for i in keep]
            scores=scores[keep]
        tok=scores.argmax(1)
        scores=step_many(net,tok,state)
        separate=[(net.stream(tok[i:i+1],cache),cache) for i,(_,cache) in enumerate(separate)]


async def main(d,snapshot,device):
    c=codec(d/'data')
    records=rows(d/'novel34.jsonl')
    inputs=sorted([c.prompt(r) for r in records],key=len)
    varied=[inputs[0],inputs[10],inputs[60],inputs[-1],inputs[-3]]
    src=d/((snapshot.stem if snapshot else 'long')+'-novel34.jsonl')
    gold=rows(src)
    for kind in kinds:
        net=load(d/'long',kind,device,snapshot)
        compare(net,varied)
        out=await wave(net,records,c,128,record=True,mixed=True)
        same=sum(a['tokens']==b[kind]['tokens'] and a['eos']==b[kind]['eos']
                 for a,b in zip(out['answers'],gold,strict=True))
        print(kind,'individual logits OK, equal to original bucketed completions',same,'of',len(records))


if __name__=='__main__':
    torch.set_num_threads(3)
    asyncio.run(main(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else None,'cpu'))

