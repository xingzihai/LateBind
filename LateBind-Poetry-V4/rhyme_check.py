"""Repeated draws at a fixed temperature. Bootstrap by prompt in compare.py."""
from metrics import *
import sys
@torch.inference_mode()
def run(m,version):
    prompts=json.loads(Path('prompts.json').read_text())
    records=[['首句','种子','原始输出','句式通过','同韵异字','重复双字']]
    for seed in [1751,1752,1753,1754,1755,1756,1757,1758]:
        batchout=batch(m,names[0],prompts,seed=seed)
        z=[]
        for t,w in zip(prompts,batchout):
            score=classify(w.text,names[0],set(),set())
            z.append(score[1])
            records.append([t,seed,w.text,*score[:3]])
        print(version,seed,sum(z),len(z),flush=True)
    records[1:]=sorted(records[1:],key=lambda r:(r[0],r[1]))
    print(version,'rhyme total',sum(r[4] for r in records[1:]),len(records)-1)
    write_csv(version+'-rhyme.csv',records)
if __name__=='__main__':
    torch.set_num_threads(1)
    if 'V4' not in sys.argv:run(load3(),'V3')
    if 'V3' not in sys.argv:run(load4(),'V4')
