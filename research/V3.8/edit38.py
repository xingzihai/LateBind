"""Post-hoc 3800 diagnostic on the same 32 TRAINING mothers. No held-out templates."""
from probe38 import *
from data38 import make as wording,TRAIN,DEV

def run(folder,out):
    m=load(folder,'cpu')
    c=codec('data')
    tasks=narrow()
    out.mkdir(exist_ok=False,parents=True)
    for edit in ['original','rename','familiar','dev0','dev1']:
        changed=[]
        for j,r in enumerate(tasks):
            i=j//2
            family=i//4%4
            style=TRAIN[family]
            if edit=='familiar':style=TRAIN[(family+1)%4]
            if edit.startswith('dev'):style=DEV[int(edit[-1])]
            task=wording(r['rule'],i,int(edit=='rename'),r['version'],style)
            assert (task==r['task'])==(edit=='original')
            changed.append(dict(r,task=task))
        preds=generate(m,c,changed,2.)
        for r,p in zip(changed,preds):p['prompt']=r['task']
        write(out/f'narrow-{edit}.jsonl',preds)
if __name__=='__main__':run(P(sys.argv[1]),P(sys.argv[2]))
