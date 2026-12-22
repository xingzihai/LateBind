"""A plumbing check, not an evaluation. Never mix with the pilot checkpoint."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import RUN, read, write
from net import init,objective,np
from pilot import adam
from pack import question
from decode import Codec,prompt,generate,Cache
from tokenizer import END

def run():
    codec=Codec.load()
    pairs=list(read(RUN/'scenes-train.jsonl'))[:8]
    data=[question(codec,r['text'],[r['qa'][0]]) for r in pairs]
    prompts=[prompt(codec,r['text'],r['qa'][0][0])[0] for r in pairs]
    gold=[r['qa'][0][1] for r in pairs]
    batch=np.zeros((len(pairs),max(len(x) for x,y in data),3),np.int32)
    batch[:,:,1]=-1
    for j,(x,y) in enumerate(data):
        batch[j,:len(x),0]=x
        batch[j,:len(y),1]=y
    w=init('read',11)
    m,v=[{k:np.zeros_like(p) for k,p in w.items()} for _ in range(2)]
    history=[]
    for i in range(1,161):
        loss,n,hits,g=objective(w,'read',batch)
        adam(w,m,v,g,n,i,.001)
        if i==1 or i%10==0:
            answers=generate(w,'read',codec,prompts,limit=10)
            correct=sum(a==b for a,b in zip(answers,gold))
            # Check termination separately after the exact gold prefix.
            ends=Cache(w,'read',[x+codec.encode(y) for x,y in zip(prompts,gold)])
            terminated=int((ends.logits.argmax(-1)==END).sum())
            history.append(dict(step=i,free_correct=correct,end_after_gold=terminated,
                                examples=len(gold),before_update_nll=loss/n))
            print(history[-1],flush=True)
            if correct==terminated==len(gold) and loss/n<.1: break
    write(RUN/'overfit.json',history)
    assert correct==terminated==len(gold)
if __name__=='__main__': run()
