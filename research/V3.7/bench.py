import random,time
from predict import *
sys.path.insert(0,str(OLD))
from perf36 import serve,fixed

def benchmark(g,s,k,out):
    d=P('../study36')/('S'+g+str(s)[-2:])/f'seed-{s}'
    m=load(d,k,'cuda')
    f=out/f'{g}-{s}-{k}.jsonl'
    h=sha(d/(k+'.pt'))
    c=codec('data')
    req=list(rows('novel34.jsonl'))
    if k=='S':
        x=torch.tensor([c.prompt(req[0])],device='cuda')
        logits=m(x);m.skip_plan=True
        assert torch.equal(logits,m(x))
    def trial(n,mode,rep,stream=None):
        torch.cuda.reset_peak_memory_stats()
        if stream is None:
            prompts=[c.prompt(r) for r in req]
            # Matched 26-position prefixes. Preserve SEP, signature and GO.
            ids=[p[:18]+p[-8:] for p in prompts]
            x=torch.tensor(ids[:n],device='cuda')
            z=fixed(m,x,48)
        else:
            z=serve(m,c,[req[i] for i in stream],n,mode!='wave')
            for a,i in zip(z['answers'],stream,strict=True):a['task_index']=i
        if rep>=0:
            print(json.dumps(dict(seed=s,group=g,arm=k,mode=mode,batch=n,rep=rep,
                peak=torch.cuda.max_memory_allocated(),sha256=h,**z),separators=(',',':')),file=fp,flush=True)
    if f.exists():return
    with f.with_suffix('.part').open('w') as fp:
        for n in [128,32,1]:
            for rep in range(-2,6):trial(n,'fixed',rep)
            base=list(range(128))
            trial(n,'wave',-1,base[:n])
            for rep in range(6 if n==128 else (3 if n==32 else 1)):
                trial(n,'wave',rep,base)
                if n>1:
                    trial(n,'finite',rep,base*2)
                    ids=base*2
                    random.Random(37191+rep).shuffle(ids)
                    trial(n,'random',rep,ids)
            for rep in range(2 if n>1 else 1):
                ids=base*(16 if n>1 else 3)
                random.Random(37701+rep).shuffle(ids)
                trial(n,'long',rep,ids)
    f.with_suffix('.part').rename(f)
    print(f,flush=True)

if __name__=='__main__':
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    dest=P('perf');dest.mkdir(exist_ok=True)
    with torch.inference_mode():
        for s in range(2711,2714):
            for k in ['transformer','Taux','S','late']:benchmark('M',s,k,dest)
        benchmark('F',2713,'Taux',dest)
