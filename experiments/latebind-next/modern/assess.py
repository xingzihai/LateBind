"""Evaluate after both pilot jobs for one architecture have closed.
Never use the reference or a span position to crop an input.
"""
import argparse, json, time
from common import RUN, read, dump, write, digest
from net import objective
from decode import Codec, prompt, choose, load, generate, np
from pack import lm,T
from evaluate import examples, score, norm

def text_loss(w,mode,c,split):
    rows=sorted(lm(c,split),key=lambda x:len(x[1]))
    total=n=hits=0
    for j in range(0,len(rows),4):
        part=rows[j:j+4]
        a=np.zeros((len(part),len(part[-1][1]),3),dtype=np.int32)
        a[:,:,1]=-1
        for k,(_,x,y) in enumerate(part):
            a[k,:len(x),0]=x
            a[k,:len(y),1]=y
        z,m,h=objective(w,mode,a,back=False)
        total+=z
        n+=m
        hits+=h
    return dict(nll=total/n,top1=hits/n,tokens=n)

def free(w,mode,c,split,job):
    items=list(examples(split))
    # Group by lengths to limit attention padding. Context can be shared by several questions.
    queries=[]
    cropped=0
    visible=set()
    for r in items:
        seq,view=prompt(c,r['text'],r['q'])
        cropped+=int(view!=r['text'])
        if any(a in view for a in r['refs']): visible.add(r['id'])
        queries.append((len(seq),r['id'],seq))
    queries.sort()
    j=0
    pred={}
    while j<len(queries):
        b=32 if queries[j][0]<=128 else 8
        chunk=queries[j:j+b]
        prompts=[s for _,_,s in chunk]
        for (_,qid,_),answer in zip(chunk,generate(w,mode,c,prompts)):
            pred[qid]=answer
        j+=len(chunk)
    dump(job/(split+'.answers.jsonl'),(dict(id=i,answer=z) for i,z in pred.items()))
    result=score(items,pred,boot=5000)
    result.update(cropped=cropped,empty=sum(not norm(s) for s in pred.values()),
                  unique_answers=len(set(pred.values())))
    if split in ('tune','public_dev'):
        yes=[r for r in items if r['id'] in visible]
        result['visible_span']=score(yes,{k:pred[k] for k in visible})['questions']['all']
    return result

def run(mode,splits):
    c=Codec.load()
    path,result=choose(mode)
    w=load(path)
    result['weights_sha256']=digest(path)
    for split in splits:
        start=time.monotonic()
        if split in ('tune','public_dev','dialog_dev'):
            result[split+'_lm']=text_loss(w,mode,c,split)
            print(mode,split,'text',result[split+'_lm'],flush=True)
        if split!='dialog_dev':
            result[split]=free(w,mode,c,split,path.parent)
            print(mode,split,'QA',result[split]['questions']['all'],flush=True)
        write(path.parent/(split+'.report.json'),{k:v for k,v in result.items()
               if k in ('mode','lr','step','selection_loss','weights_sha256',split,split+'_lm')})
        print(split,round(time.monotonic()-start,1),'s',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['read','post','multi','attention'])
    p.add_argument('splits',nargs='+',choices=['tune','scenes-tune','dialog_dev','public_dev','scenes-challenge'])
    p.add_argument('--workers',type=int,help='Concurrent splits (attention defaults to 4, others 1)')
    args=p.parse_args()
    n=args.workers if args.workers is not None else (4 if args.mode=='attention' else 1)
    if n<1 or len(set(args.splits))!=len(args.splits):
        p.error('positive workers and unique splits required')
    if n==1 or len(args.splits)==1:
        run(args.mode,args.splits)
    else:
        # Each child loads the same snapshot. No shared output paths between splits.
        from concurrent.futures import ProcessPoolExecutor
        cost=['public_dev','scenes-challenge','tune','dialog_dev','scenes-tune']
        with ProcessPoolExecutor(max_workers=min(n,len(args.splits))) as pool:
            jobs=[pool.submit(run,args.mode,[s]) for s in sorted(args.splits,key=cost.index)]
            for j in jobs: j.result()
