from infer import *
from dataset import rows,dump,save,canonical
from harness import run
import collections,json,random,statistics,time
def rewrite(task):
    for start,repl in [
        ('Use a loop to sum ','Compute with a loop the sum of '),
        ('Return the sum of ','Add up the '),('Return a list of ','Build a list containing '),
        ('Multiply ','Take '),('Return every ','Select every '),
        ('Check if ','Determine whether '),('Count elements of ','How many elements of '),
        ('Apply ','Transform using ')]:
        if task.startswith(start):
            rest=task[len(start):]
            if start=='Multiply ':rest=rest.replace(' by ',' multiplied by ')
            return repl+rest.replace('for elements of ','for entries in ').replace(' that are ',' which are ')
    raise ValueError(task)
def pct(a,n):return round(100*a/n,3)
def stats(rr):
    return dict(n=len(rr),passed=sum(r['ok'] for r in rr),syntax=sum(r['result']!='syntax' for r in rr),eos=sum(r['eos'] for r in rr),tests=sum(r['cases'] for r in rr),correct=sum(r['passed'] for r in rr),exact=sum(r['exact'] for r in rr),reasons=dict(collections.Counter(r['result'] for r in rr)))
def compare(records):
    d={}
    for group in ['controlled','reworded','mbpp','list','sum','loop','slice','string','predicate','arithmetic']:
        by={}
        for name,rr in records.items():
            by[name]=[r for r in rr if r['set']==group or (r['set']=='controlled' and r['group']==group)]
        block={name:stats(rs) for name,rs in by.items()}
        if 'late' in by and 'transformer' in by:
            diffs=[int(x['ok'])-int(y['ok']) for x,y in zip(by['late'],by['transformer'])]
            rng=random.Random(930)
            boots=sorted(100*statistics.mean(rng.choices(diffs,k=len(diffs))) for _ in range(4000))
            block['delta_pp']=[round(v,2) for v in (100*statistics.mean(diffs),boots[99],boots[3900])]
            block['late_only']=diffs.count(1);block['transformer_only']=diffs.count(-1)
        d[group]=block
    return d
def main():
    p=argparse.ArgumentParser();p.add_argument('--weights',default='run');p.add_argument('--out',default='results')
    p.add_argument('--device',default='cpu');p.add_argument('--threads',type=int,default=2);p.add_argument('--dev',action='store_true')
    p.add_argument('--ablate',action='store_true')
    a=p.parse_args();torch.set_num_threads(a.threads)
    root=Path(a.out);root.mkdir(exist_ok=True)
    c=Codec();cases=rows('dev' if a.dev else 'test')
    checks=[dict(r,set='mbpp' if r['group']=='mbpp-test' else 'controlled') for r in cases]
    if not a.dev:checks.extend(dict(r,task=rewrite(r['task']),set='reworded') for r in cases if r['group']!='mbpp-test')
    by=collections.defaultdict(list)
    for i,r in enumerate(checks):by[len(c.prompt(r))].append(i)
    records={}
    for name in ['late','transformer']+(['no_read'] if a.ablate else []):
        k='late' if name=='no_read' else name
        model=load(k,Path(a.weights)/(k+'.pt'),a.device)
        err=check(model,[min(cases,key=lambda r:len(c.prompt(r))),max(cases,key=lambda r:len(c.pair(r)[0]))])
        print(name,'stream max err',err,flush=True)
        raw={};begin=time.monotonic()
        for length,indices in by.items():
            for j in range(0,len(indices),64):
                ids=indices[j:j+64]
                ans=greedy(model,[c.prompt(checks[i]) for i in ids],disable=name=='no_read')
                for i,(tokens,eos) in zip(ids,ans):raw[i]=(checks[i]['sig']+'\n'+c.dec(tokens),eos,len(tokens))
        scores=run([(raw[i][0],r['tests']) for i,r in enumerate(checks)])
        results=[]
        for i,(r,(res,n)) in enumerate(zip(checks,scores)):
            code,eos,t=raw[i]
            entry={key:r[key] for key in ('set','group','id','task','sig')}
            entry.update(code=code,eos=eos,length=t,result=res,passed=n,cases=len(r['tests']),ok=(res=='pass' and n==len(r['tests'])),exact=code==r['sig']+'\n'+r['body'])
            results.append(entry)
        records[name]=results
        dump(str(root/name),results)
        print(name,round(time.monotonic()-begin,2),flush=True)
        for s in ['controlled','mbpp','reworded']:
            print(s,stats([r for r in results if r['set']==s]),flush=True)
    if not a.dev:
        save(root/'accuracy.json',compare(records))
if __name__=='__main__':main()
