"""Post-hoc perturbation controls. Model and original samples remain frozen."""
from extra_tests import fresh
from dataset import Codec,rows,dump,save
from infer import load,greedy
from harness import run
from collections import defaultdict
import random,torch
def main():
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('--weights',default='run');ap.add_argument('--out',default='results');ap.add_argument('--device',default='cpu')
    a=ap.parse_args()
    c=Codec();torch.set_num_threads(2)
    d=[r for r in rows('test') if r['group']!='mbpp-test']
    rng=random.Random(8452)
    more=[fresh(r,rng) for r in d]
    summary={}
    for kind in ['late','transformer']:
        net=load(kind,a.weights+'/'+kind+'.pt',a.device)
        rew=[r for r in rows(a.out+'/'+kind) if r['set']=='reworded']
        stats=run([(r['code'],extra) for r,extra in zip(rew,more)])
        both=sum(n==32 and r['ok'] for r,(tag,n) in zip(rew,stats))
        summary[kind]={'reworded_all_extra':both}
        for label,transform in [('space',lambda s:s+' '),('drop_dot',lambda s:s[:-1])]:
            inputs=[dict(r,task=transform(r['task'])) for r in d]
            groups=defaultdict(list);out={}
            for j,(r,q) in enumerate(zip(inputs,d)):
                assert q['task'].endswith('.') and len(c.prompt(r))-len(c.prompt(q))==(1 if label=='space' else -1)
                groups[len(c.prompt(r))].append(j)
            for size,ids in groups.items():
                ans=greedy(net,[c.prompt(inputs[i]) for i in ids])
                for i,(tokens,done) in zip(ids,ans):out[i]=inputs[i]['sig']+'\n'+c.dec(tokens)
            result=run([(out[i],r['tests']) for i,r in enumerate(inputs)])
            summary[kind][label]=sum(tag=='pass' for tag,n in result)
            dump(a.out+'/'+kind+'-'+label,[dict(task=r['task'],id=r['id'],code=out[i],result=tag,passed=n,cases=len(r['tests'])) for i,(r,(tag,n)) in enumerate(zip(inputs,result))])
            print(kind,label,summary[kind],flush=True)
    save(a.out+'/probe.json',summary)
if __name__=='__main__':main()
