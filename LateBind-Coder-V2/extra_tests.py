"""Additional boundary/random tests on frozen outputs. Expected answers use the task labels."""
from dataset import rows,dump,save
from harness import run
import random, re,operator,math
from pathlib import Path
import argparse

def expected(r,x):
    desc=r['task'];kind=r['group']
    nums=[int(s) for s in re.findall(r'-?\d+',desc)]
    if kind=='string':
        a,b=desc.split()[1:4:2]
        return getattr(getattr(x,a)(),b)()
    if kind=='arithmetic':return x*nums[0]+(-nums[1] if 'subtract' in desc else nums[1])
    if kind=='slice':return x[nums[1]::nums[0]]
    cond=desc.split(' are ')[-1][:-1]
    def pred(v):
        if cond.startswith('greater'):return v>nums[-1]
        if cond.startswith('less'):return v<nums[-1]
        if cond.startswith('divisible'):return v%nums[-1]==0
        return {'even':not(v%2),'odd':bool(v%2),'positive':v>0,'negative':v<0,'nonzero':bool(v),'nonnegative':v>=0,'nonpositive':v<=0}[cond]
    if kind=='predicate':
        return (sum if desc.startswith('Count') else any if ' any ' in desc else all)(pred(v) for v in x)
    def op(v):
        if 'squares' in desc:return pow(v,2)
        if 'cubes' in desc:return v*v*v
        if 'absolute' in desc:return int(math.fabs(v))
        if 'negatives' in desc:return -v
        if 'times' in desc:return nums[0]*v
        if 'plus' in desc:return nums[0]+v
        return v
    a=[op(v) for v in x if pred(v)]
    return a if kind=='list' else sum(a)
def fresh(r,rng):
    if r['group']=='string':vs=[''.join(rng.choice(' abC1zY-Äß\t') for _ in range(rng.randint(4,39))) for j in range(32)]
    elif r['group']=='arithmetic':vs=rng.sample(range(100,10000),16)+rng.sample(range(-10000,-15),16)
    else:
        vs=[[i] for i in range(-10,11)]+[list(range(-30,31))]
        vs+=[[rng.randint(-40,40) for _ in range(rng.randint(12,55))] for j in range(10)]
    return [[repr((x,)),repr(expected(r,x))] for x in vs]
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',default='results');p.add_argument('--check-only',action='store_true')
    a=p.parse_args();out=Path(a.out)
    d=[r for r in rows('test') if r['group']!='mbpp-test']
    rng=random.Random(8452)
    tests=[fresh(r,rng) for r in d]
    passed=run([(r['sig']+'\n'+r['body'],test) for r,test in zip(d,tests)])
    assert all(x==['pass',32] for x in passed),[r['id'] for r,x in zip(d,passed) if x!=['pass',32]]
    print('verified',len(tests)*32)
    if a.check_only:return
    summary={}
    for model in ['late','transformer']:
        outputs=[r for r in rows(str(out/model)) if r['set']=='controlled']
        assert [r['id'] for r in outputs]==[r['id'] for r in d]
        result=run([(r['code'],test) for r,test in zip(outputs,tests)])
        per=[dict(id=r['id'],first=r['ok'],extra=n==32,passed=n,reason=err) for r,(err,n) in zip(outputs,result)]
        dump(str(out/(model+'-extra')),per)
        summary[model]=dict(both=sum(v['first'] and v['extra'] for v in per),
            extra=sum(v['extra'] for v in per),lost=[v['id'] for v in per if v['first'] and not v['extra']],
            cases=sum(v['passed'] for v in per))
    save(out/'extra.json',summary)
    print(summary)
if __name__=='__main__':main()
