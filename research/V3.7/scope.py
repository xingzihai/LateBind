"""Locked synthetic splits. No confirmation text printed by preprocessing."""
import random,re
from itertools import product
from fragment import *
SIG='def solve(nums):'
def render(s,v,style='local'):
    op,k,cmp,n,d,total=s
    expr=f'x {op} {k}'
    z='x' if not v else ('y' if style=='local' else f'({expr})')
    pred=f'{z} {cmp} {n}'+(f' and {z} % {d} != 0' if d else '')
    if style=='comp':
        t=f'{expr} for x in nums if {pred}'
        return '    return '+(f'sum({t})' if total else f'[{t}]')
    assign=f'        y = {expr}\n' if style=='local' else ''
    emit='y' if style=='local' else expr
    return (f'    out = []\n    for x in nums:\n{assign}        if {pred}:\n'
            f'            out.append({emit})\n    return '+('sum(out)' if total else 'out'))

def tests(s,v):
    op,k,comp,n,d,total=s
    def oracle(xs):
        out=[]
        for x in xs:
            y=x+k if op=='+' else x*k
            z=(x,y)[v]
            if z<n or (z==n and comp=='>') or (d and z%d==0):continue
            out.append(y)
        return sum(out) if total else out
    m=n-k if op=='+' else n//k
    vals=[[],[-9,-2,0,1],[n,n,n+1,n-1],list(range(-12,181))]
    vals+=[[x] for x in sorted({b+i for b in (m,n) for i in range(-2,5)})]
    return [[repr((xs,)),repr(oracle(xs))] for xs in vals]

def prompt(s,v,form,i,far):
    op,k,cmp,n,d,total=s
    a,b=('x','y') if (form%2)^(i%2) else ('y','x')
    test,other=(b,a) if v else (a,b)
    sym=(form//2)^(i//2%2)
    neg=(i//4)%2
    order=(i//8)%2
    rel=('at least' if cmp=='>=' else 'greater than') if not neg else ('below' if cmp=='>=' else 'at most')
    cond=f'{rel} {n}'+((' or divisible by ' if neg else ' and not divisible by ')+str(d) if d else '')
    if sym:
        rel=cmp if not neg else ('<' if cmp=='>=' else '<=')
        cond=f'{rel} {n}'+((f' or it % {d} == 0' if neg else f' and it % {d} != 0') if d else '')
    verb='Discard' if neg else 'Keep'
    target='the sum' if total else 'a list'
    calc=f'For each {a} in nums, set {b} = {a} {op} {k}.'
    rule=f'Test {test}, not {other}. {verb} {b} if it is {cond}.'
    if far:
        calc=f'Let {a} range over nums. Define {b} as {a} {op} {k}.'
        rule=f'Use {test} instead of {other} for the check. {verb} {b} when the checked value is {cond}.'
    else:
        rule=rule.replace('if it is','if the tested value is')
    return ' '.join(([rule,calc] if order else [calc,rule])+[f'Return {target} of the kept values in input order.'])

def build(data,out):
    hist=analyze(data)
    c=codec(data)
    pool=list(product(' +*'.strip(),range(2,17),['>','>='],range(19,100),[0,2,3,5],[0,1]))
    rng=random.Random(3704)
    rng.shuffle(pool)
    out.mkdir(exist_ok=True)
    taken=set(hist['behavior']);used={}
    summary={};examples=[]
    for split,plan in [('train',[('near',2048)]),('dev',[('near',32)]),
                       ('confirm',[('near',96),('combo',80),('family',80)])]:
        fresh=defaultdict(set);skips=Counter();items=[];rules=[];stats=Counter()
        for panel,count in plan:
            i=0
            for s in pool:
                op,k,cmp,n,d,total=s
                if ((op=='*' and total and d>0)!=(panel=='combo')):continue
                if (k,n) in used and used[(k,n)]!=split:continue
                fp=[fingerprint(s,v) for v in range(2)]
                if fp[0]==fp[1] or any(f in taken for f in fp):
                    skips['behavior']+=1
                    continue
                tt=[tests(s,v) for v in range(2)]
                if tt[0]==tt[1]:continue
                assert any(x!=y for x,y in zip(tt[0],tt[1]) if x[0].count(',')==1)
                pair=[]
                for style in ['comp','inline','local']:
                    codes=[SIG+'\n'+render(s,v,style) for v in range(2)]
                    for v,code in enumerate(codes):assert spec(code)[:2]==(s,v)
                    stats[style]+=int(labels(codes[0])==labels(codes[1]))
                for form,v in product(range(4),range(2)):
                    task=prompt(s,v,form,i,panel=='family')
                    mother=f'{split}-{panel}-{i:04d}'
                    r=dict(id=f'{mother}-{form}-{v}',mother=mother,form=form,version=v,panel=panel,
                           task=task,sig=SIG,split=split,body=render(s,v),tests=tt[v],rule=s)
                    key=dict(text=sha_value(task),prompt=sha_value(c.prompt(r)),ast=norm(SIG+'\n'+r['body']),behavior=fp[v])
                    for name,val in key.items():
                        assert val not in hist[name],(split,name)
                        fresh[name].add(val)
                    pair.append(r)
                for a0,a1 in zip(pair[::2],pair[1::2]):
                    assert sorted(c.prompt(a0))==sorted(c.prompt(a1)) and c.prompt(a0)!=c.prompt(a1)
                assert labels(codes[0])==labels(codes[1])
                items.extend(pair);rules.append(s);taken.update(fp);used[k,n]=split
                i+=1
                if i==count:break
            assert i==count
        for key,values in fresh.items():hist[key].update(values)
        assert len(fresh['prompt'])==len(items)
        path=out/(split+'.jsonl')
        write(path,items)
        if split=='dev':write('examples.jsonl',items[:2]+items[8:10]+items[16:18])
        shortcuts=Counter()
        for r in items:
            names=re.findall(r'\b[xy]\b',r['task'])
            v=r['version']
            for label,guess in [('first',names[0]=='y'),('last',names[-1]=='y'),
                                ('fixed_test',re.search('(?:Test|Use) (.)',r['task'])[1]=='y'),
                                ('relation',re.search('(?:Test|Use) (.)',r['task'])[1]==re.search('(?:set|Define) (.)',r['task'])[1])]:
                shortcuts[label]+=int(v==guess)
        summary[split]=dict(rows=len(items),mothers=len(rules),rejected=skips,same_plan=stats,
            unique={k:len(v) for k,v in fresh.items()},overlap={k:0 for k in fresh},shortcuts_correct=shortcuts,
            sha256=sha(path))
    dump('splits.json',summary)
    print(summary)
if __name__=='__main__':build(P(sys.argv[1]),P(sys.argv[2]))
