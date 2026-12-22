"""Independent, literal input/output checks for a subset of TinyPython specifications."""
from collections import Counter
import ast
import json
from pathlib import Path
import sys
from math import prod

from binding32 import codec
from curate32 import parse
from curate33 import exclusions
from prepare32 import rows,sha
from prepare_r1 import normalize,structure
from grade import sandbox,grade

INTEGER=[
    [],[-3],[0],[2,1],[5,1,5,0,3],[-2,-4,-2,0,7],[-9,3,1,5,6,8,-8],
    [1,1,1],[-5,-5],[0,0,0],[8,3,6,7,0,-2,4,9,2,8]]
TEXT=['','a','Aa','21','aA1',' a1  b','AA_Bb','9Z-','b\tC 3D','bbbcca','  ']
MAPPING=[{},dict(x=0),dict(a=-2,b=3,c=3),dict(one=2,two=5,three=-3,four=0),
         dict(a=4,b=6),dict(a=-2,b=-3),dict(x=1,y=2,z=-5,t=4,w=6)]
NUM={'positive':lambda i,x:x>0,'negative':lambda i,x:x<0,'zero':lambda i,x:x==0,
     'even':lambda i,x:x%2==0,'odd':lambda i,x:x%2==1,
     'index is even':lambda i,x:i%2==0,'index is odd':lambda i,x:i%2==1}
PARAM={'absolute value greater than a threshold parameter':lambda x,t:abs(x)>t,
       'greater than a threshold parameter':lambda x,t:x>t,
       'less than a threshold parameter':lambda x,t:x<t,
       'divisible by a positive divisor parameter':lambda x,t:x%t==0,
       'equal to a target parameter':lambda x,t:x==t}
STR={'is a digit':str.isdigit,'is alphabetic':str.isalpha,'is lowercase':str.islower,
     'is uppercase':str.isupper,'is whitespace':str.isspace,'is not whitespace':lambda c:not c.isspace(),
     'is a vowel':lambda c:c.lower() in 'aeiou'}


def oracle(spec):
    kind,op,cond=(spec[k] for k in ('input_kind','operation','condition'))
    if kind=='a list of integers' and cond in NUM.keys()|PARAM.keys():
        for i,xs in enumerate(INTEGER):
            t=[2,3,5,2,1,4,3,1,5,2,3][i]
            args=(xs,t) if cond in PARAM else (xs,)
            keep=[PARAM[cond](x,t) if cond in PARAM else NUM[cond](j,x) for j,x in enumerate(xs)]
            vals=[x for x,ok in zip(xs,keep) if ok]
            other=[x for x,ok in zip(xs,keep) if not ok]
            expected={'count matching elements':len(vals),'filter matching elements':vals,
                'sum matching elements':sum(vals),'check whether any element matches':any(keep),
                'check whether every element matches':all(keep),'compute the product of matching elements':prod(vals),
                'find the first matching element':vals[0] if vals else None,
                'find the last matching element':vals[-1] if vals else None,
                'find the index of the first matching element':keep.index(True) if vals else None,
                'compute the minimum matching element':min(vals,default=None),
                'compute the maximum matching element':max(vals,default=None),
                'return both count and sum for matching elements':(len(vals),sum(vals)),
                'partition elements into two groups':(vals,other)}
            if op in expected:
                yield args,expected[op]
    if kind=='a string' and cond in STR:
        for s in TEXT:
            keep=[i for i,x in enumerate(s) if STR[cond](x)]
            exp={'count matching characters':len(keep),'filter characters':''.join(s[i] for i in keep),
                 'find the first matching character':s[keep[0]] if keep else None,
                 'find the last matching character':s[keep[-1]] if keep else None,
                 'return the indexes of matching characters':keep}
            if op in exp:
                yield (s,),exp[op]
    if kind.startswith('a dictionary') and cond.endswith(' value') and cond[:-6] in NUM:
        for d in MAPPING:
            keep={k:v for k,v in d.items() if NUM[cond[:-6]](0,v)}
            exp={'select matching entries':keep,'check whether any entry matches':bool(keep),
                 'count matching entries':len(keep),'sum matching values':sum(keep.values())}
            if op in exp:
                yield (d,),exp[op]


def main(d):
    assert sha(d/'tiny.jsonl')=='7793c3288a95d128614dff8bdfcfecc431ffffe245a7a8f51331ac0bedb46e80'
    c=codec(d/'data')
    reserved=[r for s in ('dev32','reg32','legacy32','traffic32','h1')
              for r in rows(Path('runs/v32-100m')/(s+'.jsonl'))]
    blocked={structure(r['body']) for r in reserved}
    tasks={normalize(r['task']) for r in reserved}
    freq=Counter()
    accepted=[]
    for i,line in enumerate((d/'tiny.jsonl').open()):
        item=json.loads(line)
        spec=item['seed']
        key=tuple(spec[k] for k in ('input_kind','operation','condition'))
        if freq[key]>=14:
            continue
        cases=list(oracle(spec))
        if len(cases)<6 or len({repr(b) for _,b in cases})<2:
            continue
        try:
            f,=ast.parse(item['code']).body
            if not isinstance(f,ast.FunctionDef) or len(f.args.args)!=len(cases[0][0]):
                continue
            tests=[f'assert {f.name}('+', '.join(map(repr,args))+') == '+repr(y) for args,y in cases]
            r=parse(dict(seq_id=i,instruction=item['task_description'],code=item['code'],
                         entry_point=f.name,testcase=tests),c)
            if not r or len(r['tests'])!=len(cases) or structure(r['body']) in blocked:
                continue
            norm=normalize(r['task'])
            if norm in tasks:
                continue
            tasks.add(norm)
            r.update(id='tiny-'+str(i),group='tiny',origin=spec['seed_id'],spec=key)
            accepted.append(r)
            freq[key]+=1
        except (ValueError,IndexError,TypeError,SyntaxError,AttributeError,RecursionError):
            continue
    with (d/'tiny-tests.jsonl').open('x') as f:
        for r in accepted:
            print(json.dumps(r),file=f)
    print('Tiny candidates',len(accepted),'specifications',len(freq))


def vet(d):
    items=rows(d/'tiny-tests.jsonl')
    scores=grade(sandbox(),[(r['sig']+'\n'+r['body'],r['tests']) for r in items])
    with (d/'data/tiny-verified.jsonl').open('x') as f:
        for r,(tag,n) in zip(items,scores,strict=True):
            if tag=='pass' and n==len(r['tests']):
                print(json.dumps(r),file=f)
    print(Counter(s[0] for s in scores))


if __name__=='__main__':
    (main if sys.argv[1]=='make' else vet)(Path(sys.argv[2]))
