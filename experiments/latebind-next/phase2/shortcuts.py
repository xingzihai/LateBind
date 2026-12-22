"""No model inputs except (text, question). Train labels used only in fit."""
import random,re
from collections import defaultdict,Counter
from common import RUN,ROOT,write,read
from scenes import cases,UNKNOWN,CONFLICT
from evaluate import examples
OUT=ROOT/'runs/phase2'
REPORT=ROOT/'phase2/reports'
SPECIAL=(UNKNOWN,CONFLICT)

def train():
    return [(r['text'],r['q'],r['refs'][0]) for r in random.Random(227).sample(list(examples('scenes-train')),8192)]

def fit(rows):
    tables={k:defaultdict(Counter) for k in ['q','length','position','length_position']}
    for t,q,a in rows:
        tables['q'][q][a]+=1
        tables['length'][len(t),q][a]+=1
        for key,index in (('position',q),('length_position',(len(t),q))):
            f=tables[key][index]
            if a in SPECIAL: f[a]+=1
            else:
                i=t.index(a)
                f[('L',i,len(a))]+=1
                f[('R',len(t)-i-len(a),len(a))]+=1
    return tables

def predict(table,key,t,q,fallback=''):
    k=(len(t),q) if key.startswith('length') else q
    f=table[key].get(k)
    if not f: return fallback
    op=f.most_common(1)[0][0]
    if isinstance(op,str): return op
    side,i,n=op
    if side=='R': i=len(t)-i-n
    return t[i:i+n] if 0<=i<=len(t)-n else fallback

def noise(t):
    s=t.rstrip('。').split('。')
    def irrelevant(x): return re.fullmatch('今天..下了雨|..今天休息|..有一座老桥',x)
    if irrelevant(s[0]): return s[0]+'。','。'.join(s[1:])+'。',True
    assert irrelevant(s[-1]),s
    return s[-1]+'。','。'.join(s[:-1])+'。',False

def shift(t):
    n,b,first=noise(t)
    return b+n if first else n+b

def flat(rows):
    return [(r['text'],q,a) for r in rows for q,a in r['qa']]

def original():
    return {'same':list(cases('train',128,331)),
        'tune':list(read(RUN/'scenes-tune.jsonl')),
        'challenge':list(read(RUN/'scenes-challenge.jsonl'))}

def report():
    table=fit(train())
    summary={}
    for s,docs in original().items():
        for moved in [False,True]:
            label=s+('-moved' if moved else '')
            rows=flat(docs)
            x={}
            for key in [*table,'position_unknown']:
                hits=conc=nc=0
                for t,q,a in rows:
                    p=predict(table,key.replace('_unknown',''),shift(t) if moved else t,q,UNKNOWN if key.endswith('_unknown') else '')
                    hits+=int(p==a)
                    if a not in SPECIAL: conc+=int(p==a); nc+=1
                x[key]=dict(n=len(rows),hits=hits,em=hits/len(rows),concrete=nc,concrete_hits=conc,concrete_em=conc/nc)
            summary[label]=x
            print(label,x['position'])
    write(REPORT/'shortcuts.json',summary)
if __name__=='__main__': report()
