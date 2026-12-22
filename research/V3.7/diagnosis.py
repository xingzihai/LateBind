"""Identify earliest free mismatch relative to the canonical local loop, not a cause."""
from analyze37 import *
from fragment import spec
from binding32 import codec,names
from collections import Counter
def classify(x,q,c):
    try:
        s,v,_=spec(x['code'])
    except (SyntaxError,ValueError,AssertionError,KeyError,AttributeError,TypeError):return 'unclassified'
    if tuple(q['rule'])==s and q['version']!=v:return 'other_version'
    changes=[name for name,a,b in zip(['operation','amount','boundary','threshold','mod','aggregate'],s,q['rule']) if a!=b]
    return '+'.join(changes) or 'other'
def diag(sets):
    c=codec(sets.parent/'data')
    tests=list(rows(sets/'confirm.jsonl'))
    report=[];examples=[];keys=set()
    for f in sorted(P('scores').glob('*-confirm.jsonl')):
        phase,seed,k,_=f.stem.split('-')
        a=list(rows(f));counts=defaultdict(Counter)
        for i,(x,q) in enumerate(zip(a,tests,strict=True)):
            assert x['id']==q['id']
            pref=x['ll'][0]>x['ll'][1]
            cl='version_logits' in x and x['version_logits'][q['version']]>x['version_logits'][1-q['version']]
            branch=x['margin']>0
            gold=c.encode(q['body'],names(q['sig']))+[4]
            z=x['tokens']+([4] if x['eos'] else [])
            first=next((j for j,(u,v) in enumerate(zip(z,gold)) if u!=v),len(z))
            when='before' if first<x['position'] else 'after' if first>x['position'] else 'at'
            cls=classify(x,q,c) if not x['ok'] else 'pass'
            ct=counts[q['panel']]
            ct['n']+=1
            ct['ok']+=x['ok']
            if not x['ok']:
                ct['wrong']+=1
                ct['prefer_correct_wrong']+=pref
                ct['margin_correct_wrong']+=branch
                ct['version_only']+=cls=='other_version'
                ct['both_wrong']+=pref and branch
                ct['three_wrong']+=cl and pref and branch
                if pref:
                    ct[when]+=1
                    ct['pref_version_only']+=cls=='other_version'
            key=k,q['panel'],x['ok'],pref,branch
            if key not in keys:
                keys.add(key)
                failure=x.get('failure')
                examples.append(dict(file=f.name,index=i,task=q['task'],rule=q['rule'],version=q['version'],
                        first=first,when=when,reason_static=cls,test=q['tests'][failure] if type(failure)==int else None,**x))
        for panel,ct in counts.items():report.append(dict(seed=seed,arm=k,panel=panel,**ct))
    table('diagnosis.csv',report)
    write('actual.jsonl',examples)
if __name__=='__main__':diag(P(sys.argv[1]))
