"""No neural scores. Includes privileged position controls and explicit rereading."""
from p3data import *
from metrics3 import events
from score3 import counts
from collections import defaultdict
import re,numpy as np,sys

def learn():
    stats=defaultdict(Counter)
    for t,q,y,*_ in train_rows(get('train'),'B'):
        s=t.index(y)
        for k in ((len(t),q),q,'*'):
            stats[k][('L',s)]+=1
            stats[k][('R',len(t)-2-s)]+=1
    return {k:v.most_common(1)[0][0] for k,v in stats.items()}

def reply(method,row,stats):
    text,q,y,i,m,s,j,n,loc=row
    if method=='label': return y
    if method=='constant':return CITIES[0]
    if method=='first_person':return loc[m]
    if method=='last_person':return loc[1-m]
    if method=='fixed_first':return text[13:15]
    if method=='fixed_last':return text[-3:-1]
    if method=='position':
        side,at=stats.get((len(text),q),stats.get(q,stats['*']))
        if side=='R':at=len(text)-2-at
        return text[at:at+2] if at>=0 else ''
    if method=='nearest':
        hits=[k for k in range(len(text)) if text[k:k+2]==q[:2]]
        places=[k for k in range(len(text)) if text[k:k+2] in CITIES]
        if not hits or not places:return ''
        ix=min(places,key=lambda k:min(abs(k-p) for p in hits))
        return text[ix:ix+2]
    if method=='clause':
        person=q[:2]
        for piece in re.split('[，。]',text):
            if person in piece and ('今天' in piece or '今日' in piece):
                return next((piece[k:k+2] for k in range(len(piece)) if piece[k:k+2] in CITIES),'')
        return ''
    raise ValueError(method)

def baseline(split):
    if split=='confirm':
        lock=json.loads((REP/'freeze.json').read_text())
        assert digest(Path(__file__))==lock['code']['simple3.py']
    data=get(split)
    stats=learn()
    dest=OUT/'rules'/split
    if split=='confirm' and (dest/'metrics.json').exists():raise ValueError('confirmation closed')
    dest.mkdir(parents=True,exist_ok=True)
    results={}
    output={}
    for panel in PANELS:
        rows=list(records(data,panel))
        def arr(x):return np.array(x).reshape(len(data),2,2,3 if panel=='third' else 2)
        gold=arr([r[2] for r in rows])
        for method in ['label','constant','first_person','last_person','fixed_first','fixed_last','position','nearest','clause']:
            pred=arr([reply(method,r,stats) for r in rows])
            output[method+'_'+panel]=pred
            a=events(pred[...,:2],gold[...,:2])
            if panel=='third':
                a['all_three']=(gold==pred).all(-1)
                a['all_six']=(gold==pred).all((2,3))
            if method=='label':assert a['four'].all()
            if method=='first_person':assert a['em'].mean()==.5 and not a['both'].any() and not a['four'].any()
            if method=='clause' and panel not in ('alias','pronoun'):assert a['four'].all()
            results.setdefault(method,{})[panel]=counts(a)
    for method,v in results.items():
        def ok(p):return output[method+'_'+p]==output['label_'+p]
        a=ok('novel')
        v['novel']['retained']=[int((a&ok('neutral')).sum()+(a&ok('yesterday')).sum()),int(2*a.sum())]
    np.savez_compressed(dest/'per_item.npz',**output)
    write(dest/'metrics.json',results)
    print({k:v['novel']['four'] for k,v in results.items()})
if __name__=='__main__':baseline(sys.argv[1])
