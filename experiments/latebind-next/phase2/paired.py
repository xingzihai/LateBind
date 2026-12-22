"""Conditional uncertainty under fixed model initializations. Resample stories, not questions."""
from shortcuts import OUT,REPORT,read,write
from mixture import HEADS
from mix_eval import category,metric
import numpy as np,json

def compare(split):
    rows=list(read(OUT/(split+'.jsonl')))
    labels=np.array([category(r) for r in rows])
    valid=labels!='cmrc'
    n=int(valid.sum())
    assert valid[:n].all() and n%2==0
    assert all(rows[i]['group']==rows[i+1]['group'] for i in range(0,n,2))
    hits={}
    for h in HEADS:
        scores=[]
        for s in [11,23,47]:
            stem=f'mix-read-{h}-{s}-{split}'
            pred=list(read(OUT/(stem+'.answers')))
            report=json.loads((REPORT/(stem+'.json')).read_text())
            assert metric(rows,pred)['by_type']==report['by_type']
            scores.append([p in r.get('refs',[r['a']]) for r,p in zip(rows,pred)])
        hits[h]=np.array(scores)
    result={}
    rng=np.random.default_rng(1178)
    for key in ['all','pairs','literal','composed','special']:
        contrasts={}
        select=valid if key in ['all','pairs'] else labels==key
        count=select[:n].reshape(-1,2).sum(1)
        take=np.flatnonzero(count)
        if key=='pairs': count=count//2
        indices=rng.choice(take,(5000,len(take)))
        den=count[indices].sum(1)
        for a,b in [('token','generate'),('span','generate'),('token','extract'),('span','extract'),('span','token')]:
            def val(h):
                pairs=(hits[h][:,:n]&select[:n]).reshape(3,-1,2)
                return pairs.all(2) if key=='pairs' else pairs.sum(2)
            delta=val(a).astype(float)-val(b)
            total=delta.mean(0)
            sample=total[indices].sum(1)/den
            contrasts[a+'-'+b]=dict(by_seed=(delta.sum(1)/count.sum()).tolist(),mean=total.sum()/count.sum(),
                                      percentile_95=np.quantile(sample,[.025,.975]).tolist())
        result[key]=dict(n=int(count.sum()),groups=len(take),contrasts=contrasts)
    return result

if __name__=='__main__':
    write(REPORT/'paired.json',{s:compare(s) for s in ('dev','confirm')})
