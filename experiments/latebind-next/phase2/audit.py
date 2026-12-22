"""Paired evaluation on unchanged inputs, plus exact reconciliation with Phase I."""
import json
from shortcuts import *
from panel import BASE,VAR,OTHER,job
from common import digest
from evaluate import norm
from collate import RULES,export
import numpy as np

def interval(d):
    a=np.asarray(d,dtype='d')
    rng=np.random.default_rng(913)
    draws=a[rng.integers(len(a),size=(5000,len(a)))].mean(1)
    return dict(delta=float(a.mean()),ci=np.quantile(draws,[.025,.975]).tolist())

def audit():
    rows=list(read(OUT/'diagnostics.jsonl'))
    ix=[i for i,r in enumerate(rows) if r[0]=='legacy-tune' and r[1]=='base']
    moved=[i for i,r in enumerate(rows) if r[0]=='legacy-tune' and r[1]=='shift']
    assert all(rows[i][2:4]==rows[j][2:4] and rows[i][-1]==rows[j][-1] for i,j in zip(ix,moved,strict=True))
    y=np.array([rows[i][-1] for i in ix])
    names=np.array([a not in SPECIAL for a in y])
    assert len(y)==3072 and names.sum()==2432
    hits={}
    data={}
    for m,s,o,r in BASE:
        name=job(m,s,o,r)
        pred=list(read(OUT/(name+'.answers')))
        assert len(pred)==len(rows)
        base=[pred[i] for i in ix]
        raw=y==np.array(base)
        normal=np.array([norm(a)==norm(p) for a,p in zip(y,base)])
        after=y==np.array([pred[i] for i in moved])
        hits[m,s]=np.stack([raw,normal,after],1)
        a=normal&names
        data[name]=dict(strict=int(raw.sum()),normalized=int(normal.sum()),normalized_concrete=int(a.sum()),
            after=int(after.sum()),both=int((raw&after).sum()),concrete=int((names&raw).sum()),
            moved_concrete=int((names&after).sum()),jointly_correct_concrete=int((raw&after&names).sum()))
        if m in ('read','attention'):
            suffix='' if s==11 else '-'+str(s)
            p=json.loads((ROOT/f'modern/reports/pointer-{m}{suffix}.json').read_text())['tune']
            assert int(round(p['em']*p['n']))==normal.sum() and int(round(p['concrete_em']*p['concrete_n']))==a.sum()
    delta=sum(hits['read',s].astype(int)-hits['attention',s].astype(int) for s in (11,23,47))
    summary=dict(columns=['strict','phase_I_normalized','strict_moved'],diff_all=delta.sum(0).tolist(),
        diff_concrete=delta[names].sum(0).tolist(),diff_special=delta[~names].sum(0).tolist())
    comparisons={}
    for m,n in [('read','attention'),('read','post'),('post','attention'),('multi','read')]:
        for col,label in [(0,'base'),(2,'shift')]:
            diffs=[]
            for s in (11,23,47):
                d=hits[m,s][:,col].astype(float)-hits[n,s][:,col]
                d=d.reshape(-1,6).mean(1)
                diffs.append(d)
                comparisons[f'{m}-{n}-{label}-{s}']=interval(d)
            comparisons[f'{m}-{n}-{label}-fixed']=interval(np.mean(diffs,axis=0))
    write(REPORT/'audit.json',dict(tune=data,summary=summary,comparisons=comparisons))
    print(summary)
if __name__=='__main__': audit()
