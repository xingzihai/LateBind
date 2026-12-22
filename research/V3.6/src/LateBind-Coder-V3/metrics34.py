"""Validate raw artifacts and compute paired accuracy and plan diagnostics."""
from collections import Counter
import json
from pathlib import Path
from statistics import median
import sys

from labels34 import FIELDS,labels
from grade34 import P,stats,suite,rows,digest
from review32 import read,grouped,evaluate,KINDS
from review33 import bootstrap,joint

PILOT=('late','noloss','base','transformer')
DEV=('dev32','new33','extra33','novel34')
NOVEL=('ask34','neg34','implicit34','math34')
EXTRA=('extra-condition','extra-result','extra-synonym','extra-exclude')
NEW=('new-short','new-prose','new-reverse')


def verified(d,tag,label):
    stem=tag+'-'+label
    raw=d/(stem+'.jsonl')
    meta=read(d/'scores'/(stem+'.json'))
    assert digest(raw)==meta['sha256'] and digest(d/(label+'.jsonl'))==meta['suite']
    records=rows(d/'scores'/raw.name)
    arms=PILOT if tag.startswith('seed-') else KINDS
    assert stats(records,arms)==meta['results']
    for a,b,t in zip(records,rows(raw),suite(d,label),strict=True):
        assert a['split']==t.get('change',t['split'])
        assert a['body']==t['body'] and all(a[x]==b[x]==t[x] for x in ('id','task','sig'))
        for k in arms:
            assert all(a[k][f]==v for f,v in b[k].items())
    return records


def counts(items,arms):
    sc=evaluate(items)
    for k in arms:
        sc[k]=sum(r[k]['ok'] for r in items)
        if k not in KINDS:
            sc['both_'+k]=sum(r['late']['ok'] and r[k]['ok'] for r in items)
    return sc


def plan_counts(items,model='late'):
    hits=Counter()
    exact=emitted=solve=valid=match=all_correct=0
    for r in items:
        target=labels(r['sig']+'\n'+r['body'])
        pred=tuple(r[model]['plan'])
        hits.update(f for f,a,b in zip(FIELDS,target,pred,strict=True) if a==b)
        exact+=target==pred
        solve+=int(target==pred and r[model]['ok'])
        all_correct+=r[model]['ok']
        if r[model]['parsed']:
            try:
                out=labels(r[model]['code'])
            except (SyntaxError,ValueError,AttributeError,IndexError,KeyError,TypeError,RecursionError):
                continue
            valid+=1
            emitted+=pred==out
            match+=target==out
    return dict(n=len(items),fields={f:hits[f] for f in FIELDS},exact=exact,exact_and_passed=solve,
                passed=all_correct,code_with_labels=valid,code_matches_plan=emitted,code_matches_ref=match)


def merge(parts,arms):
    all_dev=[r for data in parts.values() for r in data]
    groups=grouped(all_dev)
    scores={k:counts(v,arms) for k,v in groups.items()}
    scores.update({k:counts(v,arms) for k,v in parts.items()})
    for tag,keys in [('both_orders',['two','swap']),('all_novel',NOVEL),('all_extra',EXTRA),('all_new',NEW)]:
        scores[tag]=counts(joint(groups,keys,arms),arms)
    return scores


def development(d,tag):
    arms=PILOT if tag.startswith('seed-') else KINDS
    parts={k:verified(d,tag,k) for k in DEV}
    sc=merge(parts,arms)
    if tag!='off':
        sc['plans']={k:plan_counts(rows_) for k,rows_ in {**parts,**grouped(parts['novel34'])}.items()}
    if arms==PILOT:
        sc['unsupervised']={k:plan_counts(part,'noloss') for k,part in parts.items()}
    return sc


def probe(d):
    result={tag:development(d,tag) for tag in ['cpuon','off','rotate']}
    changes={}
    for label in DEV:
        on,off,rotate=[verified(d,t,label) for t in ['cpuon','off','rotate']]
        changes[label]=dict(cpu_matches_v100=digest(d/f'cpuon-{label}.jsonl')==digest(d/f'long-{label}.jsonl'))
        for name,mode in [('off',off),('rotate',rotate)]:
            assert all(a['transformer']==b['transformer'] for a,b in zip(on,mode,strict=True))
            changes[label][name]=dict(
                tokens_changed=sum(a['late']['tokens']!=b['late']['tokens'] for a,b in zip(on,mode,strict=True)),
                lost=sum(a['late']['ok'] and not b['late']['ok'] for a,b in zip(on,mode,strict=True)),
                gained=sum(not a['late']['ok'] and b['late']['ok'] for a,b in zip(on,mode,strict=True)))
    return result,changes


def release(d):
    pilots={str(seed):development(d,f'seed-{seed}') for seed in P['validation']['seeds']}
    training=read(d/'long/summary.json')
    curve={str(v):development(d,f'snapshot-{v}') for v in read(d/'long-verified.json')['snapshots'][:-1]}
    assert len(curve)==9
    curve[str(training['seen'])]=development(d,'long')
    all_sets={k:verified(d,'long',k) for k in (*DEV,'reg32','legacy32','h1','h2','h3')}
    combined=[r for x in all_sets.values() for r in x]
    q=merge(all_sets,KINDS)
    groups=grouped(combined)
    overlap=read(d/'overlap.json')
    collisions={x['id'] for x in overlap['h3']['details']}
    kept=[r for r in all_sets['h3'] if r['id'] not in collisions]
    q['h3_clean']=evaluate(kept)
    touched={r['split'] for r in all_sets['h3'] if r['id'] in collisions}
    other=[r for r in all_sets['h3'] if r['split'] not in touched]
    q['h3_other']=evaluate(other)
    demos=[{k:r[k] for k in ('id','task','sig','body','split')} for r in suite(d,'traffic32')]
    timed=read(d/'scores/timed.json')
    raw=read(d/'speed32/traffic.json')
    assert len(raw)==len(timed)==12
    for trial,prior in zip(timed,raw,strict=True):
        assert trial['name']==prior['name'] and trial['seconds']==prior['seconds']
        for r,pred,original in zip(demos,trial['answers'],prior['answers'],strict=True):
            assert all(pred[k]==v for k,v in original.items())
            first=r.setdefault(trial['name'],pred)
            assert pred['tokens']==first['tokens'] and pred['ok']==first['ok']
    q['traffic']=evaluate(demos)
    groups['traffic']=demos
    assert sum(map(len,groups.values()))==1542
    plans={k:plan_counts(v) for k,v in {**all_sets,**grouped(combined)}.items()}
    plans.update(h3_clean=plan_counts(kept),h3_other=plan_counts(other))
    old=verified(d,'prior','novel34')
    prior={k:evaluate(v) for k,v in grouped(old).items()}
    prior['novel34']=evaluate(old)
    probes,effect=probe(d)
    lengths=read(d/'speed32/lengths.json')
    sizes={n:{k:{field:median(r[field] for r in vals) for field in
              ['prefill_ms','tps','cache_bytes_per_session','extra_MiB']} for k,vals in trial.items()}
           for n,trial in lengths.items()}
    assert digest(Path(__file__).with_name('speed34.py'))==read(d/'speed32/config.json')['speed_code']
    mixed=read(d/'scores/mixed-summary.json')
    assert mixed['sha256']==digest(d/'speed32/mixed.json')
    return groups,dict(pilots=pilots,curve=curve,quality=q,prior=prior,plans=plans,probes=probes,mixed=mixed,
                       effects=effect,h3_delta=bootstrap(all_sets['h3']),raw=stats(combined,KINDS),
                       training=training,telemetry=read(d/'telemetry.json'),speed=read(d/'speed32/speed.json'),
                       lengths=sizes,traffic=read(d/'scores/timed-summary.json'))


if __name__=='__main__':
    d=Path(sys.argv[1])
    if len(sys.argv)>2:
        for tag in sys.argv[2:]:
            row=development(d,tag)
            print(tag,{k:[row[k][m] for m in (PILOT if 'seed-' in tag else KINDS)] for k in
                       ('new33','extra33','novel34','all_novel','both_orders','family')},row['plans']['novel34'])
    else:
        _,metrics=release(d)
        (d/'metrics.json').write_text(json.dumps(metrics,indent=2))

