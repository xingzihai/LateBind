import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from judge import *
from transfer import prepare
import csv
sets,raw=map(P,sys.argv[1:])
tasks=prepare(sets);c=codec(sets.parent/'data')
cmd=isolated();dest=P('edits');dest.mkdir(exist_ok=True)
for f in sorted(raw.glob('*.jsonl')):
    out=dest/f.name
    if out.exists():continue
    ans=list(rows(f))
    jobs=[]
    for x,q in zip(ans,tasks,strict=True):
        assert x['id']==q['id']
        check_output(c,x,q['sig'])
        x.update(edit=q['edit'],task=q['task'])
        jobs.append((x['code'],q['tests']))
    for x,q,res in zip(ans,tasks,grade(cmd,jobs),strict=True):
        describe(x,q['sig'],len(q['tests']),res)
    write(out,ans)
    print(f.name,flush=True)
with open('edits.csv','w') as o:
    w=csv.writer(o,lineterminator='\n');w.writerow(['seed','arm','edit','both','pairs','ok','n','positive','prefer_correct','class_correct'])
    for f in sorted(dest.glob('*.jsonl')):
        seed,k=f.stem.split('-')
        ans=list(rows(f))
        for i in range(0,1024,256):
            a=ans[i:i+256]
            w.writerow([seed,k,a[0]['edit'],sum(x['ok'] and y['ok'] for x,y in zip(a[::2],a[1::2])),128,
                sum(x['ok'] for x in a),256,sum(x['margin']>0 for x in a),sum(x['ll'][0]>x['ll'][1] for x in a),
                sum(x['version_logits'][j%2]>x['version_logits'][1-j%2] for j,x in enumerate(a))])
