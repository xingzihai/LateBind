from pathlib import Path as P
from collections import Counter
import csv,json,math
def records(d):
 a=[]
 for p in sorted(d.glob('steps-*.jsonl'),key=lambda x:int(x.stem.split('-')[-1])):
  a[int(p.stem.split('-')[1]):]=list(map(json.loads,p.open()))
 return a
rows=[]
for s in range(2711,2716):
 name='seed-'+str(s)
 exposed={i:v for i,w,v in map(json.loads,open(f'exposure-{s}.jsonl')) if v}
 A=P('received/A')/name
 if not (A/'summary.json').is_file():continue
 a=records(A)
 draws=Counter(j for i,v in exposed.items() if i<=len(a) for j in v)
 for g in 'AFMB':
  d=P('received')/g/name
  if not (d/'summary.json').is_file():continue
  b=records(d)
  bad=changed=diff=0
  for x,y in zip(a,b,strict=True):
   assert all(x[k]==y[k] for k in ('source','step','seen','answers','nonpad','padded','lr'))
   mismatch=x['batch_id']!=y['batch_id']
   changed+=mismatch
   bad+=mismatch!=(x['step'] in exposed and g in 'FM')
   diff+=x['late']!=y['late']
  assert bad==0
  assert json.load(open(A.parent/(name+'-verified.json')))['snapshots']==json.load(open(d.parent/(name+'-verified.json')))['snapshots']
  rows.append(dict(seed=s,group=g,steps=len(b),style10_draws=sum(draws.values()),unique=len(draws),coverage_pct=len(draws)*100/4168,changed_batches=changed,unexpected=bad,late_loss_diffs_vs_A=diff))
if rows:
 with open('alignment.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
