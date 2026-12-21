import json,csv,collections,itertools,statistics,random
from pathlib import Path as P
import numpy as np
D=P('received')
cfg=json.load(open('protocol.json'))
load=lambda p:json.loads(p.read_bytes())
rows=lambda p:list(map(json.loads,p.read_bytes().splitlines()))
def table(name,rec):
 if not rec:return
 with open(name+'.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rec for k in r)))
  w.writeheader();w.writerows(rec)
panel=rows(P('LateBind-V35-Overnight/diagnostics/judge.jsonl'))
over={r['id']:r for r in rows(P('overlap.jsonl'))}
clusters={t['rule']:t['cluster'] for t in panel}
def groups(data,fn):
 d=collections.defaultdict(list)
 for x in data:d[fn(x)].append(x)
 return d
def metrics(suite,data,arm,g):
 def direct(items):return [(x['id'],clusters.get(x['id'],x.get('cluster',x['id'])),x[arm]['ok']) for x in items]
 def grouped(items,fn,n):
  vs=groups(items,fn);assert all(len(y)==n for y in vs.values())
  return [(str(k),clusters.get(y[0]['id'],y[0].get('cluster',k)),all(t[arm]['ok'] for t in y)) for k,y in vs.items()]
 yield 'ALL',direct(data),data
 for k,z in groups(data,lambda t:t['split']).items():yield k,direct(z),z
 if suite in ('novel34','mid','new33','extra33'):
  yield 'all_forms',grouped(data,lambda t:t['id'],3 if suite=='new33' else 4),[]
 if suite in ('novel34','mid'):
  z=[t for t in data if t['split']=='math34' and '%' in t['body']]
  yield 'math_mod',direct(z),z
 if suite=='dev32':yield 'both_orders',grouped([t for t in data if t['split'] in ('two','swap')],lambda t:t['id'],2),[]
 if suite!='panel35':return
 for fam,z in groups(data,lambda t:t['family']).items():
  yield fam,direct(z),z
  yield fam+'_all',grouped(z,lambda x:x['rule'],2 if fam=='scope' else 4),[]
  yield fam+'_orders',grouped(z,lambda x:(x['rule'],x['mode']),2),[]
  if fam=='bridge':
   for mode,r in groups(z,lambda x:x['mode']).items():
    yield fam+'_'+mode+'_orders',grouped(r,lambda x:x['rule'],2),[]
    r=[x for x in r if x['divisor']]
    yield fam+'_'+mode+'_mod',direct(r),r
  for i,kind in enumerate(['text','ast','template']):
   for same in [True,False]:
    r=[t for t in z if bool(over[t['id']][g if g!='B' else 'A'][i])==same]
    if r:yield fam+'_'+kind+('_hit' if same else '_clean'),direct(r),r
  if fam!='bridge':
   yield fam+'_semantic',grouped(z,lambda t:(t['cluster'],t['ge'],t['mode'],t['order']),2),[]
results=[];values={};train={};configs={}
for j in cfg['order']:
 g=j[0];seed=2700+int(j[1:]);tag='seed-'+str(seed);d=D/g;root=d/tag
 if not (d/(tag+'.scored')).exists():continue
 conf=load(root/'settings.json');s=load(root/'summary.json')
 configs[j]=conf
 assert conf['pack']==cfg['hashes'][g] and conf['params']==7137920
 train[j]=s
 info=dict(job=j,group=g,seed=seed,version='3.5',params=7137920,device=conf['hardware'],eval_device='CPU FP32',seen=s['seen'],supervised=s['supervised'],steps=s['steps'],wall_s=s['pair_seconds'],peak_MiB=s['process_peak_MiB'])
 for suite in ['novel34','panel35','dev32','new33','extra33','reg32','mid']:
  if suite=='mid':
   paths=list((d/('mid-'+tag)).glob('scores/*.jsonl'))
   if not paths:continue
   p=paths[0]
  else:p=d/'panel-scores'/tag/'scored.jsonl' if suite=='panel35' else d/'scores'/(tag+'-'+suite+'.jsonl')
  data=rows(p)
  if suite=='panel35':
   for x,t in zip(data,panel,strict=True):
    assert t['id']==x['id']
    x.update(t)
  for a in conf['arms']:
   for key,v,part in metrics(suite,data,a,g):
    n=len(v);ok=sum(t[2] for t in v)
    r=dict(**info,checkpoint=int(p.name.split('-')[1]) if suite=='mid' else s['seen'],arm=a,suite=suite,metric=key,n=n,ok=ok,pct=100*ok/n,source=str(p))
    if part:r.update({k:sum(t[a][k] for t in part) for k in ['passed','cases','eos','parsed']})
    results.append(r)
    values[j,a,suite,key]=v
table('results',results)
pairs=[];pooled=collections.defaultdict(list)
def paired(j,a,h,b,s,k,t=None):
 v=values[j,a,s,k];w=values[h,b,t or s,k]
 assert [(x,y) for x,y,_ in v]==[(x,y) for x,y,_ in w]
 delta=np.array([int(r[2])-int(l[2]) for r,l in zip(v,w)])
 both=sum(x[2] and y[2] for x,y in zip(v,w));n=len(v)
 name=j[0]+'.'+a+'-'+h[0]+'.'+b+('.mid' if t else '')
 row=dict(job=j,seed=2700+int(j[1:]),contrast=name,suite=s,metric=k,n=n,both=both,left_only=int(sum(delta==1)),right_only=int(sum(delta==-1)),neither=n-both-int(sum(delta!=0)),diff_pp=100*delta.mean())
 pairs.append(row)
 if (s,k) in [('novel34','all_forms'),('novel34','ALL'),('panel35','scope_semantic'),('panel35','swap_semantic'),('panel35','bridge_all')]:
  buckets=collections.defaultdict(list)
  for (_,cluster,_),diff in zip(v,delta):buckets[cluster].append(diff)
  x=np.array([np.mean(buckets[c]) for c in sorted(buckets)])
  assert len(x)==16 and abs(x.mean()-delta.mean())<1e-8
  pooled[name,s,k].append((row,x))
for j,a,s,k in values:
 for b in configs[j]['arms']:
  if b!=a:paired(j,a,j,b,s,k)
 if j[0]=='B':
  h='A'+j[1:]
  if h in configs:
   for b in ['late','base','noloss','transformer']:paired(j,a,h,b,s,k)
 if j[0]=='M' and 'F'+j[1:] in configs:paired(j,a,'F'+j[1:],a,s,k)
 if s=='novel34' and (j,a,'mid',k) in values:paired(j,a,j,a,s,k,'mid')
did=[]
for j in configs:
 if not j.startswith('M') or 'F'+j[1:] not in configs:continue
 f='F'+j[1:]
 for a in configs[j]['arms']:
  for mode in ('symbols','words'):
   def z(h,d):
    v=values[h,a,'panel35','bridge-'+mode+'-'+d]
    return np.array([np.mean([x[2] for x in v if x[1]==c]) for c in sorted(set(x[1] for x in v))])
   ma,mf,fa,ff=z(j,'action'),z(j,'filter'),z(f,'action'),z(f,'filter')
   x=ma-mf-fa+ff
   row=dict(job=j,seed=int('27'+j[1:]),arm=a,mode=mode,M_action=100*ma.mean(),M_filter=100*mf.mean(),F_action=100*fa.mean(),F_filter=100*ff.mean(),diff_pp=100*x.mean())
   did.append(row);pooled[a,'DiD',mode].append((row,x))
for mode in ['symbols','words']:
 if ('late','DiD',mode) in pooled:
  for (r,x),(q,y) in zip(pooled['late','DiD',mode],pooled['transformer','DiD',mode]):
   pooled['late-transformer','DiD',mode].append((dict(seed=r['seed']),x-y))
boot=np.random.default_rng(352711).integers(0,16,(20000,16))
def ci(x):
 lo,hi=np.quantile(x[boot].mean(axis=1)*100,[.025,.975])
 return dict(low_pp=lo,high_pp=hi)
agg=[]
for (name,s,k),vs in pooled.items():
 for r,x in vs:r.update(ci(x))
 for limit in [2713,2715]:
  xs=np.array([x for r,x in vs if r['seed']<=limit])
  if len(xs):
   z=xs.mean(axis=1)*100
   agg.append(dict(contrast=name,suite=s,metric=k,cohort=limit,nseeds=len(z),diff_pp=z.mean(),min_pp=min(z),max_pp=max(z),**ci(xs.mean(axis=0))))
table('paired',pairs);table('bootstrap',agg);table('did',did)
print('scored',list(configs),len(results),len(pairs))
