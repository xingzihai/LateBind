from pathlib import Path as P
import json,csv,collections,runpy,sys,re,numpy as np
R=P('repo/research');D=R/'V3.5/received';H=R/'V3.6/handoff'
probe=runpy.run_path(str(H/'LateBind-Scope-Probe.py'))
load=lambda p:json.loads(p.read_bytes())
rows=lambda p:list(map(json.loads,p.read_bytes().splitlines()))
def table(name,z):
 if not z:return
 with open(name+'.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in z for k in r)));w.writeheader();w.writerows(z)
panel=rows(R/'V3.5/LateBind-V35-Overnight/diagnostics/judge.jsonl')
clusters={t['rule']:t['cluster'] for t in panel}
novel=rows(D/'A/novel34.jsonl')
def group(data,fn):
 d=collections.defaultdict(list)
 for x in data:d[fn(x)].append(x)
 return d
def metrics(suite,data,a):
 def emit(k,z,fn=None,n=None):
  vals=[]
  if fn:
   for key,l in group(z,fn).items():
    assert len(l)==n
    vals.append((str(key),l[0]['cluster'],all(x[a]['ok'] for x in l)))
  else:vals=[(x['id']+'@'+x['split'],x['cluster'],x[a]['ok']) for x in z]
  return k,vals,[] if fn else z
 yield emit('ALL',data)
 for k,z in group(data,lambda x:x['split']).items():yield emit(k,z)
 if suite in ['novel34','new33','extra33']:yield emit('all_forms',data,lambda t:t['id'],3 if suite=='new33' else 4)
 if suite=='novel34':yield emit('math_mod',[x for x in data if x['split']=='math34' and '%' in x['body']])
 if suite=='panel35':
  for k,z in group(data,lambda x:x['family']).items():
   yield emit(k,z);yield emit(k+'_all',z,lambda t:t['rule'],2 if k=='scope' else 4)
   yield emit(k+'_orders',z,lambda t:(t['rule'],t['mode']),2)
   if k!='bridge':yield emit(k+'_semantic',z,lambda t:(t['cluster'],t['ge'],t['mode'],t['order']),2)
   else:
    for m,y in group(z,lambda x:x['mode']).items():yield emit(k+'_'+m+'_orders',y,lambda x:x['rule'],2)
def path(g,s,n,suite,k=''):
 tag='seed-'+str(s)
 if k=='B':return path('B',s,100,suite)
 if k:return P('scores')/(k+g+str(s)[2:])/(tag+'-'+suite+'.jsonl')
 if n==100:return D/g/('panel-scores/'+tag+'/scored.jsonl' if suite=='panel35' else 'scores/'+tag+'-'+suite+'.jsonl')
 return next((P('scores')/(g+str(s))).glob('snapshot-'+str(n)+'??????-'+suite+'.jsonl'))
def scope(g,s):
 j=g+str(s);p=P('scores')/j/'probe'
 if not (p/'summary.json').exists():return
 ts=rows(p/'scored.jsonl');old={x['id']:x for x in rows(path(g,s,100,'panel35'))}
 for a,items in load(p/'summary.json').items():
  for name,m in items.items():
   ok=lost=same=0
   for r in ts:
    if not r['id'].startswith(name+'-'):continue
    orig=r['id'].split('-',1)[1];x=old[orig][a];y=r[a]
    if name=='xy':
     assert old[orig]['task']==r['task'] and all(x[k]==y[k] for k in ('tokens','eos','code','ok'))
    ok+=int(y['ok'] and not x['ok']);lost+=int(x['ok'] and not y['ok']);same+=x['code']==y['code']
    valid,has,sl=probe['calls'](y['code'])
    changes.append(dict(job=j,arm=a,variant=name,id=orig,xy=int(x['ok']),ok=int(y['ok']),delta=int(y['ok'])-int(x['ok']),unchanged=int(x['code']==y['code']),zip_ast=int(has),zip_text=int(bool(re.search(r'\bzip\s*\(',y['code']))),valid=int(valid),eos=int(y['eos'])))
   scopes.append(dict(job=j,group=g,seed=s,arm=a,variant=name,**m,rescued=ok,lost=lost,same_code=same))
scopes=[];changes=[];results=[];pairs=[];diffs=[];vals={};pool=collections.defaultdict(list)
def compare(g,s,a,b,n=100):
 for (arm,t,suite,k),v in list(vals.items()):
  if (arm,t)!=(a,100) or (b,n,suite,k) not in vals:continue
  if suite not in ('novel34','panel35') and k!='ALL':continue
  w=vals[b,n,suite,k]
  assert [x[:2] for x in v]==[x[:2] for x in w]
  diff=[int(x[2])-int(y[2]) for x,y in zip(v,w)]
  both=sum(x[2] and y[2] for x,y in zip(v,w))
  contrast=a+'-'+b+('' if n==100 else '@'+str(n))
  r=dict(group=g,seed=s,contrast=contrast,suite=suite,metric=k)
  pairs.append(dict(**r,n=len(v),both=both,left=diff.count(1),right=diff.count(-1),neither=len(v)-both-sum(map(abs,diff)),delta_pp=100*np.mean(diff)))
  if k in ('ALL','all_forms','bridge_all','scope_semantic','swap_semantic','bridge','swap','scope','math_mod'):
   for (key,cl,_),d in zip(v,diff):
    if d:diffs.append(dict(**r,id=key,cluster=cl,delta=d))
    if suite in ('novel34','panel35'):pool[g,contrast,suite,k][s,cl].append(d)
pool=collections.defaultdict(lambda:collections.defaultdict(list))
for g in 'AFM':
 for s in range(2711,2716):
  scope(g,s);vals={}
  for n,k in [(x,'') for x in range(20,101,20)]+[(100,k) for k in ('BSPD' if g=='A' else 'SPD')]:
   j=k+g+str(s)[2:] if k else g+str(s)
   root=(D/'B' if k=='B' else P('runs')/j if k else D/g)/('seed-'+str(s))
   if not (root/'summary.json').exists():continue
   conf=load(root/'settings.json')
   for suite in ['novel34','panel35','dev32','reg32','new33','extra33']:
    try:p=path(g,s,n,suite,k)
    except StopIteration:continue
    if not p.exists():continue
    data=rows(p)
    if suite in ['novel34','panel35']:
     for x,t in zip(data,panel if suite=='panel35' else novel,strict=True):
      assert x['id']==t['id'] and x['task']==t['task']
      x.update(t)
    for x in data:x.setdefault('cluster',clusters.get(x['id'],x['id']))
    for a in conf['arms']:
     for key,v,part in metrics(suite,data,a):
      if (a,n,suite,key) in vals:
       assert vals[a,n,suite,key]==v
      vals[a,n,suite,key]=v
      ok=sum(x[2] for x in v)
      results.append(dict(job=j,group=g,seed=s,arm=a,M=n,seen=int(p.name.split('-')[1]) if n<100 else load(root/'summary.json')['seen'],suite=suite,metric=key,ok=ok,n=len(v),pct=100*ok/len(v),source=str(p),**({t:sum(x[a][t] for x in part) for t in ('eos','parsed','passed','cases')} if part else {})))
  for a in ['late','transformer','noloss','base']:
   compare(g,s,a,a,40)
  for c in ['late:base','late:transformer','base:transformer','S:base','late:S','S:noloss','Taux:transformer','S:Taux','pre9:base','pre17:late','pre17:pre9','pre17:transformer','pre9:transformer','scaled9:pre9','scaled17:pre17']:
   compare(g,s,*c.split(':'))
table('evaluation',results);table('scope',scopes);table('edits',changes);table('paired',pairs);table('discordant',diffs)
rng=np.random.default_rng(3601);out=[]
for (g,c,s,k),m in sorted(pool.items()):
 seeds=sorted({t for t,_ in m});cs=sorted({cl for _,cl in m})
 z=np.array([[np.mean(m[t,cl]) for cl in cs] for t in seeds])*100
 assert np.isfinite(z).all()
 samples=z[rng.integers(len(seeds),size=(20000,len(seeds),1)),rng.integers(len(cs),size=(20000,1,len(cs)))].mean((1,2))
 lo,hi=np.percentile(samples,[2.5,97.5])
 out.append(dict(group=g,contrast=c,suite=s,metric=k,seeds=len(seeds),clusters=len(cs),delta_pp=z.mean(),positive=sum(z.mean(1)>0),negative=sum(z.mean(1)<0),lo=lo,hi=hi))
table('intervals',out)
