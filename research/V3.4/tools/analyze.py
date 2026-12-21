"""Recompute group and paired counts from archived grading records, no model execution."""
from pathlib import Path as P
import json,csv,ast,math,statistics as st,collections as co,re,random
D=P(__file__).resolve().parents[1]
R=D/'raw'
M=D/'metrics'
V2=R/'v2-S4000'
VA=R/'v2-audit'
F=R/'formal-s2702-5m'
I=R/'v100-pilot'
A=R/'v100-r0'
def read(p):return json.loads(p.read_bytes())
def rows(p):return [json.loads(x) for x in p.read_bytes().splitlines() if x]
def table(p,r):
    with open(p,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for x in r for k in x)),lineterminator='\n')
        w.writeheader()
        w.writerows(r)
exp=read(M/'experiment_summary.json')
def meta(k):return {i:exp[k][i] for i in ('experiment','version','device','seed','budget_tokens')}
def parsed(v):
    if 'parsed' in v:return v['parsed']
    try:compile(ast.parse(v['code']),'<archive>','exec')
    except (SyntaxError,ValueError,RecursionError):return False
    return True
def wilson(a,n):
    z=1.95996398454
    return [round(100*(a+z*z/2+t*z*math.sqrt(a*(1-a/n)+z*z/4))/(n+z*z),4) for t in [-1,1]]
def paired(l,t):
    b=sum(x and y for x,y in zip(l,t,strict=True))
    a,c=sum(l)-b,sum(t)-b
    p=min(1,2*sum(math.comb(a+c,i) for i in range(min(a,c)+1))/2**(a+c))
    return dict(both=b,late_only=a,other_only=c,neither=len(l)-a-c-b,diff_pp=round(100*(a-c)/len(l),4),mcnemar_exact=p)
out=[]
ab=[]
def group(k,dataset,g,part,file,mode='endpoint',device=None,at=None):
    models=[i for i in ('late','transformer','base','noloss') if i in part[0]]
    n=len(part)
    record={**meta(k),'eval_device':device or exp[k]['device'],'checkpoint_tokens':at or exp[k]['seen'],
             'mode':mode,'suite':dataset,'group':g,'n':n,'source':str(file.relative_to(D))}
    truth={}
    for m in models:
        v=[r[m] for r in part]
        ok=truth[m]=[bool(u['ok']) for u in v]
        a=sum(ok)
        d=dict(**record,model=m,passed_tasks=a,pass_pct=round(100*a/n,4))
        d['wilson_lo_pct'],d['wilson_hi_pct']=wilson(a,n)
        for field in ('eos','reads_all','exact_ast','parsed'):
            if field=='parsed' and 'code' in v[0]:count=sum(parsed(x) for x in v)
            elif all(field in x for x in v): count=sum(x[field] for x in v)
            else:continue
            d[field]=count
            d[field+'_pct']=round(100*count/n,4)
        if 'cases' in v[0]:
            d['passed_cases']=sum(x['passed'] for x in v)
            d['cases']=sum(x['cases'] for x in v)
            d['case_pct']=round(100*d['passed_cases']/d['cases'],4)
        if 'nll' in v[0]:d['ce_nats']=sum(y['nll'] for y in v)/sum(y['supervised'] for y in v)
        if m=='late' and 'transformer' in models:
            d.update(paired(ok,[bool(r['transformer']['ok']) for r in part]))
            if dataset in ('new33','novel34','extra33') and g=='ALL' and mode in ('endpoint','prior'):
                # Cluster on ge/gt pairs of base tasks, preserving correlated rewrites.
                blocks=co.Counter()
                for r in part:blocks[re.sub('-(gt|ge)-','-',r['id'])]+=int(r['late']['ok'])-int(r['transformer']['ok'])
                assert len(blocks)==16
                rng=random.Random(3401)
                distribution=sorted(sum(rng.choices(list(blocks.values()),k=16))*100/n for _ in range(20000))
                d['cluster_lo_pp'],d['cluster_hi_pp']=distribution[499],distribution[19499]
        out.append(d)
        if m in ('base','noloss'):
            ab.append({**record,'reference':'late','other':m,'late_ok':sum(truth['late']),'other_ok':a,**paired(truth['late'],ok)})
def score(k,ds,part,p,mode='endpoint',dev=None,at=None):
    groups=co.defaultdict(list)
    for x in part:groups[x.get('change',x['split'])].append(x)
    if len(groups)>1:groups['ALL']=part
    if ds=='h3':
        groups['exclude_058']=[x for x in part if x['id']!='H3-058']
        groups['exclude_progression']=[x for x in part if x['split']!='h3-progression']
    if ds in ('new33','novel34','extra33','dev32'):
        pieces=co.defaultdict(list)
        for r in part:
            if ds!='dev32' or r['split'] in ('two','swap'):pieces[r['id']].append(r)
        assert len(pieces)==32 and len(set(map(len,pieces.values())))==1
        groups['both_orders' if ds=='dev32' else 'all_forms']=[{m:{'ok':all(r[m]['ok'] for r in vs)} for m in ('late','transformer','base','noloss') if m in vs[0]} for vs in pieces.values()]
    for key,val in groups.items():group(k,ds,key,val,p,mode,dev,at)
def effect(k,ds,a,b,p,variant,dev):
    assert [(r['task'],r['id']) for r in a]==[(r['task'],r['id']) for r in b]
    gr=co.defaultdict(list)
    for i,r in enumerate(a):gr[r.get('change',r.get('split',r.get('set')))].append(i)
    if len(gr)>1:gr['ALL']=list(range(len(a)))
    for g,idx in gr.items():
        u,v=([x[i]['late']['ok'] for i in idx] for x in (a,b))
        ab.append({**meta(k),'eval_device':dev,'checkpoint_tokens':exp[k]['seen'],'mode':'intervention','suite':ds,'group':g,'n':len(idx),
                   'source':str(p.relative_to(D)),'reference':'late','other':variant,'late_ok':sum(u),'other_ok':sum(v),**paired(u,v)})
E=V2/'evaluation'
L,T='late','transformer'
for tag in ('','-space','-drop_dot','-extra'):
    pp=E/('late'+tag+'.jsonl')
    items=[]
    for a,b in zip(rows(pp),rows(E/('transformer'+tag+'.jsonl')),strict=True):
        assert a['id']==b['id']
        for x in (a,b):
            if tag=='-extra':x.update(cases=32,ok=x['extra'])
            elif tag:x['ok']=x['result']=='pass' and x['passed']==x['cases']
        items.append(dict(id=a['id'],task=a.get('task'),split=a.get('set',tag[1:]),late=a,transformer=b))
    score('V2','legacy32' if not tag else 'v2'+tag,items,pp)
    if not tag:
        nodata=[dict(id=x['id'],task=x['task'],split=x['set'],late=x) for x in rows(E/'no_read.jsonl')]
        score('V2','legacy32',nodata,E/'no_read.jsonl','off')
        effect('V2','legacy32',items,nodata,E/'no_read.jsonl','no_read','MTT S4000')
audit=VA/'observed'
tests={r['id']:r for r in rows(VA/'suite.jsonl')}
p=audit/'predictions.jsonl'
orig=[dict(r,split=tests[r['id']]['group']) for r in rows(p)]
for ds,keys in [('reg32','ABC'),('variants','DE')]:
    score('V2',ds,[r for r in orig if r['split'] in keys],p,'audit','CPU')
p=audit/'stress.jsonl'
data=co.defaultdict(dict)
for x in rows(p):
    data[x['variant'],x['id']][x['name']]=dict(code=x['code'],cases=x['n'],passed=x['passed'],ok=x['status']=='pass')
score('V2','rename_stress',[dict(v,split=k[0]) for k,v in data.items()],p,'audit','CPU')
p=audit/'supplement.json'
sup=read(p)
dev78=[]
for l,t in zip(*(sorted(sup[k]['dev'],key=lambda r:(r['id'],r['task'])) for k in (L,T)),strict=True):
    assert (l['id'],l['task'])==(t['id'],t['task'])
    dev78.append({m:dict(code=y['code'],ok=y['passed'],cases=y['n'],passed=y['n']-y['wrong']) for m,y in [(L,l),(T,t)]})
group('V2','dev78','ALL',dev78,p,'audit','CPU')
for root in [I/'functional',F/'v30-tests',F/'v31-tests',F/'off-tests']:
    for p in sorted(root.glob('*.jsonl')):
        arm,subset=p.stem.split('-')[:2]
        k=({'control':'P0','candidate':'P1'} if root.parent==I else {'control':'C0','candidate':'V30','span':'V31'})[arm]
        ds=dict(dev='r1',regression='reg32',names='rename_extra',off='r1')[subset]
        part=rows(p)
        score(k,ds,part,p,'off' if subset=='off' else 'endpoint','CPU' if 'cpu' in p.name else 'V100')
        if subset=='off':
            on=next(F.glob('v3?-tests/'+arm+'-dev-*.jsonl'))
            effect(k,ds,rows(on),part,p,'no_read','V100')
for i in [32,33,34]:
    folder=R/f'v{i}-100m'/'scores'
    for p in sorted(folder.glob('*.jsonl')):
        tag,ds=p.stem.rsplit('-',1)
        k='V'+str(i)
        ev='V100'
        mode='endpoint'
        at=None
        if tag.startswith('seed'):k+='-'+tag[-4:]
        elif tag!='long':
            ev='CPU'
            mode=tag.split('-')[0]
            if mode=='snapshot':at=int(tag.split('-')[1])
            if mode=='prior':k='V'+str(i-1)
        part=rows(p)
        score(k,ds,part,p,mode,ev,at)
        if mode in ('off','rotate'):effect(k,ds,rows(folder/f'cpuon-{ds}.jsonl'),part,p,mode,'CPU')
table(M/'evaluation_metrics.csv',out)
table(M/'ablation_results.csv',ab)
print(len(out),'evaluation rows',len(ab),'paired ablations')

bench=[]
def bm(k,p,m,kind,n,length,reps):
    rec={**meta(k),'eval_device':exp[k]['device'],'test':kind,'model':m,'batch':n,'prompt_tokens':length,
         'reps':reps,'raw':str(p.relative_to(D))}
    if k=='V2' and 'v100-r0' in str(p):rec['eval_device']='V100'
    if m=='span31':rec.update(meta('V31'),model='late')
    if m=='late30':rec['model']='late'
    bench.append(rec)
    return rec
def median(xs,key):
    if key in xs[0]:return st.median(x[key] for x in xs)
def fixed(r,g):
    r.update(steps=48,decode_tokens_s=median(g,'tps'),tpot_ms=st.median(x.get('ms_per_step',1000*r['batch']/x['tps']) for x in g),
             prefill_ms=median(g,'prefill_ms'),extra_MiB=median(g,'extra_MiB'),peak_MiB=median(g,'peak_MiB'),
             cache_KiB=st.median(x['cache'] if 'cache' in x else x['cache_bytes_per_session']/1024 for x in g))
def wave(r,g,cap):
    t=sorted(z for x in g for z in x['latencies'])
    r.update(output_cap=cap,requests_s=median(g,'request_s'),ttft_ms=median(g,'ttft_ms'),
             p50_ms=st.median(t),p95_ms=t[math.ceil(.95*len(t))-1],p99_ms=t[math.ceil(.99*len(t))-1],
             eos_count=sum(x['eos'] for x in g),n_requests=len(t),mean_tokens=sum(x['tokens'] for x in g)/len(t))
    if 'answers' in g[0] or 'scores' in g[0]:
        ok=[sum(a['ok'] for a in x['answers']) if 'answers' in x else sum(a[0]=='pass' and a[1]==16 for a in x['scores']) for x in g]
        r.update(correct_total=sum(ok),correct_s=st.median(n/x['seconds'] for x,n in zip(g,ok)))
for k,folder,method in [('V2',E,'main'),('V2',A/'measure','retest'),('P0',I/'control-speed','main'),('P1',I/'candidate-speed','main'),
 ('C0',F/'control-speed','main'),('V30',F/'candidate-speed','early'),('V30',F/'compare-speed','main'),('V30',F/'repeat-speed','repeat'),
 *[(f'V{i}',R/f'v{i}-100m/speed32','main') for i in (32,33,34)]]:
    p=folder/'times.json'
    data=read(p)
    for n,m in sorted({(x['n'],x['name']) for x in data}):
        g=[x for x in data if x['n']==n and x['name']==m]
        r=bm(k,p,m,'fixed_'+method,n,26,len(g))
        fixed(r,[x['fixed'] for x in g])
        r['wave_plus_fixed_peak_delta_MiB']=median(g,'extra_MiB')
        wave(bm(k,p,m,'natural_'+method,n,26,len(g)),[x['wave'] for x in g],72)
for k,p in [('V2',A/'lengths.json'),('V30',F/'long.json'),*[(f'V{i}',R/f'v{i}-100m/speed32/lengths.json') for i in (32,33,34)]]:
    src=read(p)
    for key,ms in src.get('probes',src).items():
        b,length=map(int,key.split('x')) if 'x' in key else (1,int(key))
        for m,g in ms.items():fixed(bm(k,p,m,'length',b,length,len(g)),g)
p=audit/'length.json'
for tag,ms in read(p)['series'].items():
    kind,length=re.fullmatch(r'([a-z]+)(\d+)',tag).groups()
    for m,g in ms.items():
        r=bm('V2',p,m,'cpu_'+kind,1,int(length),len(g))
        r['eval_device']='EPYC 9V74, 2 threads'
        fixed(r,g)
for k,p in [('V30',F/'v31-tests/traffic.json'),('V30',F/'repeat-tests/traffic.json'),
            *[(f'V{i}',R/f'v{i}-100m/scores/timed.json') for i in (32,33,34)],('V34',R/'v34-100m/scores/mixed.json')]:
    if not p.exists():continue
    mix=p.name=='mixed.json'
    data=read(p)
    for m in sorted(set(x['name'] for x in data)):
        g=[x for x in data if x['name']==m]
        wave(bm(k,p,m,'mixed' if mix else 'graded_repeat' if 'repeat' in str(p) else 'graded',128,'45-68' if mix else 33,len(g)),g,128)
table(M/'inference_benchmarks.csv',bench)
print(len(bench),'benchmarks')
