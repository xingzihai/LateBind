"""Export using the completed local runs only. Never train or execute any model output."""
from pathlib import Path as P
import json, csv, re, math, zipfile, ast, shutil, statistics as st, hashlib, collections
D=P('research/V3.4')
M=D/'metrics'
R=D/'raw'
C=D/'configs'
V=P('LateBind-Coder-V3')
B=P('LateBind-Coder-V2/s4000')
S=P('runs')
F=S/'formal-s2702-5m'
I=S/'v100-pilot'
A=S/'v100-r0'
def write(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
def read(p):return json.loads(p.read_bytes())
def rows(p):return [json.loads(x) for x in p.read_bytes().splitlines() if x]
def table(p,r):
    with open(p,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for x in r for k in x)),lineterminator='\n')
        w.writeheader()
        w.writerows(r)
def copy(p,d=None):
    d=d or R/p.relative_to('runs')
    d.parent.mkdir(parents=True,exist_ok=True)
    x=p.read_bytes()
    if b'/home/' in x or b'/root/' in x:
        x=re.sub(rb'/home/[^/\s]+/LateBind/v3-[\w-]+|/home/[^/\s]+/Desktop/LateBind|/root/LateBind-S4000-V2',b'<project>',x)
    assert not re.search(rb'/home/|password=|ghp_|github_pat_|BEGIN [A-Z ]*PRIVATE KEY|10\.10\.10\.',x,re.I),p
    d.write_bytes(x)
def extract():
    for name,z in [('v2-S4000','results'),('v2-audit','LateBind-Coder-V2-Audit')]:
        with zipfile.ZipFile(B/(z+'.zip')) as f:
            for n in f.namelist():
                if n.endswith(('.json','.jsonl','.csv')) and not n.startswith(('dev.','test.','vocab.','evaluation/device')):
                    d=R/name/n
                    assert '..' not in n and not n.startswith('/')
                    d.parent.mkdir(parents=True,exist_ok=True)
                    d.write_bytes(f.read(n))
    for p in [S/'v34-ace/manifest.json',S/'v34-ace/provenance.jsonl',S/'r1-v1/stats.json',S/'r1-v1/dev-r1.jsonl',S/'r1-v1/tests-r1.jsonl',S/'r1-v1/candidate/vocab.json',
              A/'stability/delta.log',A/'stability/verified.log',F/'probes.jsonl',
              I/'report/pairs.json',F/'profile.json',F/'metrics.json',F/'long.json',A/'lengths.json',
              I/'pair-r1.py',I/'dev-r1.py',*(F/k for k in ['dev-r1.py','dev-r2.py','pair-r1.py','pair-r2.py','pair.py','graph_step.py']),
              S/'v32-100m/graph_step_v31.py']:
        copy(p)
    for p in (S/'r1-blind').glob('*'):
        if p.name in ('freeze.py','holdout-v1.jsonl','SHA256SUMS'):copy(p,V/'h1'/p.name)
    for folder in ['cpu-v2-same','cpu-test','cpu-span-smoke','cpu-final']:
        for p in (S/folder).glob('*.json*'):
            copy(p,R/'cpu-checks'/folder/p.name)
    for root in [A,I,F,*[S/f'v{i}-100m' for i in range(32,35)]]:
        patterns=['*gpu.csv','monitor.csv','*.status','**/steps*.jsonl','*-speed/*.json','measure/times.json','measure/speed.json',
          '*-tests/*.json*','functional/*.json*','*-loss-cpu/*.json','scores/*.json*','speed32/*.json','*verified.json','telemetry.json',
          'data/manifest.json','data/vocab.json','*.sha256','overlap.json','*/*.status','*/settings.json','*/summary.json',
          'dev32.jsonl','new33.jsonl','extra33.jsonl','novel34.jsonl','reg32.jsonl','legacy32.jsonl','traffic32.jsonl','h?.jsonl',
          'stability/*/summary.json','stability/*/settings.json','compare.log','validate.log','long.log','seed-*.log','native-lr.log','span.log','control.log','candidate.log']
        for p in set(p for pat in patterns for p in root.glob(pat)):
            if p.is_file():copy(p)
    for p in [S/'v32-100m/data/exercises.jsonl',S/'v33-100m/data/parts.jsonl',S/'v34-100m/compose.jsonl']:
        copy(p)
    # Filter the additional original R1 rules from the public, on-disk training pool.
    print('copied original evidence')
extract()
V2=R/'v2-S4000'
VA=R/'v2-audit'
F=R/F.name
I=R/I.name
A=R/A.name
configs={}
exp={}
tr=[]
dev=[]
def register(key,version,f,note):
    cfg=read(f/'settings.json')
    s=read(f/'summary.json') if (f/'summary.json').exists() else {}
    raw=[x for path in sorted(f.glob('steps*.jsonl')) for x in rows(path)]
    assert raw
    end=raw[-1]
    assert end['seen']==s.get('seen',end['seen']),(key,end['seen'],s.get('seen'))
    assert end['step']==s.get('steps',end['step'])
    desc=dict(experiment=key,version=version,device=cfg.get('hardware','V100'),seed=cfg.get('seed'),budget_tokens=cfg.get('tokens') if key!='R0-bench' else None)
    configs[key]=cfg
    arms=[k for k in ['late','transformer','base','noloss'] if k in end]
    a=collections.Counter()
    for row in raw:
        a[row['source']]+=row['nonpad']
        tr.append({**desc,**row})
    elapsed=s.get('pair_seconds',end['elapsed_s'])
    exp[key]=dict(**desc,role=note,arms=arms,precision=cfg.get('precision'),padded_batch=cfg.get('batch_tokens'),steps=end['step'],
         first_logged_step=raw[0]['step'],seen=end['seen'],supervised=end['answers'],elapsed_s=elapsed,
         progress_tokens_s=s.get('pair_progress_tokens_s'),alloc_peak_MiB=s.get('process_peak_MiB',s.get('peak_cuda_MiB')),
         source_nonpad_logged=dict(a),status='completed_with_strict_mismatch' if key=='R0-resume' else 'complete',raw=str(f.relative_to(D)),objective='code_ce+0.2_plan_ce (late only)' if version=='3.4' else 'code_ce',
         window_mean={k:[st.mean(y[k] for y in raw[:100]),st.mean(y[k] for y in raw[-100:])] for k in arms})
register('V2','2',V2,'S4000 主实验')
for key,ver,path,note in [('R0-bench','2',A/'bench','短测 16 步'),('R0','2',A/'stability/full','换卡稳定性'),('R0-resume','2',A/'stability/replay','恢复片段'),
    ('P0','3.0',I/'control','百万旧数据'),('P1','3.0',I/'candidate','百万扩充'),('P0-resume','3.0',I/'replay','恢复片段'),
    ('C0','3.0',F/'control','五百万旧数据'),('V30','3.0',F/'candidate','五百万扩充'),('V31','3.1',F/'span','跨度槽'),
    ('G1','3.1',F/'replay','分配独立的图重放'),('G2','3.1',F/'shared','共享池重放')]:
    register(key,ver,path,note)
for i in (32,33,34):
    for seed in [2702,2703,2704,2705]:
        short=seed!=2705
        register('V'+str(i)+(f'-{seed}' if short else ''),'3.'+str(i%10),R/f'v{i}-100m'/(f'seed-{seed}' if short else 'long'),'短训验证' if short else '一亿终点')
def meta(k):
    return {i:exp[k][i] for i in ('experiment','version','device','seed','budget_tokens')}
for r in read(V2/'validation.json'):
    dev.append({**meta('V2'),'suite':'dev78',**r})
for k,x in [('C0','control'),('V30','candidate'),('V31','span')]:
    for p in sorted((F/(x+'-loss-cpu')).glob('*.json')):
        for g,r in read(p).items():
            dev.append({**meta(k),'suite':g,'seen':int(p.stem.split('-')[1]),'dev_n':r['rows'],
                        'late':r['late']['token_loss'],'transformer':r['transformer']['token_loss'],'eval_device':'CPU'})
table(M/'training_metrics.csv',tr)
table(M/'validation.csv',dev)
write(C/'training_runs.json',configs)
write(M/'experiment_summary.json',exp)
print(len(tr),'steps',len(exp),'training runs')
del tr

