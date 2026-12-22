import sys,torch,json,csv,time
from pathlib import Path as P
sys.path.insert(0,'src/LateBind-Coder-V3')
from plan34 import model
from evaluate34 import rows,codec,sha
torch.set_num_threads(2);torch.set_grad_enabled(False)
cfg=json.load(open('protocol.json'))
c=codec('repo/research/V3.5/received/A/data')
suites={}
for name,p in [('extrapolate',P('held36.jsonl')),('regression',P('repo/research/V3.5/received/A/novel34.jsonl'))]:
 z=[c.pair(r) for r in rows(p)]
 x=torch.nn.utils.rnn.pad_sequence([torch.tensor(a) for a,_ in z],batch_first=True)
 y=x[:,1:].clone();y[torch.arange(1,x.size(1))[None,:]<torch.tensor([n for _,n in z])[:,None]]=-100;y[y==0]=-100
 suites[name]=(x[:,:-1],y)
def run(j,d):
 root=P('ce');root.mkdir(exist_ok=True);f=root/(j+'.csv')
 if f.exists():return
 cfg=json.load(open(d/'settings.json'));s=json.load(open(d/'summary.json'))
 with f.with_suffix('.tmp').open('w') as out:
  w=csv.writer(out);w.writerow(['job','seed','arm','suite','seen','answer_tokens','nats_per_token'])
  for p in sorted(d.glob('snapshot-*.pt'),key=lambda p:int(p.stem.split('-')[1])):
   assert sha(p)==s['sha256'][p.name]
   state=torch.load(p,weights_only=True,map_location='cpu')
   for a in cfg['arms']:
    m=model(a).eval();m.load_state_dict(state[a])
    for name,(x,y) in suites.items():
     total=sum(torch.nn.functional.cross_entropy(m(u).transpose(1,2),v,reduction='sum').item() for u,v in zip(x.split(16),y.split(16)))
     n=(y!=-100).sum().item();w.writerow([j,cfg['seed'],a,name,p.stem.split('-')[1],n,total/n])
 f.with_suffix('.tmp').rename(f)
 print(j,flush=True)
for g in 'AFM':
 for s in range(2711,2716):run(g+str(s),P('../night35/received')/g/('seed-'+str(s)))
while time.time()<cfg['deadline']:
 for j in cfg['order']:
  if P('packages','V36-'+j+'.json').exists():run(j,P('runs')/j/('seed-27'+j[2:]))
 if all(P('ce',j+'.csv').exists() for j in cfg['order']):break
 time.sleep(60)
