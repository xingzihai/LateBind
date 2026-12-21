from pathlib import Path as P
import json,ast,sys,random,collections,hashlib
sys.path.insert(0,'LateBind-Coder-V3')
from binding32 import codec
from train34 import CYCLE
D=P('runs/v34-100m/data')
c=codec(D)
def key(text):return hashlib.sha256(text.encode()).hexdigest()
def keys(seq,p):
 sig='def solve(a,b,c,d,e):'
 task=c.decode(seq[1:seq.index(2)],sig)
 program=c.decode(seq[seq.index(2)+1:p-1],sig)+'\n'+c.decode(seq[p:-1],sig)
 tree=ast.parse(program)
 ids={}
 for node in ast.walk(tree):
  for field in ('id','arg'):
   if hasattr(node,field):
    val=getattr(node,field)
    if val not in ('sum','range','len','list','tuple','min','max','sorted','all','any','abs','enumerate','zip'):
     setattr(node,field,ids.setdefault(val,'n'+str(len(ids))))
 code=key(ast.dump(tree))
 for node in ast.walk(tree):
  if isinstance(node,ast.Constant) and type(node.value)==int:node.value=0
 return [key(' '.join(task.lower().split())),code,key(ast.dump(tree))]
panel=list(map(json.loads,open('LateBind-V35-Overnight/diagnostics/judge.jsonl')))
wanted=[keys(*c.pair(r)) for r in panel]
counts={g:[collections.Counter() for _ in range(3)] for g in 'AFM'}
idx=collections.defaultdict(list)
def parse(r):
 src,p,seq,lab=r
 return keys(seq,p)
def add(g,k):
 for a,b in zip(counts[g],k):a[b]+=1
for line in open(D/'parent.jsonl'):
 k=parse(json.loads(line))
 for g in counts:add(g,k)
for i,lines in enumerate(zip(*[open(d/'more.jsonl') for d in (D,P('order-packs/F'),P('order-packs/M'))],strict=True)):
 a,f,m=map(json.loads,lines)
 assert all((x[0],x[1],len(x[2]),x[2][x[1]:],x[3])==(a[0],a[1],len(a[2]),a[2][a[1]:],a[3]) for x in (f,m))
 if a[0]=='phrases':idx[16*((len(a[2])-2)//16+1)].append(i if f!=m else None)
 k=parse(a)
 for g,x in zip(counts,[a,f,m]):add(g,k if a==x else parse(x))
with open('overlap.jsonl','w') as out:
 for r,k in zip(panel,wanted):
  print(json.dumps(dict(id=r['id'],family=r['family'],**{g:[tab[x] for tab,x in zip(counts[g],k)] for g in counts})),file=out)
print('verified',sum(t!=None for z in idx.values() for t in z))
for s in range(2711,2716):
 with open(f'exposure-{s}.jsonl','w') as out:
  for i in range(30000):
   if CYCLE[i%32]!='phrases':continue
   rng=random.Random(s+1000003*i)
   w=rng.choices(list(idx),[w*len(v) for w,v in idx.items()])[0]
   hit=[x for x in rng.choices(idx[w],k=4096//w) if x!=None]
   print(json.dumps([i+1,w,hit]),file=out)
