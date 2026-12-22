import sys,json,hashlib
from pathlib import Path as P
sys.path.insert(0,'src/LateBind-Coder-V3')
from binding32 import codec
def make(c):
 for i in range(32):
  d=2+i%4;b=101+i;k=17+(i%11)
  sign,word=('>=','at least') if i%2 else ('>','greater than')
  for o in range(2):
   u=f'Keep those x that are {word} {b} and are not multiples of {d}.'
   v=f'Add {k} to each kept number.'
   yield dict(id=f'ce36-{i}-{o}',task='Read nums in order. '+' '.join([u,v] if not o else [v,u])+' Return the resulting list.',sig='def solve(nums):',body=f'    return [x + {k} for x in nums if x {sign} {b} and x % {d} != 0]')
if __name__=='__main__':
 c=codec('A/data');tasks=list(make(c))
 keys=lambda x,n:(tuple(x[:n]),tuple(x[n:]),tuple(x))
 new=list(zip(*(keys(*c.pair(t)) for t in tasks)))
 for g in 'AFM':
  total=0;counts=[0]*3
  for name,digest in json.load(open(g+'/data/manifest.json'))['hashes'].items():
   if name.endswith('.jsonl'):
    p=P(g)/'data'/name
    assert hashlib.sha256(p.read_bytes()).hexdigest()==digest
    for line in p.open():
     r=json.loads(line)
     while type(r[0])==list:r=r[0]
     _,n,x,*_=r
     total+=1
     for j,v in enumerate(keys(x,n)):counts[j]+=int(v in new[j])
  print(g,total,counts)
  assert counts==[0]*3
 with open('held36.jsonl','w') as f:
  for t in tasks:print(json.dumps(t),file=f)
