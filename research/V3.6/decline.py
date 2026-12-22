import json,csv,ast,re,warnings
from pathlib import Path as P
warnings.simplefilter('ignore',SyntaxWarning)
def classify(r,ref):
 if r['ok']:return 'pass'
 if not r['eos']:return 'cap'
 if not r['parsed']:return 'syntax'
 x=ast.parse(r['code'])
 if any(isinstance(y,ast.Call) and isinstance(y.func,ast.Name) and y.func.id=='zip' for y in ast.walk(x)):return 'zip'
 if '%' in ref and '%' not in r['code']:return 'omit_mod'
 if '%' not in ref and '%' in r['code']:return 'extra_mod'
 if sorted(re.findall(r'\d+',ref))!=sorted(re.findall(r'\d+',r['code'])):return 'numbers'
 if ('>=' in ref)!=('>=' in r['code']):return 'boundary'
 return 'other'
rows=lambda p:list(map(json.loads,p.read_bytes().splitlines()))
out=[]
for s in range(2711,2716):
 d=P('repo/research/V3.5/received/A')
 data=rows(d/f'scores/seed-{s}-novel34.jsonl')
 mid=rows(next((P('scores')/f'A{s}').glob('snapshot-40*-novel34.jsonl')))
 for a,b in zip(mid,data,strict=True):
  assert a['task']==b['task']
  r=dict(seed=s,id=a['id'],split=a['split'],mod='%' in b['body'])
  for n,x in [(40,a),(100,b)]:
   r['class'+str(n)]=classify(x['late'],b['body']);r['plan'+str(n)]=str(x['late']['plan'])
  r['change']=int(b['late']['ok'])-int(a['late']['ok']);out.append(r)
with open('decline.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
