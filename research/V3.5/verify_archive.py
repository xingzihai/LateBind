import json,hashlib,sys,zipfile
from pathlib import Path as P
def digest(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def verify():
 data=json.loads(P('artifacts.json').read_bytes())
 for asset in data['packages']:
  d=P('received')/asset['job'][0]/('seed-'+str(asset['seed']))
  assert asset['members']==json.loads((d/'summary.json').read_bytes())['sha256']
  assert asset['seen']==json.loads(d.parent.joinpath(d.name+'-verified.json').read_bytes())['seen']
  for name,h in asset['members'].items():
   f=d/name
   if f.is_file():assert digest(f)==h
 for z in map(P,sys.argv[1:]):
  a=next(x for x in data['packages'] if x['name']==z.name)
  assert digest(z)==a['sha256']
  d=P('received')/a['job'][0]/('seed-'+str(a['seed']))
  with zipfile.ZipFile(z) as f:
   assert set(f.namelist())=={str(d/k) for k in a['members']}
   for name,h in a['members'].items():
    with f.open(str(d/name)) as file:assert hashlib.file_digest(file,'sha256').hexdigest()==h
 if P('SHA256SUMS').exists():
  for line in P('SHA256SUMS').read_text().splitlines():
   h,p=line.split('  ',1)
   assert digest(P(p))==h,p
 print('Verified',len(data['packages']),'catalog entries and',len(sys.argv)-1,'supplied ZIPs')
if __name__=='__main__':verify()
