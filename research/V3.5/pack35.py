from pathlib import Path as P
import zipfile,json,hashlib,sys,pickletools,re,os
cfg=json.load(open('protocol.json'))
out=P('packages');out.mkdir(exist_ok=True)
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
for j in cfg['order']:
 g=j[0];tag='seed-27'+j[1:];d=P('received')/g/tag
 target=out/('V35-'+g+'-'+tag+'.zip')
 if target.exists() or not d.with_suffix('.scored').exists():continue
 c=json.load(open(d/'settings.json'));s=json.load(open(d/'summary.json'))
 assert c['params']==7137920 and c['pack']==cfg['hashes'][g] and c['seed']==int(tag[5:]) and s['seen']>=100000000
 assert json.load(open(d.parent/(tag+'-verified.json')))['seen']==s['seen']
 files=[]
 for name,h in sorted(s['sha256'].items()):
  p=d/name
  assert p.parent==d and p.is_file() and not p.is_symlink() and p.suffix=='.pt' and sha(p)==h
  with zipfile.ZipFile(p) as z:
   data=z.read(next(k for k in z.namelist() if k.endswith('/data.pkl')))
   for op,arg,_ in pickletools.genops(data):
    if 'UNICODE' in op.name and re.search(r'/|@|password|secret|key=|ssh|github_|ghp_|10\.10\.',arg,re.I):raise ValueError(name)
  files.append(p)
 assert len(files)==10
 tmp=target.with_suffix('.partial')
 with zipfile.ZipFile(tmp,'x',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
  for p in files:z.write(p)
 with zipfile.ZipFile(tmp) as z:
  for p in files:
   with z.open(str(p)) as f:assert hashlib.file_digest(f,'sha256').hexdigest()==s['sha256'][p.name]
 tmp.rename(target)
 target.with_suffix('.json').write_text(json.dumps(dict(job=j,seed=c['seed'],device=c['hardware'],seen=s['seen'],answers=s['supervised'],arms=c['arms'],name=target.name,sha256=sha(target),bytes=target.stat().st_size,url='https://github.com/xingzihai/LateBind/releases/download/coder-v3.5-research/'+target.name,members=s['sha256']),indent=2))
 print(target,flush=True)
