from pathlib import Path as P
import sys,subprocess as sp,time,json,hashlib,shutil,traceback,zipfile,re,pickletools,os
cfg=json.load(open('protocol.json'));host=os.environ['LB_HOST'];sock=str(P('conn/master').resolve())
ssh='ssh -S '+sock+' -o BatchMode=yes'
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def pull(*files):
 sp.run(['rsync','-aR','--timeout=150','-e',ssh,*[host+':LateBind/study36/./'+str(f) for f in files],'runs/'],check=True,timeout=1500)
def package(j):
 root=P('runs')/j;tag='seed-27'+j[2:];d=root/tag
 c=json.load(open(d/'settings.json'));s=json.load(open(d/'summary.json'))
 assert c['pack']==cfg['hashes'][j[1]] and c['seed']==int(tag[-4:]) and c['params']==7137920 and s['steps']==int((root/'exact').read_text())
 for name,h in s['sha256'].items():
  p=d/name
  assert p.parent==d and p.suffix=='.pt' and not p.is_symlink() and sha(p)==h
  with zipfile.ZipFile(p) as z:
   data=z.read(next(k for k in z.namelist() if k.endswith('/data.pkl')))
   for op,arg,_ in pickletools.genops(data):
    if 'UNICODE' in op.name and re.search(r'/|@|password|secret|key=|ssh|github_|ghp_|10\.10\.',arg,re.I):raise ValueError(name)
 work=P('work')/j;work.mkdir(exist_ok=True)
 (work/'arms.json').write_text(json.dumps(c['arms']))
 for p in root.glob(tag+'-*.jsonl'):shutil.copyfile(p,work/p.name)
 target=P('packages')/('V36-'+j+'.zip')
 if not target.exists():
  tmp=target.with_suffix('.partial')
  with zipfile.ZipFile(tmp,'x',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
   for name in s['sha256']:z.write(d/name)
  with zipfile.ZipFile(tmp) as z:
   for name,h in s['sha256'].items():
    with z.open(str(d/name)) as f:assert hashlib.file_digest(f,'sha256').hexdigest()==h
  tmp.rename(target)
 item=dict(job=j,seed=c['seed'],seen=s['seen'],answers=s['supervised'],device=c['hardware'],arms=c['arms'],name=target.name,bytes=target.stat().st_size,sha256=sha(target),members=s['sha256'],url='https://github.com/xingzihai/LateBind/releases/download/coder-v3.6-research/'+target.name)
 target.with_suffix('.json').write_text(json.dumps(item,indent=2))
 print(time.time(),j,'verified',flush=True)
for p in ['runs','packages']:P(p).mkdir(exist_ok=True)
while time.time()<cfg['deadline']:
 try:
  pull('queue.jsonl','logs')
  ready=sp.check_output(ssh.split()+[host,'cd LateBind/study36; ls -d */READY */ERROR 2>/dev/null || true'],text=True).splitlines()
  for key in ready:
   j=key.split('/')[0]
   if j not in cfg['order'] or P('packages','V36-'+j+'.json').exists():continue
   if key.endswith('ERROR'):pull(key);continue
   pull(j)
   package(j)
  if all(P('packages','V36-'+j+'.json').exists() for j in cfg['order']):break
 except Exception:traceback.print_exc()
 time.sleep(60)
