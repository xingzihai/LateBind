from pathlib import Path as P
import fcntl,subprocess as sp,time,sys,json,traceback
cfg=json.load(open('protocol.json'));lock=open('queue.lock','a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
P('perf').mkdir(exist_ok=True)
for seed in [2711,2712,2713]:
 if seed>2711 and time.time()>cfg['deadline']-3300:break
 arms='base pre17 late transformer pre9 S Taux noloss'.split()
 if seed==2712:arms.reverse()
 if seed==2713:arms=arms[4:]+arms[:4]
 for arm in arms:
  if P('perf',str(seed)+'-'+arm+'.jsonl').exists():continue
  t=time.time()
  if t>cfg['deadline']-1250:sys.exit()
  if sp.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():raise RuntimeError('occupied')
  print(seed,arm,t,flush=True)
  try:sp.run([sys.executable,'-Bu','perf36.py',arm,str(seed)],check=True,timeout=min(500,cfg['deadline']-900-t))
  except Exception:traceback.print_exc()
  print('s',time.time()-t,flush=True)
