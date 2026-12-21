from pathlib import Path as P
import csv,json,statistics as st
def tab(header,rows):
 row=lambda z:'| '+' | '.join(map(str,z))+' |'
 return '\n'.join([row(header),row(['---']*len(header))]+list(map(row,rows)))
rs=list(csv.DictReader(open('results.csv')))
def stat(g,a,n,s,k):
 rows=[r for r in rs if r['group']==g and r['arm']==a and r['suite']==s and r['metric']==k and int(r['seed'])<=2710+n]
 assert len(rows)==n
 return str(sum(int(r['ok']) for r in rows))+'/'+str(sum(int(r['n']) for r in rows))
ts=[]
for n in [3,5]:
 for g in ('AFMB' if n==3 else 'AFM'):
  for a in (['late','S','R','R0'] if g=='B' else ['late','base','noloss','transformer']):
   ts.append([n,g,a]+[stat(g,a,n,s,k) for s,k in [('mid','ALL'),('novel34','ALL'),('novel34','all_forms'),('panel35','bridge_all'),('panel35','swap_semantic'),('panel35','scope_semantic'),('dev32','both_orders')]])
r=tab(['种子数','组','臂','40M 逐提示','100M 逐提示','四措辞同过','bridge 全过','swap 双向','scope 双义','双参双序'],ts)
di=list(csv.DictReader(open('did.csv')))
t=[]
for n in [3,5]:
 for a in ['late','base','noloss','transformer']:
  for mode in ['symbols','words']:
   d=[x for x in di if int(x['seed'])<=2710+n and x['arm']==a and x['mode']==mode]
   t.append([n,a,mode]+['%.2f'%st.mean(float(z[k]) for z in d) for k in ['F_filter','F_action','M_filter','M_action','diff_pp']])
dt=tab(['种子数','臂','题面','F 筛先 %','F 算先 %','M 筛先 %','M 算先 %','差之差 pp'],t)
runs=[]
for tag in ['','2712','2713']:
 runs.extend(csv.DictReader(open('performance'+tag+'.csv')))
with open('benchmarks.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=list(runs[0]));w.writeheader();w.writerows(runs)
t=[]
for seed in ['2711','2712','2713']:
 for a in ['late','base','transformer','S','R']:
  z=[x for x in runs if x['seed']==seed and x['arm']==a]
  assert len(z)==8
  m=next(x for x in z if x['kind']=='mixed')
  l=next(x for x in z if x['length']=='2000')
  t.append([seed,a,*[round(float(x['tps'])) for x in z if x['kind']=='fixed'],round(float(l['prefill_ms']),2),int(float(l['cache_bytes_per_session']))//1024,m['correct']+'/768',*[round(float(m[k]),2) for k in ('correct_s','p50_ms','p95_ms')]])
pt=tab(['种子','臂','1 tok/s','32 tok/s','128 tok/s','2000 预填充 ms','末态 KiB','正确数','正确/s','P50 ms','P95 ms'],t)
p=P('report.in')
s=p.read_text().replace('<!-- TABLES -->',r).replace('<!-- DID -->',dt).replace('<!-- PERF -->',pt)
P('REPORT.md').write_text(s)
