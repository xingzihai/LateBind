import csv,statistics as st
from pathlib import Path as P
read=lambda name:list(csv.DictReader(open(name+'.csv')))
data=read('evaluation');perf=read('performance')
def table(header,rows):
 return '|'+header+'|\n'+'|---'*(1+header.count('|'))+'|\n'+''.join('|'+'|'.join(map(str,r))+'|\n' for r in rows)
def agg(g,a,k,n=100,suite='novel34',last=2713):
 z={(r['seed']):r for r in data if r['group']==g and r['arm']==a and r['metric']==k and r['suite']==suite and int(r['M'])==n and int(r['seed'])<=last}
 return sum(int(r['ok']) for r in z.values())
arms='base S late noloss pre9 pre17 transformer Taux'.split()
main=table('组|模型|单条 /384|四式 /96|桥接 /384|桥接全 /96|互换双向 /384|作用域双向 /96|dev32|reg32|new33|extra33',[[g,a,agg(g,a,'ALL'),agg(g,a,'all_forms'),*[agg(g,a,k,suite='panel35') for k in ['bridge','bridge_all','swap_semantic','scope_semantic']],*[agg(g,a,'ALL',suite=k) for k in ['dev32','reg32','new33','extra33']]] for g in 'AFM' for a in arms if not (g=='A' and a=='Taux')])
curve=table('组|臂|20M|40M|60M|80M|100M',[[g,a,*[agg(g,a,'ALL',n,last=2715) for n in range(20,101,20)]] for g in 'AFM' for a in ['late','base','transformer','noloss']])
def speed(a,k,n,col):
 vals=[float(r[col]) for r in perf if r['arm']==a and int(r['batch'])==n and r['kind']==k and r['length'] in ('26','')]
 return round(st.median(vals),2)
speedtable=table('臂|固定 1|固定 32|固定 128|混合 1|混合 32|混合 128|补位 32|补位 128|补位 128 P99 ms|补位 128 峰值 MiB',[[a,*[speed(a,'fixed',n,'tps') for n in [1,32,128]],*[speed(a,'mixed',n,'correct_s') for n in [1,32,128]],*[speed(a,'continuous',n,'correct_s') for n in [32,128]],*[speed(a,'continuous',128,k) for k in ['p99_ms','peak_MiB']]] for a in arms if any(r['arm']==a for r in perf)])
print(main,curve,speedtable)
p=P('repo/research/V3.6/REPORT.md')
if P('report.in').exists():p.write_text(P('report.in').read_text().replace('@main',main).replace('@curve',curve).replace('@speed',speedtable))
