"""Insert reproducible tables into REPORT.md."""
from pathlib import Path
import json, csv,re,statistics as st
D=Path(__file__).resolve().parents[1]
M=D/'metrics'
exp=json.loads((M/'experiment_summary.json').read_text())
conf=json.loads((D/'configs/training_runs.json').read_text())
ev=list(csv.DictReader(open(M/'evaluation_metrics.csv')))
bench=list(csv.DictReader(open(M/'inference_benchmarks.csv')))
def tab(headers,lines):
    row=lambda r:'| '+' | '.join(map(str,r))+' |'
    return '\n'.join([row(headers),row(['---']+['---:']*(len(headers)-1)),*map(row,lines)])
def fmt(v):return f'{v:,}' if v is not None else '—'
def rate(a,n):return f'{int(a)}/{int(n)} ({100*int(a)/int(n):.2f}%)'
def get(k,ds,g='ALL',m='late',mode='endpoint'):
    matches=[r for r in ev if (r['experiment'],r['suite'],r['group'],r['model'],r['mode'])==(k,ds,g,m,mode)]
    assert len(matches)==1,(k,ds,g,m,mode,len(matches))
    return matches[0]
def stat(k,ds,g,mode='endpoint'):
    a=get(k,ds,g,mode=mode);b=get(k,ds,g,'transformer',mode)
    return [rate(x['passed_tasks'],x['n']) for x in (a,b)]+[' / '.join(a[i] for i in ('both','late_only','other_only','neither')),f"{float(a['diff_pp']):+.2f}",f"{float(a['mcnemar_exact']):.4g}"]
labels=['分组','LateBind','Transformer','同对 / 仅 L / 仅 T / 同错','差 pp','配对 p']
def main():
    t={}
    keys=['V2','V30','V31','V32','V33','V34']
    ts=[]
    for k,r in exp.items():
        if 'resume' in k:continue
        ts.append([k,r['seed'],len(r['arms']),fmt(r['steps']),fmt(r['seen']),fmt(r['supervised']),f"{r['elapsed_s']:.2f}",f"{r['progress_tokens_s']:,.0f}",round(r['alloc_peak_MiB'],1) if r['alloc_peak_MiB'] else '未录'])
    t['train']=tab(['编号','种子','臂','步数','输入/版','监督/版','训练秒','输入/s','分配峰 MiB'],ts)
    t['loss']=tab(['编号','LateBind 前 100 → 后 100','Transformer 前 100 → 后 100'],[[k,*[' → '.join(f'{x:.5f}' for x in exp[k]['window_mean'][m]) for m in ('late','transformer')]] for k in keys])
    t['v2']=tab(labels,[[g,*stat('V2',ds,g,mode)] for ds,g,mode in [('dev78','ALL','audit'),('legacy32','controlled','endpoint'),('legacy32','reworded','endpoint'),('v2-space','space','endpoint'),('v2-drop_dot','drop_dot','endpoint'),('v2-extra','extra','endpoint'),('variants','D','audit'),('variants','E','audit'),*[('rename_stress',g,'audit') for g in ('arr/msg/t','numbers/line/num','records/buf/base','z/z/z')],('legacy32','mbpp','endpoint'),('reg32','ALL','audit')]]).replace('| ALL |','| 开发集 |',1).replace('| ALL |','| 新题 ABC |')
    lines=[]
    for k in ['P0','P1','C0','V30','V31','V32','V33','V34']:
        for g in ['iid','rewrite','rename','composition','family']:
            lines.append([k+' '+g,*stat(k,'dev32' if k in keys[-3:] else 'r1',g)])
    t['r1']=tab(labels,lines)
    t['legacy']=tab(labels,[[k+' '+g,*stat(k,'legacy32',g)] for g in ('controlled','reworded','mbpp') for k in ('V2','V32','V33','V34')])
    t['abc']=tab(labels,[[k+' '+g,*stat(k,'reg32',g,'audit' if k=='V2' else 'endpoint')] for k in ['V2','P0','P1','C0','V30','V31','V32','V33','V34'] for g in ['A','B','C','ALL']])
    t['blind']=tab(labels,[[k+' '+g,*stat(k,g,'ALL')] for k in ['V32','V33','V34'] for g in ['h1','h2','h3'][:int(k[-1])-1]]+[[g,*stat('V34','h3',g)] for g in ('exclude_058','exclude_progression')])
    t['shift']=tab(labels,[[k+' '+ds+' '+g,*stat(k,ds,g,'prior' if prior else 'endpoint')] for ds,start in [('new33',33),('extra33',33),('novel34',34)] for j in range(start-1,35) for k,prior in [(f'V{j}',j<start)] for g in ['ALL','all_forms']]+[[g,*stat('V34','novel34',g)] for g in ('ask34','neg34','implicit34','math34')])
    t['names']=tab(labels,[[k+' '+g,*stat(k,'dev32',g)] for k in ['V32','V33','V34'] for g in ('fresh','two','swap','both_orders')])
    details=[]
    for k in keys:
        pairs=([('legacy32','controlled'),('legacy32','reworded'),('legacy32','mbpp')] if k=='V2' else [('r1','ALL')] if k in keys[1:3] else [('dev32','ALL'),('legacy32','mbpp'),('h'+str(int(k[-1])-1),'ALL')])
        if k in ('V33','V34'):pairs.append(('new33' if k=='V33' else 'novel34','ALL'))
        for ds,g in pairs+[('reg32','ALL')]:
            for m in ('late','transformer'):
                r=get(k,ds,g,m,'audit' if k=='V2' and ds=='reg32' else 'endpoint')
                details.append([f"{k} {g if ds=='legacy32' else ds}",m,*[rate(r[x],r['n']) if r.get(x) else '—' for x in ('parsed','eos')],rate(r['passed_cases'],r['cases'])])
    t['details']=tab(['编号与分组','模型','语法可解析','EOS','单个用例'],details)
    t['pilot']=tab(['版本与题组','监督或主版','无监督槽','原九槽','Transformer'],[[k+' '+ds+' '+g,*[rate(sum(int(get(k+'-'+str(seed),ds,g,m)['passed_tasks']) for seed in (2702,2703,2704)),3*int(get(k+'-2702',ds,g,m)['n'])) if m in exp[k+'-2702']['arms'] else '—' for m in ('late','noloss','base','transformer')]] for k in keys[-3:] for ds,g in [('dev32','fresh'),('dev32','both_orders'),('dev32','family'),('dev32','rewrite')]+([('new33','ALL'),('new33','all_forms')] if k=='V33' else [('new33','ALL'),('novel34','ALL'),('novel34','all_forms')] if k=='V34' else [])])
    samples=[]
    for k in ('V2','V30','V32','V33','V34'):
        src=exp[k]['source_nonpad_logged']
        for n,value in src.items():
            samples.append([k,n,conf[k]['cycle'].count(n) if 'cycle' in conf[k] else dict(mix=3,oci=4,mbpp=1).get(n,'—'),fmt(value),f"{100*value/sum(src.values()):.2f}%"])
    t['sources']=tab(['编号','来源','每周期步数','实抽输入','占比'],samples)
    def pick(k,m,kind,n=128,p=26):
        tag='V30' if k=='V31' and m=='transformer' else k
        return next(x for x in bench if (x['experiment'],x['model'],x['test'],x['batch'],x['prompt_tokens'])==(tag,m,kind,str(n),str(p)))
    def vec(x,names):return [f"{float(x[q]):,.2f}" if x[q] else '—' for q in names]
    mainperf=[]
    for k in ['V2','R0','P0','P1','C0',*keys[1:]]:
        for n in (1,8,32,128):
            for m in ('late','transformer'):
                kind='retest' if k=='R0' else 'main'
                x,y=[pick('V2' if k=='R0' else k,m,label+'_'+kind,n) for label in ('fixed','natural')]
                mainperf.append([k,n,m[0].upper(),*vec(x,('decode_tokens_s','prefill_ms','tpot_ms','cache_KiB')),*vec(y,('requests_s','ttft_ms','p50_ms','p95_ms','p99_ms'))])
    t['speed']=tab(['权重','路','版','解码/s','预填','TPOT','KiB','请求/s','TTFT','P50','P95','P99'],mainperf)
    t['length']=tab(['V100 权重','提示长','版','预填 ms','解码/s','状态 KiB','额外峰 MiB'],[[('V2 换卡' if k=='V2' else k),n,m[0].upper(),*vec(pick(k,m,'length',1,n),('prefill_ms','decode_tokens_s','cache_KiB','extra_MiB'))] for k in keys for n in (128,512,1024,2000) for m in ('late','transformer')])
    t['traffic']=tab(['版本','提示','版','通过请求/全部','正确/s','完成/s','TTFT','P50','P95','P99'],[[k,p,m[0].upper(),rate(r['correct_total'],r['n_requests']),*vec(r,('correct_s','requests_s','ttft_ms','p50_ms','p95_ms','p99_ms'))] for k in keys[1:] for p in ([33,'45-68'] if k=='V34' else [33]) for m in ('late','transformer') for r in [pick(k,m,'graded' if p==33 else 'mixed',128,p)]])
    for key,v in t.items():
        (D/'metrics'/(key+'.md')).write_text(v+'\n')
    report=D/'REPORT.md'
    if report.exists():
        text=report.read_text()
        for key,v in t.items():
            a,b='<!-- '+key+' -->','<!-- /'+key+' -->'
            text=re.sub(re.escape(a)+'.*?'+re.escape(b),lambda _:a+'\n'+v+'\n'+b,text,flags=re.S)
        report.write_text(text)
    print('generated',list(t))
if __name__=='__main__':main()
