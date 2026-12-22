"""Presentation tables from saved aggregates. No access to network outputs or confirmation loader."""
from data5 import *
import statistics as stat
def readtab(p):return list(csv.DictReader((REP/(p+'.csv')).open()))
def pct(n,m):return f'{100*n/m:.2f}' if m else '—'
def block(head,rows):return '\n'.join(['|'+'|'.join(map(str,x))+'|' for x in [head,['---']+['---:']*(len(head)-1),*rows]])
def run(split):
    data=readtab(split+'-main')
    main={(r['model'],r['panel']):r for r in data}
    intervals=readtab(split+'-paired')
    stable=readtab(split+'-stable')
    fits=readtab('fit')
    find=lambda a,p,k:next(r for r in stable if r['arm']==a and r['metric']==k and r['panel']==p)
    doc=['# '+('内部确认' if split=='confirm' else '开发')+'逐项核算',
         '单次均为 256 簇、512 组、1024 篇。每臂六个终点重复同一批题，汇总分母为 3072 组、6144 篇。单题数随人物数变化。百分比均用未取整计数计算。']
    rows=[]
    for s,o in CONFIG:
        y=[int(main[name(a,s,o),'last']['all']) for a in 'ABC']
        rows.append([s,o,*y,f'{100*(y[2]-y[1])/512:+.2f}',*[main[name(a,s,o),'rect4']['all'] for a in 'ABC']])
    doc+=['## 六个配对','各项为四问或八问全对的分子。差值单位为百分点。',block(['初值','批序','同末 A','B','C','C−B','四人 A','B','C'],rows)]
    names=dict(diff='两字均异',first='同首',last='同末',rect3='三人',rect4='四人',seen='已见新搭档',reverse='今日在先',neutral='换无关人物',mask='遮名')
    rows=[]
    pooled=[]
    for p in PAN:
        for a in 'ABC':
            part=[main[name(a,s,o),p] for s,o in CONFIG]
            tot=lambda k:sum(int(r[k]) for r in part if r.get(k))
            vals={k:tot(k) for k in part[0] if k not in ['model','step','panel']}
            pooled.append(dict(arm=a,panel=p,**vals))
            rows.append([names[p],a,tot('all'),pct(tot('em'),tot('questions')),pct(tot('both'),tot('docs')),
                        pct(tot('all'),tot('groups')),pct(tot('rank'),tot('docs')),pct(tot('changed'),tot('changed_n')),
                        pct(tot('kept'),tot('kept_n'))])
    table(split+'-pooled.csv',pooled)
    doc+=['## 终点汇总','候选为全篇各人均排对。换答比较实际字符串。保持以异名原题单问正确为分母。',block(['条件','臂','全对组','单题 %','全篇 %','全组 %','候选 %','换答 %','保持 %'],rows)]
    rows=[]
    for p in MAIN+['rect3','rect4']:
        for a in 'ABC':
            r=find(a,p,'group')
            z=lambda k:'—' if r[k]=='undefined' else f'{float(r[k]):.2f}'
            rows.append([names[p],a,r['zero']]+[z(k) for k in ('mean','median','min','max','order331','order907','worst','gap11','gap23','gap47','gap_median','top_share')])
    doc+=['## 稳定性','极差相关指标取各模型全组成绩。批序差取绝对值。最高贡献为最多的一次占总成功数的比例。',block(['条件','臂','零次','平均','中位','最低','最高','331','907','最差批序','差11','差23','差47','差中位','最高贡献'],rows)]
    rows=[]
    for r in intervals:
        if r['metric']=='group' and r['subset']=='all':
            rows.append([names[r['panel']],r['contrast'],r['unit'],r['n']]+[f'{float(r[k]):+.2f}' for k in ['estimate','low','high']])
    doc+=['## 主要配对区间','单位为百分点。10000 次重采样，按故事簇或身份组合。三人按所在完整矩形归组。',block(['条件','差','单位','数量','估计','下界','上界'],rows)]
    rows=[]
    for r in pooled:
        if r['panel'] in ['last','rect4','reverse']:
            rows.append([names[r['panel']],r['arm'],r['rank'],r['both'],r['lost'],pct(r['lost'],r['rank'])]+[r[k] for k in ['person','yesterday','endpoint','punctuation','other','special']])
    doc+=['## 错误定位','候选全正、自由全对与全正后失败按篇计。其后百分比以全正篇数为分母，最后六列按所有错误问题计。',block(['条件','臂','候选','自由','失败','失败 %','另人','昨日','端点','标点','其他','特殊'],rows)]
    rows=[]
    for n in NAMES:
        t=info(n)[3]
        r=[int(f['hits']) for f in fits if f['model']==n and int(f['step'])==t]
        assert len(r)==4
        rows.append([n,*r,'是' if r[0]<.8*512 else '否']+[main[n,p]['all'] for p in MAIN+['rect3','rect4']])
    doc+=['## 拟合与迁移','P0–P3 为 64 簇各 512 问的单问命中。只有 C 训练了后面三块。其余五列是 512 组的严格命中数。',block(['模型','P0','P1','P2','P3','欠拟合','异','首','末','三人','四人'],rows)]
    (DIR/(split.upper()+'.md')).write_text('\n\n'.join(doc)+'\n')
if __name__=='__main__':
    import sys
    run(sys.argv[1])
