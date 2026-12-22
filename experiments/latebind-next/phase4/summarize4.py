"""Render exact development and internal confirmation tables from raw counts."""
from analyze4 import *
def readtable(name):
    with (REP/name).open() as f:return list(csv.DictReader(f))
def print_table(doc,cols,rows):
    doc.extend(['','|'+'|'.join(cols)+'|','|---|'+'---:|'*(len(cols)-1)])
    for row in rows:doc.append('|'+'|'.join(map(str,row))+'|')
    doc.append('')
def pct(a):return f'{100*float(a):.2f}'
def summarise(split):
    def data(kind):return readtable(split+'-'+kind+'.csv')
    main=data('main')
    ids=list(dict.fromkeys(r['model'] for r in main))
    def label(n):
        mode,_,arm,s,o,*head=n.split('-')
        return '-'.join([mode,arm,o]+head)
    groups=list(dict.fromkeys(map(label,ids)))
    def rate(rs,k,total):
        denom=sum(int(r[total]) for r in rs)
        return pct(sum(int(r[k]) for r in rs)/denom) if denom else '—'
    def sel(n,p):return [r for r in main if label(r['model'])==n and r['panel']==p]
    doc=['# '+('开发' if split=='dev' else '一次内部确认')+'分区详表','',
      '比例为百分数，差值为百分点。表内每个训练配置对 11、23、47 取均值。读头默认为 mean。逐次记录见 [主面板](reports/'+split+'-main.csv)、[矩形](reports/'+split+'-rect.csv)、[谓语](reports/'+split+'-grid.csv)。空格用破折号表示未测。','',
      '## 人名交叉']
    rows=[]
    for n in groups:
        row=[n]
        for p in MAIN:
            rs=sel(n,p)
            row += [rate(rs,k,d) for k,d in [('four','groups'),('both','docs'),('dual','docs')]]
        rows.append(row)
    print_table(doc,['配置']+[t+k for t in ['异','首','末'] for k in ['四问','双对','双正']],rows)
    doc+=['## 每次初始化与批次','', '下列全为严格四问正确组数，各格分母 512。']
    print_table(doc,['模型','两字均异','同首字','同末字'],[[n]+[next(x['four'] for x in main if x['model']==n and x['panel']==p) for p in MAIN] for n in ids])
    doc+=['## D 和 H 的成对比较','', '每格为估计值及 95% 重采样区间。lastpair 按同末姓名对分组，story 按 256 个母故事分组。']
    rows=[]
    for m in ['read','multi','attention']:
        t=data(m+'-paired')
        for order in (['331','907','all'] if m=='read' else ['331']):
            for unit in ['story','lastpair']:
                row=[m+' '+order+' '+unit]
                for k in ['gain_diff_four','gain_first_four','gain_last_four','delta_four','gain_last_dual']:
                    r=next(x for x in t if x['order']==order and x['seed']=='all' and x['unit']==unit and x['metric']==k)
                    row.append(pct(r['estimate'])+' ['+pct(r['lo'])+', '+pct(r['hi'])+']')
                rows.append(row)
    print_table(doc,['配对','异 H−D','首 H−D','末 H−D','Δ','末双正 H−D'],rows)
    doc+=['## 多人与其他条件','', '除三人六问、四人八问与无关保持外，其余均为四问。保持率按三个初值的原题正确数加权。']
    rows=[]
    for n in groups:
        if not sel(n,'rect3'):continue
        row=[n]
        for p in FULL[3:]:
            rs=sel(n,p)
            row.append(rate(rs,'kept','kept_n') if p in ('neutral','yesterday') else rate(rs,'all','groups'))
        rows.append(row)
    print_table(doc,['配置','重组','倒序','变长','三人','四人','已见三人','已见四人','无关人','昨日','遮名','错名'],rows)
    doc+=['## 同末错误和边界','', '双正却失败计正文数，每组三初值共 3072 篇，后四列是这些正文中的错误问数。']
    rows=[]
    for n in groups:
        rs=sel(n,'last')
        rows.append([n,rate(rs,'em','questions')]+[sum(int(r[k]) for r in rs) for k in ['competition','dual_special','dual_other_city','dual_length','dual_offset']])
    print_table(doc,['配置','单题','双正未双对','标签','对方','长度','错位'],rows)
    doc+=['## 受控谓语','', '每个初值前 32 个母故事，原时间词、时间在前、干扰在末、只改今日。保留后两种问法的区别。完整交叉和配对差见 [分格](reports/'+split+'-factorial.csv) 与 [对照](reports/'+split+'-contrasts.csv)。']
    rows=[]
    for r in data('factorial'):
        if r['panel'].endswith('0-0-2-plain'):rows.append([r['arm'],r['panel'].split('-')[1]]+[pct(r[k]) for k in ['em','dual','both','four']])
    print_table(doc,['组','词','单题','双正','双对','四问'],rows)
    doc+=['## 线性探针','', '同末字，首字、末字及完整姓名正确率。每个初值 256 问。oracle_key 依赖已知正确起点，仅用于诊断。']
    rows=[]
    for arm in ('D','H'):
        for state in ('before_name','name','final','query','oracle_key'):
            a=[x for x in data('probe') if '-'+arm+'-' in x['model'] and x['panel']=='last' and x['state']==state]
            rows.append([arm,state]+[rate(a,k,'n') for k in ['first','last','whole']])
    print_table(doc,['组','节点','首字','末字','完整姓名'],rows)
    (DIR/(split.upper()+'.md')).write_text('\n'.join(doc)+'\n')
if __name__=='__main__':summarise(sys.argv[1])
