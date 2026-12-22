"""Generate reader tables from the actual per-run denominators and paired intervals."""
from freeze3 import *
def row(*cells):return '|'+ '|'.join(str(x) for x in cells)+'|'
def pct(x):return '—' if x is None else '%.2f'%(100*x)
def detail(split):
    summary=totals(split,ALL)
    results=matrix(split,ALL)
    doc=['# '+('开发分区' if split=='dev' else '内部确认分区')+'明细','',
         '表中准确率或比例均为百分比。除逐初值表外先独立计分，再对 11、23、47 等权平均。置信区间为 5000 次按故事簇配对重采样，条件为固定三次初始化。含原始分母、分位数及每次初始化的 [逐项记录](reports/'+split+'.csv)、[差值](reports/'+split+'-paired.csv)、[模板分层](reports/'+split+'-forms.csv)。','',
         '## 主面板','',
         '|模型、任务、顺序|四问|单题|同文双对|跨交换双对|换答|两候选双正|无关保持|双正但抽取失败|平局/问|',
         '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k,v in summary.items():
        d=v['novel']
        doc.append(row(k,*[pct(d[f]['macro']) for f in ['four','em','both','person','changed','dual','retained','competition','tie']]))
    doc+=['','## 初始化与批次','',
         '|配置|四问 11|四问 23|四问 47|双正 11|双正 23|双正 47|','|---|---:|---:|---:|---:|---:|---:|']
    for k,v in summary.items():
        doc.append(row(k,*[pct(x) for f in ['four','dual'] for x in v['novel'][f]['seeds']]))
    doc+=['','## 其他面板','',
          '下表用四问全对率。三人面板的四问固定两位目标。另列每篇三人全对率和交换前后六问全对率。代称、指代与直接人名分开。','','|配置|同句式|倒序|共享字|三人四问|三人全对|六问|别名|指代|变长动词|遮名|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k,v in summary.items():
        if 'same' not in v:continue
        doc.append(row(k,*[pct(v[p]['four']['macro']) for p in ['same','reverse','shared','third']],
          pct(v['third']['all_three']['macro']),pct(v['third']['all_six']['macro']),
          *[pct(v[p]['four']['macro']) for p in ['alias','pronoun','verb','mask']]))
    doc+=['','## 未见表达及姓名重叠','',
       '模板编号见 [口径](METHODS.md)。每种句式每初值 128 个四问组。两类共享各 256 组。','','|配置|1|2|3|4|同首字|同末字|',
       '|---|---:|---:|---:|---:|---:|---:|']
    form=defaultdict(lambda:defaultdict(list))
    for r in csv.DictReader((REP/(split+'-forms.csv')).open()):
        form[group(r['model'])][(r['partition'],int(r['level']))].append(int(r['four'])/(2*int(r['clusters'])))
    for k,v in form.items():
        doc.append(row(k,*[pct(np.mean(v[code])) if code in v else '—' for code in
                           [('form',j) for j in range(1,5)]+[('character',1),('character',0)]]))
    doc+=['','## 成对差值','',
        '左边减右边，单位为百分点。胜负按每簇两个镜像、三个初始化均值比较。未校正多重比较。','','|左|右|四问差值|95% 区间|胜/负/平簇|','|---|---|---:|---:|---:|']
    for r in csv.DictReader((REP/(split+'-paired.csv')).open()):
        if r['seed']=='macro' and r['metric']=='four':
            doc.append(row(r['left'],r['right'],pct(float(r['difference'])),pct(float(r['lo95']))+' 至 '+pct(float(r['hi95'])),
                       '/'.join(r[k] for k in ['win_clusters','loss_clusters','ties'])))
    doc+=['','## 基线','',
       '固定首人和末人直接获知被问两人的候选位置。固定首尾区间只按预设坐标截取。nearest 与 clause 使用城市词表并重读。label 为标签生成器。','','|策略|单题|四问|同文双对|跨交换双对|换答|无关保持|','|---|---:|---:|---:|---:|---:|---:|']
    for k,v in json.loads((OUT/'rules'/split/'metrics.json').read_text()).items():
        doc.append(row(k,*[pct(fraction(v['novel'][f])) for f in ['em','four','both','person','changed','retained']]))
    doc+=['','## 错误定位','',
       '以下按初值给出整数。未换答但分差变、双正但失败各以 1024 对为分母。其余按 2048 问计。末四列专看本问在二选一中选对却自由抽取错误的情况。','',
       '|模型|未换答但分差变|双正但失败|单问分差正|特殊|对方|长度错误|其他二字|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for k,v in results.items():
        x=v['novel']['counts']
        doc.append(row(k,*[x[f][0] for f in ['score_change_same','competition','positive','positive_special','positive_opponent','positive_boundary','positive_other']]))
    (DIR/(split.upper()+'.md')).write_text('\n'.join(doc)+'\n')
if __name__=='__main__':detail(sys.argv[1])
