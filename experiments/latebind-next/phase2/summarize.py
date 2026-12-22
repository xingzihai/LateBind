"""Condensed tables with raw per-seed files retained in reports."""
import json,csv
from collections import defaultdict
from statistics import mean
from shortcuts import REPORT
from replicate import ALL
from mixture import HEADS

def pct(x): return '%.2f'%(100*x)
def render(d): return '|'+ '|'.join(map(str,d))+'|'
def load(path): return json.loads((REPORT/path).read_text())
def main():
    lines=['# 逐种子补充数据','', '严格完全匹配，数值为百分比。开发与确认分别独立计分。训练速度按实际输入量除以各更新计时之和，未含每 16 步磁盘归档。','']
    by_model=defaultdict(list)
    for part in ['base','offset','other']:
        with (REPORT/(part+'.csv')).open() as f:
            for r in csv.DictReader(f):
                if r['split']=='legacy-tune': by_model[r['model']].append(r)
    assert len(by_model)==33
    lines+=['## 地址实验','', '均用 8192 题、128 次更新。顺序列只改变批次顺序。名字中的 now、next、mean 分别表示当前字、下一位置和两者均值。','',
        '|主干|初值|地址|顺序|原题|具体|移位具体|整段|反事实双对|','|---|---:|---|---:|---:|---:|---:|---:|---:|']
    for m,rows in sorted(by_model.items()):
        a,b=sorted(rows,key=lambda r:r['variant'])
        def rate(row,u,v): return pct(int(row[u] or 0)/int(row[v]))
        lines.append(render([*m.split('-'),rate(a,'hits','n'),rate(a,'concrete_hits','concrete_n'),rate(b,'concrete_hits','concrete_n'),
                             rate(a,'all_docs','docs'),rate(a,'pair_hits','pair_n')]))
    training=load('mix-training.json')
    lines+=['','## 联合训练','', '生成类监督含终止符。抽取按两端标签计，实际损失为所有合法起止对联合边缘似然。峰值为单个训练进程的最大常驻内存。','',
            '|实验|输入|监督|位置/秒|峰值 MiB|','|---|---:|---:|---:|---:|']
    for name,t in sorted(training.items()):
        lines.append(render([name,t['positions'],t['labels'],round(t['training_positions_s']),round(t['peak_kib']/1024,1)]))
    for split in ['dev','confirm']:
        lines+=['','## '+('开发' if split=='dev' else '内部确认'),'',
                '双对按反事实组计。未知和冲突列为标签 F1。问答吞吐采用长度排序、最多 32 条同批的端到端解码，不含读盘和评测打分。开发速度包含 256 条真实短答，确认速度全为合成题。表中准确率仅计算合成题，真实短答另列。','',
                '|实验|总分|双对|连续|需组合|特殊|未知 F1|冲突 F1|题/秒|正确题/秒|峰值 MiB|',
                '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        pool=defaultdict(list)
        for name in sorted(training):
            d=load(name+'-'+split+'.json')
            assert d['weights_sha256']==training[name]['sha256']
            b=d['by_type']
            c=d['counts']
            def f(k): return 2*c[k+'_tp']/max(1,c[k+'_called']+c[k+'_true'])
            a=b['all_synthetic']
            vals=[a['em'],d['pair_accuracy'],b['literal']['em'],b['composed']['em'],b['special']['em'],f('unknown'),f('conflict')]
            if name.startswith('mix-read-'): pool[name.split('-')[2]].append(vals)
            natural=b.get('cmrc',dict(n=0,hits=0))
            lines.append(render([name,*map(pct,vals),round((a['n']+natural['n'])/d['seconds'],2),
                                 round((a['hits']+natural['hits'])/d['seconds'],2),round(d['peak_kib']/1024,1)]))
        for key,values in sorted(pool.items()):
            assert len(values)==3
            lines.append(render([key+' 三种子均值',*[pct(mean(x)) for x in zip(*values)],'—','—','—']))
    lines+=['','## 真实短答','', '第一阶段 CMRC 内部调参集，固定前缀 168 字，参考答案任一完全匹配算对。可见子集有一个或多个参考答案出现在前缀内。','',
            '|实验|全体答对数|总分|字符 F1|可见子集|不可见子集|','|---|---:|---:|---:|---:|---:|']
    for name in sorted(training):
        d=load(name+'-dev.json')['by_type']
        a=d['cmrc']
        lines.append(render([name,str(a['hits'])+'/'+str(a['n']),pct(a['em']),pct(a['f1']),pct(d['visible']['em']),pct(d['hidden']['em'])]))
    lines+=['','## 两通道共同使用的后验概率','', '只看内部确认，固定正确答案，不计算终止动作。分母分别为全部题目、正文无连续答案的具体题、该子集自由解码正确的题目。','',
            '|实验|全体|组合题|组合题命中数|命中组合题|','|---|---:|---:|---:|---:|']
    for h in ('token','span'):
        for s in [11,23,47]:
            name=f'mix-read-{h}-{s}'
            d=load(name+'-channels.json')['posterior']
            v=d.get('composed-correct')
            lines.append(render([name,pct(d['all']['mixed']),pct(d['composed']['mixed']),v['n'] if v else 0,pct(v['mixed']) if v else '—']))
    (REPORT.parent/'SEEDS.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__': main()
