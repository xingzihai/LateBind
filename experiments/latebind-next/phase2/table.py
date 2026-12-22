"""Generate the address diagnostic tables from raw COUNT columns on disk."""
from shortcuts import REPORT
from collate import RULES
from collections import defaultdict
import csv
def load(groups):
    data={}
    for source in groups:
        with (REPORT/(source+'.csv')).open() as f:
            for row in csv.DictReader(f):
                m=row.pop('model');s=row.pop('split');v=row.pop('variant')
                data[m,s,v]={k:int(t or 0) for k,t in row.items()}
    return data

def rate(a,b): return '—' if b==0 else f'{100*a/b:.2f}'
def scores(x):
    def r(a,b): return rate(x.get(a,0),x.get(b,0))
    def f(label): return rate(2*x[label+'_tp'],x[label+'_called']+x[label+'_true'])
    return [r('hits','n'),r('concrete_hits','concrete_n'),r('all_docs','docs'),r('pair_hits','pair_n'),
        r('keep_both','keep_n'),r('keep_both','keep_original_ok'),r('change_both','change_n'),
        r('change_both','change_original_ok'),f('unknown'),f('conflict')]
def summarize(data,models,splits,v):
    counts=defaultdict(int)
    for model in models:
        for split in splits:
            for k,val in data[model,split,v].items(): counts[k]+=val
    return scores(counts)
def table(header,rows):
    return '\n'.join(['|'+'|'.join(header)+'|','|---|'+'---:|'*(len(header)-1)]+['|'+'|'.join(row)+'|' for row in rows])+'\n\n'

def run():
    data=load(['base','rules'])
    families={m:[f'{m}-{s}-next-227' for s in (11,23,47)] for m in ('read','post','multi','attention')}
    families.update({r:[r] for r in RULES})
    doc='# 受控位置与反事实诊断\n\n'
    doc+='所有数字为百分比，按严格字符串匹配。每种神经主干用 11、23、47 三个初始化，同一格子分母相等，按样本数求和等于跨种子平均。规则只有一次运行。逐种子整数见 [base.csv](reports/base.csv) 和 [rules.csv](reports/rules.csv)。\n\n'
    doc+='## 第一阶段原题复核\n\n'
    header=['模型','原句式','调参','调参具体','移位具体','移位后原本正确仍对','调参整段','反事实成对','挑战','未知 F1','冲突 F1']
    def base(m,models):
        a=summarize(data,models,['legacy-tune'],'base')
        b=summarize(data,models,['legacy-tune'],'shift')
        c=summarize(data,models,['legacy-same'],'base')
        d=summarize(data,models,['legacy-challenge'],'base')
        return [m,c[0],a[0],a[1],b[1],b[5],a[2],a[3],d[0],a[8],a[9]]
    doc+=table(header,[base(m,models) for m,models in families.items()])
    doc+='反事实成对只取同组、同序号且正确答案变动的题。部分原题的问句随端点改变；更严格的固定问句角色交换见下文。具体题排除未知与冲突。移位后原本正确仍对的分母是全部原先答对的问题，含特殊标签。\n\n'
    doc+='### 各初始化\n\n'
    doc+=table(header,[base(m.split('-next')[0],[m]) for models in families.values() if len(models)>1 for m in models])
    doc+='## 交叉熟悉度\n\n每格 160 篇、480 问。第一位表示姓名，第二位表示陈述句式。F 为训练池内，N 为训练池外。此处保持原问题句式。实体分池按 8,192 个训练问题的正文是否实际出现过姓名判定。两组姓名还使用不同的字符池，所以生字分布也会变。没有对旧的两个分区直接相减。\n\n'
    cells=['FF','NF','FN','NN']
    doc+=table(['模型']+cells,[[m]+[summarize(data,models,[s],'base')[0] for s in cells] for m,models in families.items()])
    doc+='## 按干预报告\n\n四格合计的原题、首尾移位、干扰、改名每种各 1,920 问，包含时间、修正、次序、冲突四类。其余干预仅在时间和修正上使用，每种 960 问。问题改写改变措辞；句序变换会补足主语或换用明确时间词。替换只改一个事实，交换保持字符多重集，删除移除首问所需的证据。改名会相应变换正确答案，计入变更项。\n\n'
    doc+='“稳定”与“改变”分别以答案不变或改变的题为分母，要求原题和变体同时正确。条件列只对其中原本正确的题计算。概率为零和没有相应题目分开显示。\n\n'
    header=['干预','单题','具体','整段','稳定','条件稳定','改变','条件改变','未知 F1','冲突 F1']
    labels=dict(base='原题',shift='移位',insert='变长插入',rename='实体置换',paraphrase='改写',reorder='重排',replace='关键事实替换',swap='交换关系',offset='证据偏移',decoy='同类诱饵',delete='删除证据')
    for m,models in families.items():
        doc+='### '+m+'\n\n'
        lines=[]
        for v,label in labels.items():
            a=summarize(data,models,cells,v)
            lines.append([label]+a[:3]+a[4:])
        doc+=table(header,lines)
    doc+='## 基线解释\n\nq 仅按完整问题记住答案众数。length 增加正文长度，不读文字。position 按问题统计起点与终点偏移和答案长度，特殊标签只投一次票，未见问题和越界均为空答，同票保留首次出现的操作。length_position 额外按长度细分。last 和 related 使用公开名字字符表，分别取末实体和离问题重合双字最近的候选。match 是第一阶段的浅层词汇重合抽取。grammar 是已知合成语法的专用解释器，其高分用于检查标签，不代表通用语言能力。\n'
    (REPORT.parent/'DIAGNOSTICS.md').write_text(doc)
if __name__=='__main__': run()
