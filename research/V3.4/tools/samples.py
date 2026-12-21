"""Re-score selected stored outputs only via the project's isolated Linux worker."""
from pathlib import Path as P
import json,sys
D=P(__file__).resolve().parents[1]
R=D/'raw'
sys.path.insert(0,str(D.parents[1]/'LateBind-Coder-V3'))
from grade import sandbox,grade
cmd=sandbox()
common='r1-list-plus-10-23-ge-2'
def read(p):return list(map(json.loads,p.read_text().splitlines()))
meta=json.loads((D/'metrics/experiment_summary.json').read_text())
records=[]
def sample(k,g,id,text):
    if k=='V2':
        pp=R/'v2-audit/observed/predictions.jsonl'
        q=R/'v2-audit/suite.jsonl'
    elif k in ['V30','V31']:
        arm='span' if k=='V31' else 'candidate'
        pp=next((R/'formal-s2702-5m').glob('v3?-tests/'+arm+'-dev*jsonl'))
        q=R/'r1-v1/dev-r1.jsonl'
    else:
        ds=('h3' if id.startswith('H3') else 'reg32' if len(id)==3 else 'new33' if g.startswith('new-') else 'novel34' if g.endswith('34') else 'dev32')
        q=R/('v'+k[1:]+'-100m')/(ds+'.jsonl')
        pp=q.parent/'scores'/('long-'+q.name)
    def find(p):
        matches=[r for r in read(p) if r['id']==id and r.get('change',r.get('split',g))==g]
        assert len(matches)==1,(p,id,g,len(matches))
        return matches[0]
    r,t=find(pp),find(q)
    if 'sig' in r:assert (r['sig'],r['body'],r['task'])==(t['sig'],t['body'],t['task'])
    ref=t['sig']+'\n'+t['body']
    row={**{x:meta[k][x] for x in ('experiment','version','device','seed','budget_tokens','seen')},
         'source':str(pp.relative_to(D)),'suite_file':str(q.relative_to(D)),'group':g,'id':id,'task':t['task'],'sig':t['sig'],
         'reference':ref,'tests':t['tests'],'analysis':text}
    assert grade(cmd,[(ref,t['tests'])])[0]==['pass',len(t['tests'])]
    for m in ['late','transformer']:
        y=r[m]
        cases=grade(cmd,[(y['code'],[a]) for a in t['tests']])
        assert sum(b for a,b in cases)==y['passed']
        row[m]=dict(y,failures=[dict(case=i+1,args=a,expected=b,reason=why) for i,((a,b),(why,ok)) in enumerate(zip(t['tests'],cases)) if not ok])
    records.append(row)
sample('V2','A','A04','两者都把增量 3 也当成阈值，漏掉 3 到 10。与后面的 V3.4 记录对照。')
sample('V30','composition','r1-sum-times-3-17-gt-3','两版都保留严格大于、不可整除、乘法和求和，属于限定运算的未见组合。')
sample('V30','rename',common,'两者都读了未定义的 vals。LateBind 还少了增量，另一版用错增量。')
sample('V31','rename',common,'跨度槽仍然产生未定义名字。Transformer 输出与 V3.0 同题一致。')
sample('V32','rename',common,'两者都能展开相同的形参引用，改名成功。训练量和数据也发生了变化。')
sample('V30','rewrite',common,'把筛选放在句首，两者都能正确生成。')
sample('V32','rewrite',common,'与 V3.0 同题对比明显退化。两版筛出了偶数，丢掉阈值，增量也不对。')
sample('V34','rewrite',common,'同题恢复，已见同类训练改写，属于回归结果。')
sample('V30','family','lag-2-sum-list','LateBind 只抄回原列表，Transformer 只求和，均未构造偏移配对。')
sample('V32','family','lag-2-sum-list','两版都采用切片加 zip 实现偏移配对。新增了相关步长和配对训练。')
sample('V33','new-reverse',common,'LateBind 只保留奇数，漏掉阈值与加法。Transformer 算对元素却把列表求和。')
sample('V34','A','A04','相对 V2，LateBind 同时选对增量和阈值，Transformer 把阈值也作为增量。')
sample('V34','B','B18','LateBind 先切片再平方，Transformer 以无关的阈值过滤代替切片。')
sample('V34','C','C06','LateBind 用相邻下标循环，和参考 zip 实现不同但通过。Transformer 统计差为一的所有配对，返回标量。')
sample('V34','math34','r1-list-times-12-17-ge-0','Transformer 漏乘 12。LateBind 计划最高概率为减法和小于，实际却写对了乘法和大于等于。')
sample('V34','neg34',common,'LateBind 把增量与除数错置并漏了阈值，Transformer 正确处理了否定条件。')
sample('V34','h3-indexed_gather','H3-009','两版都没有按 ids 读取。LateBind 还尝试把列表与整数相加。')
sample('V34','h3-center_deviation','H3-033','LateBind 把 center 当阈值，Transformer 完全忽略 center。两者都没有先减去中心值。')
d=D/'samples'
(d/'generation_samples.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in records))
s=['# 原始生成与逐例核验','按诊断价值选择，不能据此估计频率。每组的原始输出、完整测试和所有失败输入见 [JSONL](generation_samples.jsonl)。用冻结的 V2 隔离判分器按单个用例重新执行，逐组核对通过数。函数签名由提示提供。下方显示每版第一个失败用例，全部通过时显示一条成功用例。']
for i,r in enumerate(records):
    s+=['## %02d · %s · %s · %s'%(i+1,r['experiment'],r['group'],r['id']),
        '> '+r['task'],'签名 `'+r['sig']+'`　[成对输出](../'+r['source']+') · [完整单测](../'+r['suite_file']+')']
    for m,label in [('late','LateBind'),('transformer','Transformer')]:
        y=r[m]
        s+=['**%s　%d/%d**'%(label,y['passed'],y['cases']),'```python\n'+y['code']+'\n```']
        if y['failures']:
            e=y['failures'][0]
            s+=['失败用例 %d，`solve(*%s)` 应得 `%s`，判定为 `%s`。'%(e['case'],e['args'],e['expected'],e['reason'])]
        else:
            t=r['tests'][0]
            s+=['全部通过。例如 `solve(*%s)` 得到 `%s`。'%tuple(t)]
    s+=['**参考实现**','```python\n'+r['reference']+'\n```',r['analysis']]
(d/'EXAMPLES.md').write_text('\n\n'.join(s)+'\n')
print(len(records),sum(len(x['tests']) for x in records))
