"""Deterministic examples. Every displayed program comes from a scored completion."""
from common import *
def show(sets):
    cases=list(rows(sets/'confirm.jsonl'))
    lines=['# 自由生成对读','','以下为冻结终点单次贪心输出。索引从零开始，失败用例给出输入和预期结果。词元与代码可用 judge.py 复核。','']
    for k in ('LV','TV','LD','TD'):
        file=f'mix-3711-{k}-confirm.jsonl'
        ans=list(rows(HERE/'scores'/file))
        for title,ix in [('近迁移双向通过',next(i for i in range(0,768,2) if ans[i]['ok'] and ans[i+1]['ok'])),
                         ('跨模板时偏好正确候选但自由生成失败',next(i for i,x in enumerate(ans) if 'family' in x['id'] and not x['ok'] and x['parsed'] and x['margin']>0 and x['ll'][0]>x['ll'][1]))]:
            start=ix//2*2
            lines.extend([f'## {k} · {title}','','[原始记录](scores/'+file+')，索引 '+str(start)+'、'+str(start+1)+'。',''])
            for i in (start,start+1):
                x=ans[i];q=cases[i]
                assert x['id']==q['id']
                label=['SOURCE','TRANSFORMED'][q['version']]
                lines.extend([f"**{label}** · {q['id']}","",q['task'],"","~~~python",x['code'],"~~~",""])
                reason=x['reason']
                if type(x.get('failure'))==int:
                    inputs,expected=q['tests'][x['failure']]
                    reason+=f'，首个反例输入 `{inputs}`，预期 `{expected}`'
                lines.extend([f"{x['passed']}/{x['cases']}，{reason}。首分歧正确减反向 {x['margin']:.3f}，两候选平均对数概率 {x['ll'][0]:.3f}、{x['ll'][1]:.3f}。",""])
    P('SAMPLES.md').write_text('\n'.join(lines))
if __name__=='__main__':show(P(sys.argv[1]))
