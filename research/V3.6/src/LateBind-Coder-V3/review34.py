"""Self-contained score and plan explorer. The only active components are native HTML controls."""
import json,sys
from pathlib import Path
from html import escape as esc
from labels34 import labels,explain,FIELDS
from metrics34 import release,NOVEL,EXTRA,NEW,KINDS,PILOT
from review32 import LABELS,TITLES,chart,table,detail,title

TITLES['late']='LateBind V3.4'
LABELS.update(dict(zip(NOVEL,['请求式改写','反向条件','不提参数名','算式前置'])))
LABELS.update(dict(zip(NEW,['简写','分步描述','结果前置'])))
LABELS.update(dict(zip(EXTRA,['条件在前','要求在前','同义替换','反向排除'])))
LABELS.update(novel34='四种新题面',all_novel='四种均通过',extra33='旧压力测试',new33='旧三种改写',
              all_extra='旧压力测试全对',all_new='旧改写全对',h1='H1 回归',h2='H2 回归',h3='H3 跨族盲测',
              h3_clean='H3 去除结构重叠题',h3_other='H3 排除重叠题整族',reg32='旧三组回归',both_orders='双序均通过')
COLUMNS=['返回','运算','比较','数字 1','数字 2','数字 3','形参 1','形参 2']


def one(r):
    passed=r['late']['ok']
    other=r['transformer']['ok']
    card=detail(r)
    kind='win' if passed and not other else 'loss' if other and not passed else 'both' if passed else 'neither'
    if 'plan' in r['late']:
        expected=labels(r['sig']+'\n'+r['body'])
        predicted=tuple(r['late']['plan'])
        decoded=explain(predicted)
        badge='计划全对' if predicted==expected else f'计划 {sum(a==b for a,b in zip(predicted,expected))}/8'
        if predicted==expected and not passed:
            kind+=' gap'
        card=card.replace('</summary>',f'　<small>{badge}</small></summary>',1)
        grid=[['预测',*[f'<span class="{"ok" if a==b else "bad"}">{esc(v)}</span>'
                         for a,b,v in zip(predicted,expected,decoded.values())]],
              ['参考结构',*map(esc,explain(expected).values())]]
        card=card.replace('<div class="pair">',table(['计划字段',*COLUMNS],grid)+'<div class="pair">',1)
    return card.replace('class="entry"',f'class="entry {kind}"',1)


def filters(i,plans):
    group=f'filter-{i}'
    tags=[('all','全部'),('win','仅 LateBind 正确'),('loss','仅对照正确'),('neither','均失败')]
    if plans:
        tags.append(('gap','计划全对但代码失败'))
    return ''.join(f'<input type="radio" id="{group}-{k}" name="{group}" class="{k}" '
                   f'{"checked" if k=="all" else ""}><label for="{group}-{k}">{v}</label>'
                   for k,v in tags)


def render(groups,s):
    css=Path(__file__).with_name('review33.css').read_text()
    css+='''
    section>input{position:absolute;opacity:0}section>label{display:inline-block;cursor:pointer;border-radius:5px;padding:.25rem .7rem;margin:0 .32rem .7rem 0;background:#e2eaed}
    input:checked+label{background:#17475a;color:white}input:focus-visible+label{outline:3px solid #169895}
    input.win:checked~details:not(.win),input.loss:checked~details:not(.loss),input.neither:checked~details:not(.neither),input.gap:checked~details:not(.gap){display:none}
    .entry .scroller{font-size:.85rem;margin-bottom:1rem}summary small{color:#3a5b71}
    @media print{section>label,section>input{display:none}}
    '''
    out=['''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'">
<title>LateBind V3.4 · 计划与代码验证</title>''',f'<style>{css}</style></head><body id="top">',
         '''<header><small>V100 SXM2　/　每模型 7,137,920 个参数　/　终点种子 2705</small>
<h1>LateBind V3.4 与 Transformer</h1>每模型 1 亿有效输入 · 1,542 条成对提示 · 单次贪心 · 隔离单元测试</header>
<nav><a href="#quality">逐题代码</a><a href="#plans">计划核对</a><a href="#seeds">多种子消融</a><a href="#curve">训练曲线</a><a href="#perf">并发性能</a></nav>
<div class="cards">''']
    q=s['quality']
    for k in ['novel34','all_novel','h3','traffic']:
        r=q[k]
        out.append(f'<div>{title(k)}<b>{r["late"]}/{r["n"]}　·　{r["transformer"]}/{r["n"]}</b></div>')
    out.append('''</div><p>左为 LateBind，右为 Transformer。一个用例失败即整题失败。提示给出签名，模型生成函数体，两者共用参数名位置引用。未修复或重试。点击组名后可筛选胜负和计划正确但代码未通过的样本。</p>
<h2 id="quality">整题正确率与原始代码</h2><p>四种新题面与两套旧改写使用相同的 32 道底题。间隔配对属于近迁移。H3 是训练后揭晓的独立题组。H1 和 H2 用于回归。计时题展示第一轮。各组有复用，不计算总正确率。</p>''')
    anchors={k:f'g{i}' for i,k in enumerate(groups)}
    order=['h3','h3_clean','h3_other','novel34','all_novel',*NOVEL,'extra33',*EXTRA,'new33',*NEW,'rewrite',
           'fresh','both_orders','two','swap','family','composition','iid','rename','h2','h1',
           'reg32','A','B','C','controlled','reworded','mbpp','traffic']
    grid=[]
    for key in dict.fromkeys([*order,*groups]):
        if key in ('h3_clean','h3_other') and q[key]['n']==q['h3']['n']:
            continue
        r=q[key]
        lab=title(key)
        if key in anchors:
            lab=f'<a href="#{anchors[key]}">{lab}</a>'
        grid.append([lab,*[f'{r[k]}/{r["n"]} · {r[k]/r["n"]:.1%}' if r['n'] else '—' for k in KINDS],
                     r['both'],r['late']-r['both'],r['transformer']-r['both'],r['neither']])
    out.append(table(['题组',*TITLES.values(),'共同正确','仅 LateBind','仅对照','共同失败'],grid))
    if q['h3_clean']['n']!=q['h3']['n']:
        out.append('<p>训练后发现 H3-058 和新增 OpenCoder 记录的规范化代码重合。表中保留全部 64 题，同时列出排除该题及排除整个等差数列族的结果。</p>')
    out.append('''<h2 id="plans">计划核对</h2><p>从题面并行预测八项结构。数字为源码顺序的前三个整数常量，形参指前两个不同的读取位置，arg0 是第一个参数。表中数字是命中数，缺失也作为一个类别。参考解可能有等价写法，八项全对也不能保证算法正确。</p>''')
    keys=['novel34',*NOVEL,'extra33','new33','two','swap','family','h1','h2','h3','mbpp']
    out.append(table(['题组','题量',*COLUMNS,'八项全对','计划与代码均对'],
            [[title(m),s['plans'][m]['n'],*[s['plans'][m]['fields'][f] for f in FIELDS],
              s['plans'][m]['exact'],s['plans'][m]['exact_and_passed']] for m in keys]))
    out.append('<h2 id="seeds">多种子消融 · 每模型 500 万输入</h2><p>每格依次为监督计划 / 同结构无辅助损失 / 无计划 / Transformer。三种 LateBind 初始权重相同。四个模型使用相同批次。</p>')
    keys=['novel34','all_novel','extra33','new33','both_orders','family']
    out.append(table(['种子',*[title(k)+' /'+str(q[k]['n']) for k in keys]],[
        [name,*[' / '.join(str(v[k][m]) for m in PILOT) for k in keys]] for name,v in s['pilots'].items()]))
    out.append('<p>终点 CPU 干预使用同一份 LateBind 权重。移除即只使用原九槽，轮换即把八个预测的分布循环移动一格。干预后的权重没有重新训练。</p>')
    out.append(table(['题组','正常','移除','轮换','移除后由对变错','移除后由错变对'],[
        [title(k),*[s['probes'][mode][k]['late'] for mode in ('cpuon','off','rotate')],
         s['effects'][k]['off']['lost'],s['effects'][k]['off']['gained']] for k in ('novel34','new33','extra33')]))

    out.append('''<h2 id="curve">训练曲线 · 通过题数</h2><p><b class="ok">● LateBind</b>　<b style="color:#b85225">● Transformer</b>　每模型有效输入，M 为百万。各组 32 题。中间快照在 CPU 生成，终点在 V100 生成。</p>''')
    out.append('<div class="pair">'+''.join(chart(s['curve'],m) for m in ('all_novel','math34'))+'</div>')
    keys=[*NOVEL,'all_novel','both_orders','family']
    out.append(table(['输入 token',*map(title,keys)],[[f'{int(n):,}',*[f'{r[k]["late"]} / {r[k]["transformer"]}' for k in keys]]
                    for n,r in sorted(s['curve'].items(),key=lambda v:int(v[0]))]))
    out.append('<h2 id="perf">V100 单进程并发 · FP32</h2><p>预热后交替六轮。固定解码使用 26 token 提示与 48 步输出。自然结束计入队列、预填充、逐条退出与名称还原，最多 72 token。每路状态按固定解码结束时的逻辑张量计算。</p>')
    grid=[]
    for n,block in s['speed'].items():
        for k in KINDS:
            r=block[k]
            grid.append([n,TITLES[k]]+[f'{r[f]:,.2f}' for f in
                         ('tps','request_s','ttft','p50','p95','p99','avg_tokens','cache_KiB')])
    out.append(table(['并发','模型','固定 token/s','自然请求/s','首 token ms','P50 ms','P95 ms','P99 ms','平均输出','状态 KiB'],grid))
    out.append('<p>另测各 128 条的两批请求。等长组合题用 33 token 提示，混合长度补测用四种新题面，最多生成 128 token。每轮正确吞吐为通过所有用例的题数除以生成时间，判分另计。</p>')
    grid=[]
    for src,name in [('traffic','等长组合'),('mixed','混合长度新题面')]:
        for k in KINDS:
            r=s[src][k]
            grid.append([name,TITLES[k],' / '.join(map(str,r['ok'])),f'{r["correct_per_s"]:.2f}'])
    out.append(table(['题池','模型','六轮通过数','正确请求/s'],grid))
    for i,(key,items) in enumerate(groups.items()):
        out.append(f'<section id="{anchors[key]}"><h2>{title(key)}　<small><a href="#quality">↑ 汇总</a></small></h2>')
        out.append(filters(i,'plan' in items[0]['late']))
        out.extend(one(r) for r in sorted(items,key=lambda r:r['late']['ok']==r['transformer']['ok']))
        out.append('</section>')
    return '\n'.join(out+['</body></html>'])


if __name__=='__main__':
    d=Path(sys.argv[1])
    g,s=release(d)
    page=render(g,s)
    assert page.count('<details class="entry ')==1542
    (d/'review.html').write_text(page)
    (d/'metrics.json').write_text(json.dumps(s,indent=2,ensure_ascii=False))
    print('Verified',sum(map(len,g.values())),'paired prompts')

