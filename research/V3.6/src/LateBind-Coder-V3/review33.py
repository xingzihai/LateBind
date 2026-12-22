"""Reconstruct matched comparisons and an offline, no-script viewer from scored generations."""
from collections import Counter,defaultdict
from html import escape as esc
from pathlib import Path
from statistics import median
import json
import sys

from grade33 import suite,P,digest,stats
from stress33 import KEYS as EXTRA
from review32 import KINDS,LABELS,TITLES,read,grouped,evaluate,table,detail,title,chart,verified

TRIO=('late','base','transformer')
NEW=['new-short','new-prose','new-reverse']
LABELS.update({'new-short':'简写','new-prose':'分步描述','new-reverse':'结果前置','new':'三种新改写合计',
               'all3':'三种新改写均通过','all4':'四种改写均通过','h2':'H2 跨族盲测',
               'h2-clean':'H2 去除重合后','h1':'H1 旧盲测回归','rewrite':'原 R1 改写'})
TITLES['late']='LateBind V3.3'
LABELS.update(dict(zip(EXTRA,['先给条件','先给结果','同义词','反向排除'],strict=True)))


def scored(d,run,label):
    name=f'{run}-{label}'
    items=verified(d,name)
    data=read(d/'scores'/(name+'.json'))
    assert data['suite']==digest(d/(label+'.jsonl'))
    models=KINDS+('base',) if run.startswith('seed-') else KINDS
    assert stats(items,models)==data['results']
    return items


def joint(groups,keys,models):
    by_id=[{r['id']:r for r in groups[key]} for key in keys]
    assert all(len(g)==32 and g.keys()==by_id[0].keys() for g in by_id)
    return [{m:dict(ok=all(g[i][m]['ok'] for g in by_id)) for m in models} for i in by_id[0]]


def compare(dev,new,models):
    groups=grouped(dev+new)
    groups['new']=new
    groups['all3']=joint(groups,NEW,models)
    if dev:
        groups['joint']=joint(groups,['two','swap'],models)
        groups['all4']=joint(groups,['rewrite',*NEW],models)
    result={}
    for name,items in groups.items():
        row=result[name]=evaluate(items)
        if 'base' in models:
            row['base']=sum(r['base']['ok'] for r in items)
            row['both_plan_base']=sum(r['late']['ok'] and r['base']['ok'] for r in items)
    return result


def dev_scores(d,tag,models=KINDS):
    return compare(scored(d,tag,'dev32'),scored(d,tag,'new33'),models)


def bootstrap(items):
    # Exact family bootstrap. Histogram convolution gives all 8**8 resamples.
    families=grouped(items)
    assert all(len(group)==8 for group in families.values())
    deltas=[sum(int(r['late']['ok'])-int(r['transformer']['ok']) for r in v) for v in families.values()]
    hist=Counter({0:1})
    for _ in families:
        nxt=Counter()
        for x,n in hist.items():
            for delta in deltas:
                nxt[x+delta]+=n
        hist=nxt
    size=sum(hist.values())
    assert size==len(families)**len(families)
    def quantile(p):
        total=0
        for k,n in sorted(hist.items()):
            total+=n
            if total>int(size*p):
                return k/len(items)
    return dict(observed=sum(deltas)/len(items),lo=quantile(.025),hi=quantile(.975),
                resamples=size,unit='family')


def release(d):
    pilots={str(s):dev_scores(d,'seed-'+str(s),TRIO) for s in P['validation']['seeds']}
    curve={p.stem.split('-')[1]:dev_scores(d,p.stem) for p in sorted((d/'long').glob('snapshot-????????.pt'))}
    assert len(curve)==9
    training=read(d/'long/summary.json')
    dev,new,reg,legacy,h1,h2=[scored(d,'long',k) for k in ('dev32','new33','reg32','legacy32','h1','h2')]
    q=compare(dev,new,KINDS)
    curve[str(training['seen'])]=dict(q)
    groups=grouped(dev+new+reg+legacy+h1+h2)
    q.update({k:evaluate(items) for k,items in groups.items()})
    q.update(h1=evaluate(h1),h2=evaluate(h2),reg=evaluate(reg))
    collisions={r['id'] for r in read(d/'overlap.json')['h2']['details']}
    if collisions:
        q['h2-clean']=evaluate([r for r in h2 if r['id'] not in collisions])
    demo=[{f:r[f] for f in ['id','task','sig','body','split']} for r in suite(d,'traffic32')]
    timed=read(d/'scores/timed.json')
    assert len(timed)==12
    for trial in timed:
        for r,pred in zip(demo,trial['answers'],strict=True):
            prev=r.setdefault(trial['name'],pred)
            assert prev['tokens']==pred['tokens'] and prev['ok']==pred['ok']
    groups['traffic']=demo
    q['traffic']=evaluate(demo)
    assert sum(map(len,groups.values()))==1222
    extra={}
    for tag in ('prior','long'):
        probes=grouped(scored(d,tag,'extra33'))
        extra[tag]={k:evaluate(items) for k,items in probes.items()}
        if tag=='long':
            groups.update(probes)
    duration=read(d/'speed32/lengths.json')
    sizes={n:{k:{field:median(r[field] for r in vals) for field in
              ['prefill_ms','tps','cache_bytes_per_session','extra_MiB']} for k,vals in g.items()}
           for n,g in duration.items()}
    probes={k:dev_scores(d,k) for k in ('cpuon','off')}
    probes['prior']=compare([],scored(d,'prior','new33'),KINDS)
    changes={}
    for label in ['dev32','new33']:
        on,off=(scored(d,k,label) for k in ('cpuon','off'))
        assert all(a['transformer']==b['transformer'] for a,b in zip(on,off,strict=True))
        changes[label]=dict(n=len(on),cpu_matches_v100=digest(d/f'cpuon-{label}.jsonl')==digest(d/f'long-{label}.jsonl'),
            changed_tokens=sum(a['late']['tokens']!=b['late']['tokens'] for a,b in zip(on,off,strict=True)),
            changed_pass=sum(a['late']['ok']!=b['late']['ok'] for a,b in zip(on,off,strict=True)))
    metrics=dict(pilots=pilots,curve=curve,quality=q,h2_delta=bootstrap(h2),h1_delta=bootstrap(h1),
                 probes=probes,plan_effect=changes,exploratory=extra,raw=stats(dev+new+reg+legacy+h1+h2,KINDS),
                 training=training,telemetry=read(d/'telemetry.json'),speed=read(d/'speed32/speed.json'),
                 lengths=sizes,traffic=read(d/'scores/timed-summary.json'))
    return groups,metrics


def render(groups,s):
    css=Path(__file__).with_suffix('.css').read_text()
    out=['''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'">
<title>LateBind V3.3 · 代码与单元测试</title>''',f'<style>{css}</style></head><body id="top">',
         '''<header><small>V100 SXM2　/　每模型 7,137,920 个参数　/　终点种子 2705</small>
<h1>LateBind V3.3 与 Transformer</h1>每模型 1 亿有效输入 · 1,222 条成对提示与 128 条补测 · 单次贪心 · 隔离 Python 测试</header>
<nav><a href="#quality">正确率与原文</a><a href="#extra">措辞压力测试</a><a href="#seeds">计划消融</a><a href="#curve">训练曲线</a><a href="#perf">并发性能</a></nav>
<div class="cards">''']
    q=s['quality']
    for key in ('rewrite','all3','h2','traffic'):
        r=q[key]
        out.append(f'<div>{title(key)}<b>{r["late"]}/{r["n"]}　·　{r["transformer"]}/{r["n"]}</b></div>')
    out+=['''</div><p>左为 LateBind，右为 Transformer。每题所有单测通过才计 1。签名由提示提供，两者都用位置引用还原参数名，函数体均为原始生成结果，未经修补。</p>
<h2 id="quality">正确率与实际生成的代码</h2><p>点组名查看原始输出、参考解与单测结果。简写、分步描述和结果前置复用相同 32 道底题。四种改写另计原 R1 改写。双序要求同题在两种签名顺序下都通过。H2 在训练完成后揭晓，H1 是回归集。组间有重用，不能把所有行合并成一个总正确率。</p>''']
    anchors={k:f'group-{i}' for i,k in enumerate(groups)}
    order=['h2','h2-clean','rewrite','new',*NEW,'all3','all4','family','composition','fresh','rename',
           'iid','two','swap','joint','h1','reg','A','B','C','controlled','reworded','mbpp','traffic']
    grid=[]
    for key in dict.fromkeys([*order,*groups]):
        if key not in q or key in EXTRA:
            continue
        r=q[key]
        label=title(key)
        if key in anchors:
            label=f'<a href="#{anchors[key]}">{label}</a>'
        grid.append([label,*[f'{r[k]}/{r["n"]} · {r[k]/r["n"]:.1%}' if r['n'] else '—' for k in KINDS],
                     r['both'],r['late']-r['both'],r['transformer']-r['both'],r['neither']])
    out.append(table(['题组',*TITLES.values(),'共同正确','仅 LateBind','仅对照','共同失败'],grid))
    out.append('<h2 id="extra">探索性补测 · 改写的边界</h2><p>训练期间另拟的 4 种题面，每种 32 题。前两组只移动输出要求，后两组分别改用同义词和排除条件。两代终点均在 CPU 生成。点击题组查看 V3.3 原文。</p>')
    out.append(table(['题组','V3.2 LateBind','V3.2 Transformer','V3.3 LateBind','V3.3 Transformer'],
        [[f'<a href="#{anchors[m]}">{title(m)}</a>',*[s['exploratory'][t][m][k] for t in ('prior','long')
            for k in KINDS]] for m in EXTRA]))
    out.append('<h2 id="seeds">计划机制与数据的影响</h2><p>每格依次为计划版 / 无计划版 / Transformer。三组各 500 万输入，两个 LateBind 从相同张量开始，三个模型使用相同批次。新改写合计分母为 96，其他列为 32。</p>')
    keys=['rewrite','new','all3','all4','family','joint']
    out.append(table(['种子',*map(title,keys)],[[name,*[' / '.join(str(r[m][k]) for k in TRIO) for m in keys]]
                                           for name,r in s['pilots'].items()]))
    out.append('<p>下表使用本地 CPU 复测终点。临时关闭计划会改变已训练网络的输入分布。V3.2 同时使用了不同训练语料和配比。</p>')
    out.append(table(['同一批新改写','简写 /32','分步 /32','结果前置 /32','合计 /96','全部正确 /32'],
        [[label,*[s['probes'][run][m][model] for m in [*NEW,'new','all3']]] for label,run,model in [
            ('V3.2 LateBind','prior','late'),('V3.2 Transformer','prior','transformer'),
            ('V3.3 LateBind','cpuon','late'),('V3.3 推理时关闭计划','off','late'),('V3.3 Transformer','cpuon','transformer')]]))
    effect=s['plan_effect']['new33']
    out.append(f'<p>在 {effect["n"]} 条新改写中，关闭计划后 {effect["changed_tokens"]} 份输出的 token 发生变化，{effect["changed_pass"]} 题的通过状态改变。</p>')
    out+=['''<h2 id="curve">训练曲线 · 每组 32 题</h2><p><b class="ok">● LateBind</b>　<b style="color:#b85225">● Transformer</b>　每模型累计有效输入，M 为百万。中间快照用 CPU，终点用 V100。没有用曲线选择权重。</p>''',
          '<div class="pair">'+''.join(chart(s['curve'],m) for m in ['all3','joint'])+'</div>']
    keys=['rewrite',*NEW,'all3','joint','composition','family']
    out.append(table(['输入 token',*map(title,keys)],[[f'{int(n):,}',*[f'{r[k]["late"]} / {r[k]["transformer"]}' for k in keys]]
                    for n,r in sorted(s['curve'].items(),key=lambda v:int(v[0]))]))
    out.append('<h2 id="perf">单进程并发性能 · FP32</h2><p>同批到达，预热后轮换六轮。固定解码使用 26 token 提示与 48 步输出。自然结束计入队列、预填充和名称还原，最多 72 token。每路状态按固定解码结束时的逻辑张量计算。</p>')
    grid=[]
    for n,block in s['speed'].items():
        for k in KINDS:
            r=block[k]
            grid.append([n,TITLES[k]]+[f'{r[f]:,.2f}' for f in
                         ('tps','request_s','ttft','p50','p95','p99','avg_tokens','cache_KiB')])
    out.append(table(['并发','模型','固定 token/s','自然请求/s','首 token ms','P50 ms','P95 ms','P99 ms','平均输出','状态 KiB'],grid))
    out.append('<p>另测同批 128 条陌生参数名的组合题，每轮最大输出 128 token。正确吞吐用每轮通过所有用例的题数除以生成时间，判分另计。逐题区域展示第一轮。</p>')
    out.append(table(['模型','各轮通过数','正确请求/s'],[[TITLES[k],' / '.join(map(str,r['ok'])),f'{r["correct_per_s"]:.2f}']
                                                       for k,r in s['traffic'].items()]))
    for key,items in groups.items():
        out.append(f'<section id="{anchors[key]}"><h2>{title(key)}　<small><a href="#quality">↑ 汇总</a></small></h2>')
        out.extend(detail(r) for r in sorted(items,key=lambda r:r['late']['ok']==r['transformer']['ok']))
        out.append('</section>')
    return '\n'.join(out+['</body></html>'])


if __name__=='__main__':
    d=Path(sys.argv[1])
    g,s=release(d)
    page=render(g,s)
    assert page.count('<details class="entry">')==1350
    (d/'review.html').write_text(page)
    (d/'metrics.json').write_text(json.dumps(s,indent=2,ensure_ascii=False))
    print('Verified',sum(map(len,g.values())),'pairs')
