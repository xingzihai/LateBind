"""Offline inspection of the fixed paired run, development seeds and timed generations."""
from collections import Counter,defaultdict
from html import escape as esc
from itertools import product
import json
from pathlib import Path
from statistics import median
import sys

from grade32 import P32,KINDS,rows,digest,unpack
from grade import summarize

LABELS={'iid':'同分布','fresh':'全新名字','rename':'长名 held_values_q',
        'controlled':'V2 受控题','reworded':'V2 受控题改写','mbpp':'MBPP 测试子集',
        'composition':'未见组合','rewrite':'改写题面','family':'固定间隔配对 · 近迁移',
        'two':'双参数原序','swap':'双参数换序','A':'旧题 A','B':'旧题 B','C':'旧题 C',
        'traffic':'计时请求','joint':'双序均通过','h1':'H1 整体','reg':'旧回归合计'}
TITLES={'late':'LateBind V3.2','transformer':'Transformer'}


def read(path):
    return json.loads(path.read_text())


def evaluate(group):
    return dict(n=len(group),**{k:sum(r[k]['ok'] for r in group) for k in KINDS},
                both=sum(r['late']['ok'] and r['transformer']['ok'] for r in group),
                neither=sum(not r['late']['ok'] and not r['transformer']['ok'] for r in group))


def grouped(items):
    g=defaultdict(list)
    for r in items:
        g[r['split']].append(r)
    return g


def paired(items):
    groups=grouped(items)
    original={r['id']:r for r in groups['two']}
    assert len(original)==len(groups['swap'])==32
    joint=[]
    for r in groups['swap']:
        other=original[r['id']]
        assert other['task']==r['task']
        joint.append({k:dict(ok=other[k]['ok'] and r[k]['ok']) for k in KINDS})
    scores={key:evaluate(v) for key,v in groups.items()}
    scores['joint']=evaluate(joint)
    names={r['id']:r for r in groups['iid']}
    for k in KINDS:
        scores['fresh'][k+'_reads']=sum(r[k]['reads_all'] for r in groups['fresh'])
        scores['fresh'][k+'_same']=sum(r[k]['tokens']==names[r['id']][k]['tokens'] for r in groups['fresh'])
    return scores


def bootstrap(items):
    # Exact distribution over all 6^6 ordered draws of the six equal-size families.
    g=grouped(items)
    assert len(g)==6 and all(len(v)==8 for v in g.values())
    diffs=[sum(int(r['late']['ok'])-int(r['transformer']['ok']) for r in v) for v in g.values()]
    sample=sorted(sum(x)/48 for x in product(diffs,repeat=6))
    return dict(observed=sum(diffs)/48,lo=sample[int(.025*len(sample))],hi=sample[int(.975*len(sample))])


def verified(d,name):
    path=d/(name+'.jsonl')
    data=read(d/'scores'/(name+'.json'))
    assert digest(path)==data['sha256']
    results=rows(d/'scores'/path.name)
    original=rows(path)
    for a,b in zip(results,original,strict=True):
        assert a['id']==b['id'] and a['sig']==b['sig'] and a['task']==b['task']
        for k in KINDS:
            assert all(a[k][f]==b[k][f] for f in ('code','tokens','eos'))
    return results


def release(d):
    pilots={str(s):paired(verified(d,'seed-'+str(s)+'-dev32')) for s in P32['validation']['seeds']}
    curve={}
    for path in sorted((d/'scores').glob('snapshot-*-dev32.jsonl')):
        curve[path.name.split('-')[1]]=paired(verified(d,path.stem))
    dev=verified(d,'long-dev32')
    regression=verified(d,'long-reg32')
    legacy=verified(d,'long-legacy32')
    h1=verified(d,'long-h1')
    q=paired(dev)
    q.update({key:evaluate(v) for key,v in grouped(regression).items()})
    q.update({key:evaluate(v) for key,v in grouped(legacy).items()})
    q.update(reg=evaluate(regression),h1=evaluate(h1))
    curve[str(read(d/'long/summary.json')['seen'])]=paired(dev)
    groups={**grouped(dev),**grouped(regression),**grouped(legacy)}
    families=grouped(h1)
    for key,items in families.items():
        groups['H1 · '+key]=items
        q['H1 · '+key]=evaluate(items)
    cases=unpack(d,'traffic32')
    timed=read(d/'scores/timed.json')
    demo=[{f:r[f] for f in ['id','task','sig','body','split']} for r in cases]
    for trial in timed:
        for r,pred in zip(demo,trial['answers'],strict=True):
            prev=r.setdefault(trial['name'],pred)
            assert prev['tokens']==pred['tokens'] and prev['ok']==pred['ok']
    groups['traffic']=demo
    q['traffic']=evaluate(demo)
    duration=read(d/'speed32/lengths.json')
    sizes={n:{k:{field:median(r[field] for r in vals) for field in
              ['prefill_ms','tps','cache_bytes_per_session','extra_MiB']} for k,vals in g.items()}
           for n,g in duration.items()}
    numbers=dict(pilots=pilots,curve=curve,quality=q,
                 h1_delta=bootstrap(h1),h1_details=summarize(h1),raw=summarize(dev+regression+legacy),
                 training=read(d/'long/summary.json'),speed=read(d/'speed32/speed.json'),lengths=sizes,
                 traffic=read(d/'scores/timed-summary.json'))
    return groups,numbers


def table(headers,grid):
    return ('<div class="scroller"><table><thead><tr>'+''.join(f'<th>{esc(str(x))}</th>' for x in headers)
            +'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{x}</td>' for x in row)+'</tr>'
            for row in grid)+'</tbody></table></div>')


def title(key):
    return esc(LABELS.get(key,key))


def detail(r):
    labels=[]
    cards=[]
    for k in KINDS:
        v=r[k]
        tag='通过' if v['ok'] else esc(v['reason'])
        status='ok' if v['ok'] else 'bad'
        labels.append(f'<span class="{status}">{TITLES[k]}　{tag} {v["passed"]}/{v["cases"]}</span>')
        raw=esc(v['code'])
        symbol=esc(v.get('symbolic',''))
        pointer=f'<details><summary>查看位置引用</summary><pre>{symbol}</pre></details>' if symbol else ''
        ending='EOS' if v['eos'] else '未结束'
        cards.append(f'<article><b>{TITLES[k]}</b>　{len(v["tokens"])} token · {ending}<pre>{raw}</pre>{pointer}</article>')
    question=esc(r['task'])
    answer=esc(r['sig']+'\n'+r['body'])
    code=esc(str(r['id']))
    return (f'<details class="entry"><summary>{code}　{"　".join(labels)}</summary><p>{question}</p>'
            f'<div class="pair">{"".join(cards)}</div><b>参考解</b><pre>{answer}</pre></details>')


def chart(curve,metric):
    parts=[f'<svg viewBox="0 0 480 241" role="img" aria-label="{title(metric)}各快照整题通过数">',
           f'<text x="20" y="22" fill="#20394c">{title(metric)} · 通过题数</text>']
    for value in [0,8,16,24,32]:
        y=198-value*4.75
        parts.append(f'<path d="M40 {y}H455" stroke="#d5e1e4"/><text x="12" y="{y+4}" font-size="12">{value}</text>')
    points=sorted(curve.items(),key=lambda pair:int(pair[0]))
    for idx,(n,_) in enumerate(points):
        parts.append(f'<text x="{43+idx*45}" y="223" text-anchor="middle" font-size="12">{round(int(n)/1e6)}M</text>')
    for k,color in [('transformer','#b85225'),('late','#026950')]:
        pts=[(43+i*45,198-r[metric][k]*4.75,r[metric][k]) for i,(_,r) in enumerate(points)]
        coords=' '.join(f'{x},{y}' for x,y,_ in pts)
        width=5 if k=='transformer' else 2
        parts.append(f'<polyline points="{coords}" stroke="{color}" stroke-width="{width}" fill="none"/>')
        for x,y,v in pts:
            parts.append(f'<circle cx="{x}" cy="{y}" fill="{color}" r="{width}"><title>{TITLES[k]} {v}/32</title></circle>')
    return ''.join(parts+['</svg>'])


def render(groups,stats):
    header="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'">
<title>LateBind V3.2 · 1 亿输入对照</title>
<style>
:root{font:16px/1.7 system-ui,sans-serif;background:#f4f6f7;color:#142d3d}
body{margin:auto;max-width:1190px;padding:3vw 4vw}header{background:#122c3d;color:white;padding:1.7rem 2.3rem;border-radius:.7rem}
h1,h2{line-height:1.25}h2{margin-top:2.4rem}header small{color:#b1ded6;letter-spacing:.06em}
a,.ok{color:#006459}.bad{color:#a23718}nav{display:flex;flex-wrap:wrap;gap:1.4rem;padding:1rem 0}
.cards{display:grid;gap:1rem;grid-template-columns:repeat(auto-fit,minmax(195px,1fr));margin-top:1.5rem}
.cards>div{background:white;border-top:4px solid #047568;padding:1rem}.cards b{display:block;font-size:1.48rem}
table{width:100%;background:white;font-variant-numeric:tabular-nums;white-space:nowrap;border-collapse:collapse}
th,td{text-align:right;border-bottom:1px solid #e1e6e9;padding:8px 12px}th{background:#234554;color:white}
th:first-child,td:first-child{text-align:left}tr:hover{background:#ecf6f0}.scroller{overflow:auto}
.entry{background:white;border-bottom:1px solid #dae3e7;padding:.8rem 1rem;overflow-wrap:anywhere}
.entry[open]{border-left:4px solid #047568}summary{cursor:pointer}summary span{font-size:.87rem}
.pair{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,450px),1fr));gap:.7rem;margin-bottom:1rem}
article{background:#f0f5f7;padding:1rem}pre{font:14px/1.6 ui-monospace,monospace;white-space:pre-wrap;overflow-wrap:anywhere}
small{font-weight:normal}section:target h2{color:#036455}p{max-width:84ch}
</style><body id="top"><header><small>V100 SXM2　/　7,137,920 参数　/　独立种子 2705</small>
<h1>LateBind V3.2 与 Transformer</h1>每个模型 1 亿有效输入 · 单次贪心 · 隔离 Python 单元测试</header>
<nav><a href="#quality">正确率与代码</a><a href="#seeds">多种子</a><a href="#curve">训练曲线</a><a href="#perf">并发性能</a></nav>"""
    q=stats['quality']
    out=[header,'<div class="cards">']
    for key in ('fresh','joint','family','h1'):
        g=q[key]
        out.append(f'<div>{title(key)}<b>{g["late"]}/{g["n"]}　·　{g["transformer"]}/{g["n"]}</b></div>')
    out+=['</div><p>左侧为 LateBind，右侧为 Transformer。两者使用同一位置引用词表。函数签名来自提示，模型自主生成函数体，位置引用在解码时映射到该请求的形参。不存在答后修补。</p>',
          '<h2 id="quality">整题正确率与原始代码</h2><p>点击题组可查看每份输出、参考解和单测结果。双序要求同一题两种参数顺序均正确。新名、改名与改写复用同分布底题。双参数组复用了训练中的算法，考察的是名称与角色。计时题只列第一轮。</p>']
    anchors={key:f'g{i}' for i,key in enumerate(groups)}
    body=[]
    for key in ['h1','fresh','joint','two','swap','rename','iid','rewrite','composition','family','reg',
                'A','B','C','controlled','reworded','mbpp','traffic']+list(k for k in groups if k.startswith('H1 · ')):
        d=q[key]
        label=title(key)
        if key in groups:
            label=f'<a href="#{anchors[key]}">{label}</a>'
        body.append([label,*[f'{d[k]}/{d["n"]} · {d[k]/d["n"]:.1%}' for k in KINDS],d['both'],
                     d['late']-d['both'],d['transformer']-d['both'],d['neither']])
    out.append(table(['题组',*TITLES.values(),'共同正确','仅 LateBind','仅对照','共同失败'],body))
    keys=['fresh','joint','two','swap','rewrite','composition','family']
    for label,key,section in [('三个短训种子 · 各 500 万输入','pilots','seeds'),('训练曲线 · 通过题数','curve','curve')]:
        out.append(f'<h2 id="{section}">{label}</h2><p>每格为 LateBind / Transformer，分母均为 32。中间快照在本地 CPU 生成，终点和短训在 V100 生成。</p>')
        if key=='curve':
            out.append('<p><b class="ok">● LateBind</b>　<b style="color:#b85225">● Transformer</b>　横轴为每模型累计有效输入，M 表示百万。</p>')
            out.append('<div class="pair">'+''.join(chart(stats[key],m) for m in ['joint','rewrite'])+'</div>')
        grid=[]
        for name,record in sorted(stats[key].items(),key=lambda p:int(p[0])):
            grid.append([f'{int(name):,}' if key=='curve' else name]+[f'{record[k]["late"]} / {record[k]["transformer"]}' for k in keys])
        out.append(table(['有效输入' if key=='curve' else '种子',*[title(k) for k in keys]],grid))
    out+=['<h2 id="perf">单进程并发性能</h2><p>同批到达，六轮交替。固定吞吐测 48 步解码。自然结束包括入队、预填充与名称解码。状态列为每路固定解码结束时的逻辑缓存。</p>']
    grid=[]
    for n,block in stats['speed'].items():
        for k in KINDS:
            r=block[k]
            grid.append([n,TITLES[k]]+[f'{r[f]:,.2f}' for f in
                         ('tps','request_s','ttft','p50','p95','p99','avg_tokens','cache_KiB')])
    out.append(table(['并发','模型','token/s','请求/s','首 token ms','P50','P95','P99','平均输出','状态 KiB'],grid))
    out.append('<p>另测 128 个未见名字的组合请求。每轮以通过全部用例的题数除以生成时间，判分在计时外进行。</p>')
    out.append(table(['模型','各轮通过数','正确请求/s'],[[TITLES[k],' / '.join(map(str,r['ok'])),f'{r["correct_per_s"]:.2f}']
                                                        for k,r in stats['traffic'].items()]))
    for key,items in groups.items():
        out.append(f'<section id="{anchors[key]}"><h2>{title(key)}　<small><a href="#quality">↑ 汇总</a></small></h2>')
        out.extend(detail(r) for r in sorted(items,key=lambda r:r['late']['ok']==r['transformer']['ok']))
        out.append('</section>')
    return '\n'.join(out+['</body></html>'])


if __name__=='__main__':
    root=Path(sys.argv[1])
    groups,stats=release(root)
    (root/'review.html').write_text(render(groups,stats))
    (root/'metrics.json').write_text(json.dumps(stats,indent=2,ensure_ascii=False))
    print('Verified',sum(len(g) for g in groups.values()),'paired prompts')
