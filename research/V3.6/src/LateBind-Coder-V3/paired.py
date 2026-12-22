"""Compare raw final snapshots by task. Offline HTML, no code execution."""
import argparse
from collections import defaultdict
from html import escape
import json
from pathlib import Path
import random

KINDS = ('late', 'transformer')
ARMS = ('control', 'candidate')
LABELS = {'composition': '未见组合', 'iid': '同分布', 'rewrite': '改写', 'rename': '改名',
          'family': '跨算法族', 'A': '回归 · 数字', 'B': '回归 · 组合', 'C': '回归 · 实用函数'}


def load(root, arm, suffix):
    seen = json.loads((root/arm/'summary.json').read_text())['seen']
    path = root/(arm+suffix)/f'snapshot-{seen}.jsonl'
    return [json.loads(s) for s in path.read_text().splitlines()]


def paired(root, regression):
    result = defaultdict(list)
    for suffix in ['-dev'] + ([regression] if regression else []):
        for old, new in zip(*(load(root, a, suffix) for a in ARMS), strict=True):
            if any(old.get(k) != new.get(k) for k in ('id', 'task', 'sig', 'body', 'split', 'change')):
                raise ValueError(f"Unpaired rows at {old['id']}")
            result[new.get('change', new['split'])].append((old, new))
    return result


def summary(pairs):
    report = {}
    for i, arm in enumerate(ARMS):
        rows = [p[i] for p in pairs]
        a, b = [[r[k]['exact_ast'] for r in rows] for k in KINDS]
        both = sum(x and y for x, y in zip(a, b))
        report[arm] = dict(n=len(a), late=sum(a), transformer=sum(b), both=both,
                           late_only=sum(a)-both, transformer_only=sum(b)-both,
                           neither=len(a)-sum(a)-sum(b)+both)
        if rows[0]['split'] in ('composition', 'iid', 'shift'):
            clusters = defaultdict(list)
            for r, x, y in zip(rows, a, b):
                clusters[r['id'].replace('-ge-', '-gt-')].append((x, y))
            if any(len(c) != 2 for c in clusters.values()):
                raise ValueError('Unpaired strict/inclusive contrast')
            differences = [sum(x-y for x, y in c) for c in clusters.values()]
            rng = random.Random(2702)
            deltas = sorted(sum(rng.choices(differences, k=len(clusters)))/len(rows)
                            for _ in range(20000))
            report[arm]['boundary_pairs_exact'] = {
                kind: sum(all(t[j] for t in c) for c in clusters.values()) for j, kind in enumerate(KINDS)}
            report[arm]['paired_delta_ci95'] = [deltas[499], deltas[19499]]
    return report


HEADER = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>LateBind-Coder V3 · 逐题对照</title><style>
*{box-sizing:border-box}body{background:#f6f7f5;color:#182f39;max-width:1120px;margin:auto;
padding:3vw;font:16px/1.6 system-ui,sans-serif}a{color:#175c66}h1{line-height:1.2}small{color:#526771}
nav{display:flex;gap:1.2em;flex-wrap:wrap}summary{cursor:pointer;padding:.85em}
details{margin:8px 0;background:white;border:1px solid #dae0de;border-radius:6px}
details[open] summary{border-bottom:1px solid #dae0de}section{padding:0 1em 1em}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f0f4f5;padding:.8em;font-size:14px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:1em}.grid>div{min-width:0}
.yes{color:#006b51}.no{color:#994817}b{margin-right:1em}
@media(max-width:650px){.grid{display:block}summary{font-size:14px}}
</style><body id="top"><small>LateBind-Coder V3 · 单种子 · FP32</small>
<h1>同一道题，四份原始答案</h1>
<p>展开题目查看参考答案、旧数据组和候选数据组的输出。标题显示候选组的结果。
匹配要求正常结束且语法树与参考解完全一致。没有执行模型代码，等价写法也可能显示为不同。</p>"""


def badge(row, k):
    name = 'LateBind' if k == 'late' else 'Transformer'
    r = row[k]
    status = ('匹配' if r['exact_ast'] else '未结束' if not r['eos'] else
              '解析失败' if not r['parsed'] else '不同')
    return f'<b class="{"yes" if r["exact_ast"] else "no"}">{name} · {status}</b>'


def page(groups, stats):
    yield HEADER
    yield '<nav>' + ''.join(f'<a href="#{k}">{label}</a>' for k, label in LABELS.items() if k in groups) + '</nav>'
    for k, label in LABELS.items():
        if k not in groups:
            continue
        d = stats[k]['candidate']
        yield f'<h2 id="{k}">{label}　<small>共 {d["n"]} 条</small></h2>'
        yield (f'<p>都匹配 {d["both"]}　仅 LateBind {d["late_only"]}　'
               f'仅 Transformer {d["transformer_only"]}　都不同 {d["neither"]}　<a href="#top">目录</a></p>')
        for old, new in groups[k]:
            ref = new['sig'] + '\n' + new['body']
            yield ('<details><summary>' + ''.join(badge(new, m) for m in KINDS) +
                   f'<small>{escape(str(new["id"]))}</small></summary><section>'
                   f'<p>{escape(new["task"])}</p>参考答案<pre>{escape(ref)}</pre>')
            for title, row in [('候选数据', new), ('旧数据', old)]:
                yield f'<h3>{title}</h3><div class="grid">'
                for m in KINDS:
                    yield f'<div>{badge(row, m)}<pre>{escape(row[m]["code"])}</pre></div>'
                yield '</div>'
            yield '</section></details>'
    yield '</body></html>'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--regression', help='optional regression directory suffix, e.g. -regression-cpu')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    groups = paired(args.root, args.regression)
    stats = {name: summary(rows) for name, rows in groups.items()}
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out/'pairs.json').write_text(json.dumps(stats, indent=2))
    (args.out/'paired.html').write_text('\n'.join(page(groups, stats)), encoding='utf-8')


if __name__ == '__main__':
    main()
