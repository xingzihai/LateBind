"""Build an offline, script-free review of the paired V100 experiments."""
import argparse
from collections import defaultdict
from html import escape as h
import json
import math
from pathlib import Path
from statistics import median

LABELS = {'late30': 'LateBind V3.0', 'span31': 'LateBind V3.1', 'transformer': 'Transformer',
          'oldL': '旧数据 · LateBind', 'oldT': '旧数据 · Transformer'}
NAMES = {'composition': '未见组合', 'iid': '同分布', 'rename': '改名为 held_values_q',
         'rewrite': '改写题面', 'family': '跨族 · 间隔配对', 'A': '回归 A · 数字',
         'B': '回归 B · 组合', 'C': '回归 C · 实用函数', 'wave': '计时的 128 路请求'}
for name in ['seq', 'z', 'q', 'buffer', 'raw_items', 'input_vals']:
    NAMES['name_'+name] = '改名为 '+name
NEW = list(LABELS)[:3]


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def collect(root):
    groups = defaultdict(dict)
    for folder in ['v30-tests', 'v31-tests']:
        for path in sorted((root/folder).glob('*.jsonl')):
            arm = path.name.split('-')[0]
            left, right = {'control': ('oldL', 'oldT'), 'candidate': ('late30', 'transformer'),
                           'span': ('span31', 'transformer')}[arm]
            for r in rows(path):
                key = r.get('change', r['split'])
                sample = {k: r[k] for k in ['task', 'id', 'sig', 'body']}
                entry = groups[key].setdefault(r['id'], dict(sample=sample, models={}))
                assert entry['sample'] == sample
                for label, model in [(left, 'late'), (right, 'transformer')]:
                    assert entry['models'].setdefault(label, r[model]) == r[model]
    # Show the first timed wave, with per-trial consistency checked below.
    wave = [r for r in rows(root/'probes.jsonl') if r['split'] == 'wave']
    traffic = read(root/'v31-tests/traffic.json')
    assert len(traffic) == 18 and len(wave) == 128
    for trial in traffic:
        for r, code, (reason, n) in zip(wave, trial['bodies'], trial['scores'], strict=True):
            entry = groups['wave'].setdefault(r['id'], dict(sample=r, models={}))
            value = dict(code=r['sig']+'\n'+code, reason=reason, passed=n, cases=len(r['tests']),
                         ok=reason == 'pass' and n == len(r['tests']))
            assert entry['models'].setdefault(trial['name'], value) == value
    assert groups.keys() == NAMES.keys()
    for group, group_rows in groups.items():
        assert len(group_rows) == (128 if group == 'wave' else 32)
        models = NEW if group.startswith('name_') or group == 'wave' else LABELS
        assert all(set(e['models']) == set(models) for e in group_rows.values())
    return groups


def summarize(root, groups):
    quality = {}
    for key, items in groups.items():
        g = list(items.values())
        q = quality[key] = dict(n=len(g))
        for name in g[0]['models']:
            scores = [e['models'][name] for e in g]
            q[name] = sum(s['ok'] for s in scores)
            q[name+'_eos'] = sum(s.get('eos', 0) for s in scores) if key != 'wave' else None
        for left, right in [('span31', 'late30'), ('late30', 'transformer'), ('span31', 'transformer')]:
            diffs = [int(e['models'][left]['ok'])-int(e['models'][right]['ok']) for e in g]
            q[left+'-vs-'+right] = dict(gain=diffs.count(1), loss=diffs.count(-1))
    speed = read(root/'compare-speed/speed.json')
    times = read(root/'compare-speed/times.json')
    for count, block in speed.items():
        for name, stats in block.items():
            trials = [r for r in times if str(r['n']) == count and r['name'] == name]
            assert len(trials) == 6
            lat = sorted(t for r in trials for t in r['wave']['latencies'])
            stats['p99'] = lat[math.ceil(len(lat)*.99)-1]
            stats['extra_MiB'] = median(t['extra_MiB'] for t in trials)
    return dict(pass1=quality, speed=speed, traffic=read(root/'v31-tests/summary.json')['traffic'])


def table(headings, values):
    body = ''.join('<tr>'+''.join(f'<td>{x}</td>' for x in row)+'</tr>' for row in values)
    return '<div class="scroll"><table><thead><tr>'+''.join(
        f'<th>{x}</th>' for x in headings)+'</tr></thead><tbody>'+body+'</tbody></table></div>'


def example(group, entry, open_details=False):
    sample, models = entry['sample'], entry['models']
    marks, boxes = [], []
    for name, label in LABELS.items():
        if name not in models:
            continue
        r = models[name]
        outcome = '通过' if r['ok'] else h(r['reason'])
        style = 'ok' if r['ok'] else 'bad'
        if name in NEW:
            marks.append(f'<span class="{style}">{label} {outcome}</span>')
        eos = ' · 未到 EOS' if r.get('eos') is False else ''
        boxes.append(f'<article><b>{label}</b> <span class="{style}">{outcome} '
                     f'{r["passed"]}/{r["cases"]}{eos}</span><pre>{h(r["code"])}</pre></article>')
    ref = h(sample['sig']+'\n'+sample['body'])
    return (f'<details id="{group}-{h(sample["id"])}"'+(' open' if open_details else '')+'>'
            f'<summary>{h(sample["id"])}　{"　".join(marks)}</summary><p>{h(sample["task"])}</p>'
            '<div class="grid">'+''.join(boxes)+f'<article><b>参考解</b><pre>{ref}</pre></article>'
            '</div></details>')

def render(groups, numbers):
    sections = ['''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'">
<title>LateBind-Coder · V3.0 与 V3.1 对照</title>
<style>
body{font:16px/1.65 system-ui,sans-serif;color:#182c3b;background:#f2f5f7;margin:auto;max-width:1220px;padding:3vw}
h1,h2{line-height:1.3}h2{margin-top:2em}a,.ok{color:#006757}a:hover{color:#003b31}.bad{color:#a83814}
small{letter-spacing:.05em}summary{cursor:pointer}summary span,article span{font-size:.85em}
details{background:white;padding:12px 16px;border-bottom:1px solid #d4dee4;overflow-wrap:anywhere}
details[open]{border-left:4px solid #00837d}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,440px),1fr));gap:12px}
article{border:1px solid #d4dee4;padding:12px;border-radius:5px}pre{font:14px/1.55 ui-monospace,monospace;white-space:pre-wrap;overflow-wrap:anywhere}
.scroll{overflow:auto}table{background:white;width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;white-space:nowrap}
td,th{text-align:right;border-bottom:1px solid #e4eaed;padding:.5rem .8rem}td:first-child,th:first-child{text-align:left}
th{background:#14394a;color:white}tr:hover{background:#eff9f7}
</style><body id="top"><small>V100 SXM2　/　FP32　/　SEED 2702　/　7,137,920 参数</small>
<h1>LateBind-Coder 生成代码对照</h1>
<p>每个模型约 500 万有效输入。V3.0 使用扩充后的训练集，V3.1 调整了五个参数槽。两次重训的 Transformer 权重与逐题输出一致，合并展示。</p>
<p>每格为通过整题数 / 题数。贪心一次，最多 128 token。函数签名由提示提供，函数体为未经修改的模型输出。点击题组查看原始代码、参考解、通过用例数和失败原因。</p>''']
    data = []
    for key, title in NAMES.items():
        q = numbers['pass1'][key]
        data.append([f'<a href="#{key}">{title}</a>']+[
            f'{q[k]}/{q["n"]}' if k in q else '—' for k in LABELS])
    sections += [table(['题组', *LABELS.values()], data),
                 '<p>改名与改写复用同分布组的底题。未见组合含 16 对边界变体。128 路计时题限定乘法、双条件、求和与提示长度。回归题和诊断题均单列，H1 保持封存。</p>',
                 '<h2>短提示并发性能</h2><p>单进程到达一批请求。固定吞吐只计 48 步解码。自然结束包含预填充和调度，最多 72 token。六轮交错测量。</p>']
    data = []
    for n, block in numbers['speed'].items():
        for name in NEW:
            r = block[name]
            data.append([n, LABELS[name]]+[f'{r[t]:,.2f}' for t in
                     ['tps', 'request_s', 'ttft', 'p50', 'p95', 'p99', 'cache_KiB']])
    sections.append(table(['并发', '模型', '固定 token/s', '自然结束请求/s', '首 token ms',
                           'P50 ms', 'P95 ms', 'P99 ms', '状态 KiB/路'], data))
    sections += ['<p>128 道等长组合题另测，按各轮通过单测的请求数除以该轮生成时间，取中位数。判分时间单独计算。</p>',
                 table(['128 路', '每轮通过数', '正确请求/s'],
                       [[LABELS[k], ' / '.join(map(str, v['correct'])), f'{v["correct_per_s"]:.2f}']
                        for k, v in numbers['traffic'].items()])]
    for key, title in NAMES.items():
        sections.append(f'<h2 id="{key}">{title}　<small><a href="#top">↑ 返回汇总</a></small></h2>')
        def tie(e):
            return len({e['models'][n]['ok'] for n in NEW}) == 1
        for i, e in enumerate(sorted(groups[key].values(), key=tie)):
            sections.append(example(key, e, i == 0 and key in ['composition', 'rename', 'rewrite']))
    return '\n'.join(sections+['</body></html>'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    root = p.parse_args().root
    groups = collect(root)
    numbers = summarize(root, groups)
    (root/'metrics.json').write_text(json.dumps(numbers, indent=2))
    (root/'review.html').write_text(render(groups, numbers))
    print('Verified prompts and outputs:', sum(map(len, groups.values())), 'prompts')


if __name__ == '__main__':
    main()
