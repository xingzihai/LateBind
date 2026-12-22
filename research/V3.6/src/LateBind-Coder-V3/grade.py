"""Run frozen unit tests in a minimal offline Linux namespace. Never eval on the host."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from audit import V2, KINDS, archived

HERE = Path(__file__).resolve().parent
PROTOCOL = json.loads((HERE/'protocol.json').read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sandbox():
    harness = V2/'harness.py'
    if digest(harness) != PROTOCOL['holdout']['harness_sha256']:
        raise RuntimeError('V2 harness mismatch')
    cmd = ['/usr/bin/bwrap', '--unshare-all', '--new-session', '--die-with-parent',
           '--cap-drop', 'ALL', '--clearenv', '--setenv', 'LANG', 'C.UTF-8']
    for path in ('/usr/bin/python3.12', '/usr/lib/python3.12', '/lib64/ld-linux-x86-64.so.2',
                 '/lib/x86_64-linux-gnu/libm.so.6', '/lib/x86_64-linux-gnu/libc.so.6',
                 '/lib/x86_64-linux-gnu/libz.so.1', '/lib/x86_64-linux-gnu/libexpat.so.1'):
        cmd.extend(['--ro-bind', path, path])
    cmd += ['--ro-bind', str(harness), '/harness.py', '--remount-ro', '/',
            '/usr/bin/python3.12', '-I', '-S', '-B']
    probe = """import os, socket, sys
assert {n for i,n in socket.if_nameindex()} <= {'lo'}
assert set(os.listdir('/')) == {'lib','lib64','usr','harness.py'}
assert not any(os.path.exists(p) for p in ('/proc','/home','/tmp','/dev','/etc'))
print('isolated',sys.version.split()[0],socket.if_nameindex(),sorted(os.listdir('/')))"""
    subprocess.run(cmd+['-c', probe], check=True, timeout=10)
    return cmd + ['/harness.py', '--worker']


def run_batch(cmd, jobs):
    # Keep the original allowlist, per-case alarm and memory/CPU limits.
    try:
        run = subprocess.run(cmd, input=json.dumps(jobs), capture_output=True, text=True, timeout=9)
        if run.returncode and 'bwrap:' in run.stderr:
            raise RuntimeError(run.stderr)
        if not run.returncode:
            results = json.loads(run.stdout)
            if len(results) != len(jobs):
                raise RuntimeError('Truncated worker output')
            return results
    except subprocess.TimeoutExpired:
        pass
    # As in V2, isolate worker resource failures. Never regenerate a completion.
    if len(jobs) == 1:
        return [['worker_limit', 0]]
    m = len(jobs)//2
    return run_batch(cmd, jobs[:m]) + run_batch(cmd, jobs[m:])


def grade(cmd, jobs):
    return [score for i in range(0, len(jobs), 64)
            for score in run_batch(cmd, jobs[i:i+64])]


def suite(data, extra=None):
    dev = data/'dev-r1.jsonl'
    if digest(dev) != PROTOCOL['dev_sha256']:
        raise ValueError('Changed development suite')
    tasks = [json.loads(s) for s in dev.read_text().splitlines()]
    tasks += [dict(r, split=r['group']) for r in archived()[0] if r['group'] in 'ABC']
    if extra:
        tasks += [json.loads(s) for s in extra.read_text().splitlines()]
    return tasks


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r.get('change', r['split'])].append(r)
    results = {}
    for name, group in groups.items():
        d = results[name] = dict(n=len(group))
        for model in KINDS:
            g = [r[model] for r in group]
            d[model] = dict(ok=sum(v['ok'] for v in g), reasons=Counter(v['reason'] for v in g),
                            passed=sum(v['passed'] for v in g), cases=sum(v['cases'] for v in g),
                            eos=sum(v['eos'] for v in g))
        d['both'] = sum(r['late']['ok'] and r['transformer']['ok'] for r in group)
        d['neither'] = sum(not r['late']['ok'] and not r['transformer']['ok'] for r in group)
    return results


def traffic(cmd, folder, tasks, extra, out):
    from statistics import median
    wave = [r for r in tasks if r['split'] == 'wave']
    meta = json.loads((folder/'metadata.json').read_text())
    if meta['probes'] != digest(extra) or meta['prompt_ids'] != [r['id'] for r in wave]:
        raise ValueError('Timed prompt mismatch')
    log = json.loads((folder/'traffic.json').read_text())
    rates = defaultdict(list)
    for trial in log:
        jobs = [(r['sig']+'\n'+body, r['tests'])
                for r, body in zip(wave, trial['bodies'], strict=True)]
        results = grade(cmd, jobs)
        trial['scores'] = results
        ok = sum(tag == 'pass' and n == len(tests)
                 for (tag, n), (_, tests) in zip(results, jobs, strict=True))
        rates[trial['name']].append((ok, ok/trial['seconds']))
    (out/'traffic.json').write_text(json.dumps(log))
    return {k: dict(correct=[v[0] for v in rows], correct_per_s=median(v[1] for v in rows))
            for k, rows in rates.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=HERE.parent/'runs/r1-v1')
    parser.add_argument('--extra', type=Path, help='optional supplemental development probes')
    parser.add_argument('--traffic', type=Path, help='timed 128-request output directory')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('inputs', nargs='+', type=Path)
    args = parser.parse_args()
    cmd = sandbox()
    tasks = suite(args.data, args.extra)
    ref = grade(cmd, [(r['sig']+'\n'+r['body'], r['tests']) for r in tasks])
    for r, (reason, n) in zip(tasks, ref, strict=True):
        if reason != 'pass' or n != len(r['tests']):
            raise ValueError(('Bad reference', r['id'], reason, n))
    print('References passed:', len(tasks), 'cases:', sum(n for _, n in ref), flush=True)
    key = lambda r: (r['id'], r['split'], r.get('change'))
    by_key = {key(r): r for r in tasks}
    if len(by_key) != len(tasks):
        raise ValueError('Duplicate task')
    args.out.mkdir(parents=True, exist_ok=False)
    manifest = dict(harness=digest(V2/'harness.py'), dev=digest(args.data/'dev-r1.jsonl'),
                    extra=digest(args.extra) if args.extra else None, sources={})
    for path in args.inputs:
        label = path.parent.name+'-'+path.stem
        if label in manifest['sources']:
            raise ValueError('Duplicate source label')
        rows = [json.loads(s) for s in path.read_text().splitlines()]
        expected = [key(t) for t in tasks if t['split'] in {r['split'] for r in rows}]
        if [key(r) for r in rows] != expected:
            raise ValueError('Incomplete or reordered suite')
        jobs = []
        for r in rows:
            task = by_key[key(r)]
            if any(r[f] != task[f] for f in ('task','sig','body')):
                raise ValueError('Task mismatch')
            for k in KINDS:
                jobs.append((r[k]['code'], task['tests']))
        scores = grade(cmd, jobs)
        for i, (reason, n) in enumerate(scores):
            count = len(jobs[i][1])
            rows[i//2][KINDS[i%2]].update(reason=reason, passed=n, cases=count,
                                         ok=reason == 'pass' and n == count)
        result = summarize(rows)
        manifest['sources'][label] = dict(sha256=digest(path), results=result)
        (args.out/(label+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in rows))
        print(label, {g: [s[k]['ok'] for k in KINDS] for g, s in result.items()}, flush=True)
    if args.traffic:
        manifest['traffic'] = traffic(cmd, args.traffic, tasks, args.extra, args.out)
        print('Correct requests/s', manifest['traffic'])
    (args.out/'summary.json').write_text(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
