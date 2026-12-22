"""Static analysis of the archived outputs. Never run predictions or import the audit kit."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import zipfile

V2 = Path(__file__).resolve().parents[1] / 'LateBind-Coder-V2'
KINDS = ('late', 'transformer')


def archived():
    archive = V2 / 's4000/LateBind-Coder-V2-Audit.zip'
    sums = dict(reversed(s.split()) for s in (archive.parent/'SHA256SUMS').read_text().splitlines())
    if sha256(archive.read_bytes()).hexdigest() != sums[archive.name]:
        raise ValueError('Audit archive mismatch')
    with zipfile.ZipFile(archive) as f:
        suite = [json.loads(s) for s in f.open('suite.jsonl')]
        pred = {r['id']: r for r in map(json.loads, f.open('observed/predictions.jsonl'))}
        paired = {r['id']: r for r in csv.DictReader(io.StringIO(
            f.read('observed/paired.csv').decode('utf-8-sig')))}
    assert len(suite) == len(pred) == len(paired) == 504
    for r in suite:
        key = r['id']
        for k in KINDS:
            p = pred[key][k]
            assert (p['code'], p['reason'], str(p['ok']), str(p['passed'])) == tuple(
                paired[key][k + '_' + field] for field in ('code', 'reason', 'ok', 'passed'))
            assert p['cases'] == len(r['tests'])
    return suite, pred


def diagnose(r, p):
    # Categories refer to the fixed A/B/C suite, based on inspection of both outputs.
    a, i = r['group'], int(r['id'][1:])
    if a == 'A':
        label = ('wrong_filter_number' if i <= 16 else
                 'wrong_slice_number' if i <= 24 else 'wrong_affine_number')
    elif a == 'B':
        label = ('missing_conjunct' if i <= 8 else 'missing_first_method' if i <= 16 else
                 'slice_composition' if i <= 24 else 'absolute_composition')
    else:
        label = r['topic']
    return dict(category=label, errors={k: p[k]['reason'] for k in KINDS},
                no_eos=[k for k in KINDS if not p[k]['eos']])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    out = parser.parse_args().out
    suite, pred = archived()
    base = [r for r in suite if r['group'] in 'ABC']
    failed = [r for r in base if not any(pred[r['id']][k]['ok'] for k in KINDS)]
    assert len(base) == 96 and len(failed) == 89
    out.mkdir(parents=True, exist_ok=False)
    counts = Counter()
    with (out/'both_failed.jsonl').open('w') as f:
        for r in failed:
            p = pred[r['id']]
            d = diagnose(r, p)
            counts[d['category']] += 1
            print(json.dumps(dict(**r, **d, predictions=p), ensure_ascii=False), file=f)
    result = dict(total=len(base), both_failed=len(failed), categories=counts,
                  by_model={k: Counter(pred[r['id']][k]['reason'] for r in failed) for k in KINDS})
    (out/'summary.json').write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == '__main__':
    main()
