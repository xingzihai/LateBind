"""Build paired R1 corpora with the original vocabulary. No model output is executed."""
import argparse
import ast
from collections import defaultdict
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys
import zipfile

from audit import V2, archived
from tasks import partition, variants, development
sys.path.insert(0, str(V2))
from dataset import Codec, canonical


def digest(data):
    return sha256(data).hexdigest()


def encode(rows):
    return ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows).encode()


def normalize(text):
    return ' '.join(text.casefold().split()).rstrip('.!?')


@lru_cache(None)
def structure(body):
    return re.sub(r'Constant\(value=[0-9]+\)', 'Constant(value=#)', canonical(body))


def verify_rule(rule):
    # Exact visibility of mutations for this template's integer-list domain.
    mutants = [replace(rule, inclusive=not rule.inclusive),
               replace(rule, amount=rule.bound, bound=rule.amount)]
    if rule.divisor:
        mutants.append(replace(rule, divisor=0))
    tests = rule.tests()
    for m in mutants:
        assert any(repr(m.result(ast.literal_eval(x)[0])) != y for x, y in tests), rule
    # Disjoint functions are required even when different constants spell
    # the same predicate. Check singleton behavior across the entire grid.
    return tuple(str(rule.result([i])) for i in range(111))


def stats(records, codec):
    groups = defaultdict(list)
    for row in records:
        group = row['group']
        if group not in ('oci', 'mbpp-train', 'r1-filter'):
            group = 'v2-mix'
        groups[group].append(row)
    result = {}
    for kind, items in groups.items():
        lengths, distinct, supervised, corpus = [], {}, 0, 0
        for r in items:
            ids, prompt = codec.pair(r)
            # The V2 trainer counts non-padding in x = padded_pair[:-1].
            # EOS counts in x only when the example does not fill its bin.
            span = ((len(ids)-2)//16+1)*16
            size = min(span, len(ids))
            lengths.append(size)
            corpus += len(ids) - 1
            supervised += len(ids)-prompt
            distinct[tuple(ids)] = size
        lengths.sort()
        result[kind] = dict(rows=len(items), base_ids=len({(r['group'], r['id']) for r in items}),
                            token_sequences=len(distinct), distinct_input_tokens=sum(distinct.values()),
                            trainer_nonpad=sum(lengths), corpus_without_eos=corpus,
                            supervised=supervised, fraction=supervised/sum(lengths),
                            length_p50_p95_max=[lengths[math.ceil(len(lengths)*p)-1] for p in (.5, .95, 1)],
                            over_320=sum(n > 320 for n in lengths))
    return result


def released():
    with zipfile.ZipFile(V2/'inputs.zip') as z:
        inputs = {}
        for line in (V2/'data.sha256').read_text().splitlines():
            sha, name = line.split()
            inputs[name] = z.read(name)
            if digest(inputs[name]) != sha:
                raise ValueError('V2 input mismatch: '+name)
    return inputs


def check_splits(old, extra, dev, bank, codec):
    old_tasks = {normalize(r['task']) for r in old}
    old_bodies = {r['body'] for r in old}
    old_canonical = {canonical(body) for body in old_bodies}
    known_shapes = {structure(body) for body in old_bodies}
    assert not {r['id'] for r in extra} & {r['id'] for r in dev}
    assert not any('held_values_q' in r['sig'] for r in old + extra)
    dev_shapes = {structure(r['body']) for r in dev if r['split'] in ('composition', 'family')}
    new_shapes = {structure(r['body']) for r in extra}
    assert not dev_shapes & (new_shapes | known_shapes), 'held-out structure already present'
    by_body, by_task = {}, set()
    for r in extra + dev:
        norm = normalize(r['task'])
        body = canonical(r['body'])
        assert norm not in old_tasks and norm not in by_task, r['id']
        assert body not in old_canonical and by_body.setdefault(body, r['id']) == r['id'], r['id']
        by_task.add(norm)
        ids, start = codec.pair(r)
        assert len(ids) <= 320 and len(ids)-start <= 128
        assert codec.dec(ids[start:-1]) == r['body']
    behavior = {verify_rule(r) for r in bank}
    assert len(behavior) == len(bank), 'equivalent base rules'
    return dict(verified_rules=len(bank), normalized_answers=len(by_body),
                new_train_shapes=len(new_shapes), heldout_shapes=len(dev_shapes),
                shared_train_shapes_with_v2=len(new_shapes & known_shapes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    out = parser.parse_args().out
    inputs = released()
    old = [json.loads(line) for line in inputs['train.jsonl'].splitlines()]
    reserved = [json.loads(line) for part in ('dev', 'test')
                for line in inputs[part+'.jsonl'].splitlines()] + archived()[0]
    codec = Codec(json.loads(inputs['vocab.json']))
    training, iid, combo = partition()
    extra = [row for rule in training for row in variants(rule)]
    dev = list(development(iid, combo))
    report = check_splits(old+reserved, extra, dev, training+iid+combo, codec)
    report['stats'] = stats(old+extra, codec)
    report['dev'] = {s: dict(rows=len(group), bases=len({r['id'] for r in group}))
                     for s in ('iid', 'shift', 'composition', 'family')
                     for group in [[r for r in dev if r['split'] == s]]}
    out.mkdir(parents=True, exist_ok=False)
    for name in ('control', 'candidate'):
        folder = out/name
        folder.mkdir()
        files = dict(inputs)
        if name == 'candidate':
            files['train.jsonl'] += encode(extra)
        for path, data in files.items():
            (folder/path).write_bytes(data)
        manifest = ''.join(f'{digest(data)}  {path}\n' for path, data in files.items())
        (folder/'data.sha256').write_text(manifest)
        report[name] = digest(manifest.encode())
    (out/'dev-r1.jsonl').write_bytes(encode(dev))
    (out/'tests-r1.jsonl').write_bytes(encode(dict(id='r1-'+r.key, tests=r.tests()) for r in training))
    (out/'stats.json').write_text(json.dumps(report, indent=2))
    paths = sorted(p for p in out.rglob('*') if p.is_file())
    (out/'SHA256SUMS').write_text(''.join(f'{digest(p.read_bytes())}  {p.relative_to(out)}\n' for p in paths))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
