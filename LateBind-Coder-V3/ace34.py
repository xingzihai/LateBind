"""Static AceCode train conversion. No candidate, test, or dataset script is run."""
import ast
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

import duckdb

from binding32 import codec
from curate32 import parse
from prepare32 import sha

ROOT = Path(__file__).resolve().parents[1] / 'runs'
OUT = ROOT / 'v34-ace'
FILE = 'train-00000-of-00011.parquet'
URL = 'https://huggingface.co/datasets/TIGER-Lab/AceCode-87K/resolve/main/data/' + FILE
DIGEST = '40cf40aa0121caf4f52f3dbd254af228b72c670315c2033d07a745b23258cb33'
VOCAB = ROOT / 'v33-100m' / 'data'
VOCAB_SHA = '8add83bc60dd0005ff014d2ca72d0a7d90620f78618efeef18579fdf92a2388e'
ERRORS = (SyntaxError, ValueError, TypeError, RecursionError, AttributeError, IndexError, KeyError)


def instruction(question):
    # Strip introductory boilerplate. Preserve constraints and examples.
    text = re.sub(r'^You are tasked with (?:implementing|writing|creating) (?:a |an )?(?:Python )?function\b',
                  'Write a function', question.strip(), flags=re.I)
    text = re.sub(r'\s+', ' ', text)
    if 10 <= len(text) <= 560 and '```' not in text:
        return text


def ranked(completions):
    """Prefer the same parsed implementation from distinct upstream models."""
    groups = defaultdict(list)
    for item in completions:
        code = item['completion']
        if not code or len(code) > 4500:
            continue
        try:
            f, = ast.parse(code.strip()).body
            if not isinstance(f, ast.FunctionDef) or f.decorator_list:
                continue
            if ast.get_docstring(f) is not None:
                f.body.pop(0)
            if not f.body:
                continue
            # The target uses unannotated signatures, like curate32.parse.
            for arg in f.args.args:
                arg.annotation = None
            f.returns = None
            normalized = ast.unparse(f)
            groups[(f.name, normalized)].append(item)
        except ERRORS:
            continue
    def rank(pair):
        (_, code), votes = pair
        return (-len({v['model_name'] for v in votes}), -len(votes), len(code), code)
    return sorted(groups.items(), key=rank)


def choose(index, origin, task, tests, completions, c):
    for (name, code), votes in ranked(completions):
        try:
            row = parse(dict(seq_id=index, instruction=task, entry_point=name,
                             code=code, testcase=tests), c)
        except ERRORS:
            continue
        if row is None or len({args for args, _ in row['tests']}) < 3:
            continue
        row.update(id=f'ace34-{index}', group='ace34', origin=origin)
        provenance = dict(id=row['id'], origin=origin, row_index=index,
                          perfect=len(completions), matching=len(votes),
                          models=sorted({v['model_name'] for v in votes}),
                          completion_id=votes[0]['completion_id'],
                          model_name=votes[0]['model_name'])
        return row, provenance


def main():
    if not __debug__:
        raise RuntimeError('curate32.parse requires Python assertions to be enabled')
    if sha(OUT / FILE) != DIGEST or sha(VOCAB / 'vocab.json') != VOCAB_SHA:
        raise ValueError('AceCode shard or tokenizer checksum mismatch')
    c = codec(VOCAB)
    counts = Counter()
    targets = OUT / 'candidates.jsonl'
    trace = OUT / 'provenance.jsonl'
    # file_row_number keeps IDs tied to the zero-based position in the original shard.
    with duckdb.connect(':memory:', config={'threads': 1}) as db:
        cur = db.execute("""
            SELECT file_row_number, id, source, question, test_cases,
                   list_filter(inferences, lambda i: i.pass_rate = 1.0)
            FROM read_parquet(?, file_row_number=true)
        """, [str(OUT / FILE)])
        with targets.open('x') as out, trace.open('x') as sources:
            while batch := cur.fetchmany(64):
                for idx, origin, source, question, tests, perfect in batch:
                    counts['rows'] += 1
                    counts['multiple_perfect'] += len(perfect) >= 2
                    task = instruction(question)
                    if not task or not perfect:
                        continue
                    counts['short_with_perfect'] += 1
                    chosen = choose(idx, origin, task, tests, perfect, c)
                    if chosen is None:
                        continue
                    row, info = chosen
                    counts['candidates'] += 1
                    counts['model_consensus'] += len(info['models']) >= 2
                    counts['literal_cases'] += len(row['tests'])
                    print(json.dumps(row), file=out)
                    print(json.dumps(dict(info, source=source)), file=sources)
    manifest = dict(dataset='TIGER-Lab/AceCode-87K', split='train', license='MIT',
                    url=URL, sha256=DIGEST, vocab_sha256=VOCAB_SHA, counts=counts,
                    static_only=True, candidates_sha256=sha(targets), provenance_sha256=sha(trace))
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(counts, manifest['candidates_sha256'])


if __name__ == '__main__':
    main()
