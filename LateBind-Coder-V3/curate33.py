"""Convert public SPP and BigCode data to short Python, AST-filter, then vet offline."""
import ast
from collections import Counter
import hashlib
import json
import re
import sys
from pathlib import Path

from binding32 import codec
from curate32 import parse
from dataset import canonical
from prepare32 import rows,sha
from prepare_r1 import normalize,structure
from grade import grade,sandbox

OLD=Path('runs/v32-100m')
R1=Path('runs/r1-v1')


def extract(source, row, idx):
    if source=='spp':
        code=row['code']
        if len(code)>2100 or code.count('>>>')<3:
            return
        f,=ast.parse(code).body
        if not isinstance(f,ast.FunctionDef):
            return
        doc=ast.get_docstring(f) or ''
        ask=doc.split('>>>')[0].strip()
        task=re.sub(r'(?i)\bexamples?\s*:\s*$', '',ask).strip()
        tests=['assert '+a.strip()+' == '+b.strip() for a,b in
               re.findall(r'>>>\s*([^\n]+)\n[ \t]*([^\n]+)', doc)]
        if len(tests)<3:
            return
        f.body=f.body[1:]
        return dict(seq_id=idx,instruction=task,code=ast.unparse(f),entry_point=f.name,testcase=tests)
    text=row['response']
    prompt=row['instruction']
    if (text+prompt).count('assert ')<3 or len(text)>6000:
        return
    sections=re.findall(r'\x60\x60\x60(?:python|py)?\s*\n(.*?)\x60\x60\x60',text,re.S|re.I)
    code,=[s for s in sections if re.search('^def ',s,re.M)]
    f,=[n for n in ast.parse(code).body if isinstance(n,ast.FunctionDef)]
    tests=re.findall(r'(?m)^[ \t]*(assert [^\n]+)',text+'\n'+prompt)
    task=prompt.split(chr(96)*3)[0].split('assert ')[0].strip()
    if task.endswith(':') or 'test case' in task.lower() or 'example:' in task.lower():
        return
    return dict(seq_id=row['id'],instruction=task,code=ast.unparse(f),entry_point=f.name,testcase=tests)


def exclusions():
    reserved=[r for suite in ('dev32','reg32','legacy32','traffic32','h1')
              for r in rows(OLD/(suite+'.jsonl'))]
    reserved+=rows(R1/'candidate/dev.jsonl')
    known=reserved+rows(R1/'candidate/train.jsonl')+rows(OLD/'data/exercises.jsonl')+rows(OLD/'data/verified.jsonl')
    tasks={normalize(r['task']) for r in known}
    bodies={canonical(body) for body in {r['body'] for r in known}}
    blocked={structure(r['body']) for r in reserved}
    return tasks,bodies,blocked


def collect(d):
    c=codec(d/'data')
    assert sha(d/'spp.jsonl')=='d3585aa68d16230b80f03656643d4b15025958df581f8e029d55906fd5adca53'
    tasks,bodies,blocked=exclusions()
    counts=Counter()
    retained=Counter()
    with (d/'candidates.jsonl').open('x') as out:
        for src in ('spp','bigcode'):
            for i,line in enumerate((d/(src+'.jsonl')).open()):
                try:
                    raw=extract(src,json.loads(line),i)
                    if not raw:
                        continue
                    r=parse(raw,c)
                    if not r:
                        continue
                    task=normalize(r['task'])
                    body=canonical(r['body'])
                    shape=structure(r['body'])
                    if not task or task in tasks or body in bodies or shape in blocked or counts[shape]>=2:
                        continue
                    r.update(id=f'{src}-{i}',group=src,origin=raw['seq_id'])
                    tasks.add(task)
                    bodies.add(body)
                    counts[shape]+=1
                    retained[src]+=1
                    print(json.dumps(r),file=out)
                except (ValueError,AttributeError,IndexError,RecursionError,TypeError,SyntaxError,KeyError):
                    continue
    print('candidates',retained,'shapes',len(counts))


def certify(d):
    cmd=sandbox()
    allrows=rows(d/'candidates.jsonl')
    scores=grade(cmd,[(r['sig']+'\n'+r['body'],r['tests']) for r in allrows])
    with (d/'data/approved.jsonl').open('x') as out:
        for (reason,n),r in zip(scores,allrows,strict=True):
            if reason=='pass' and n==len(r['tests']):
                print(json.dumps(r),file=out)
    print(Counter((r['group'],s[0]) for r,s in zip(allrows,scores)),flush=True)


if __name__=='__main__':
    {'collect':collect,'certify':certify}[sys.argv[1]](Path(sys.argv[2]))
