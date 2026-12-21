"""Post-hoc AST diagnostics. Identify explicit list/sum conflicts without executing predictions."""
import ast
from collections import Counter
from pathlib import Path
import sys
import json

from review33 import scored,KINDS,grouped,NEW


def outer(code):
    try:
        node=ast.parse(code).body[0].body
    except (SyntaxError, ValueError, RecursionError, IndexError, AttributeError):
        return 'unparsed'
    if len(node)==1 and isinstance(node[0],ast.Return):
        expr=node[0].value
        if isinstance(expr,(ast.ListComp,ast.List)):
            return 'list'
        if isinstance(expr,ast.Call) and isinstance(expr.func,ast.Name) and expr.func.id in ('sum','list'):
            return expr.func.id
    return 'other'


def count(rows,model):
    counts=Counter()
    for r in rows:
        if r[model]['ok']:
            counts['pass']+=1
            continue
        expect=outer(r['sig']+'\n'+r['body'])
        assert expect in ('sum','list')
        actual=outer(r[model]['code'])
        if actual in ('sum','list'):
            counts['wrong_same_outer' if expect==actual else f'{expect}_to_{actual}']+=1
        else:
            counts[actual]+=1
    return counts


def inspect(d):
    result={}
    names=['seed-2702','seed-2703','seed-2704','prior']+[p.stem.removesuffix('-new33') for p in
           sorted((d/'scores').glob('snapshot-*-new33.json'))]+['long','cpuon','off']
    for tag in names:
        if not (d/'scores'/f'{tag}-new33.json').exists():
            continue
        groups=grouped(scored(d,tag,'new33'))
        result[tag]={k:{m:count(groups[k],m) for m in KINDS} for k in NEW}
        print(tag,*[dict(result[tag]['new-reverse'][m]) for m in KINDS])
    (d/'error-types.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    inspect(Path(sys.argv[1]))

