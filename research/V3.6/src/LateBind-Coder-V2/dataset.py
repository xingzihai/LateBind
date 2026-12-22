"""Build closed-world training data and separate evaluation sets. No generated candidates here."""
import json, ast, random, re,collections,hashlib
from pathlib import Path
from harness import run
from itertools import product
R=random.Random(314159)
def save(fn,x):Path(fn).write_text(json.dumps(x,ensure_ascii=False,indent=1))
def get(fn):return json.loads(Path(fn).read_text())
def dump(fn,rows):
    with open(fn+'.jsonl','w') as file:
        for r in rows:file.write(json.dumps(r,ensure_ascii=False)+'\n')
def rows(fn):return [json.loads(s) for s in Path(fn+'.jsonl').read_text().splitlines()]
def example(group,idx,task,a,body,tests):
    return dict(group=group,id=idx,task=task,sig=f'def solve({a}):',body='    '+body.replace('\n','\n    '),tests=tests)
def canonical(body):
    # Ignore identifier choice, formatting and unused function names.
    t=ast.parse('def solve(z):\n'+body);names={}
    for n in ast.walk(t):
        if isinstance(n,ast.Name) and n.id not in {'sum','abs','min','max','list','set','len','sorted','str','int','any','all','tuple','range','round','reversed','dict','float','ord','chr'}:
            n.id=names.setdefault(n.id,'var'+str(len(names)))
    return ast.dump(t)
pattern=re.compile(r'\n *| ?[A-Za-z_][A-Za-z_0-9]*| ?[0-9]+| ?(?:\*\*|//|==|<=|>=|!=|\+=|-=|\*=|//=|[^\w\s])|.',re.S)
def pieces(s):return pattern.findall(s)
def vocab(pool):
    c=collections.Counter(w for row in pool for key in ['task','sig','body'] for w in pieces(row[key]) if len(w.encode())>1)
    v=[w for w,n in c.most_common(2444-261)]
    print('vocabulary',len(v)+261)
    assert len(v)==2444-261
    return v
class Codec:
    def __init__(self,v=None):
        self.v=v if v is not None else get('vocab.json')
        self.d={w:i+261 for i,w in enumerate(self.v)}
    def enc(self,text):
        out=[]
        for s in pieces(text):
            if s in self.d:out.append(self.d[s])
            else:out.extend(b+5 for b in s.encode())
        return out
    def dec(self,seq):
        return b''.join(self.v[i-261].encode() if i>=261 else bytes([i-5]) if i>=5 else b'<?>' for i in seq).decode(errors='replace')
    def prompt(self,r):return [1]+self.enc(r['task'])+[2]+self.enc(r['sig'])+[3]
    def pair(self,r):
        p=self.prompt(r);return p+self.enc(r['body'])+[4],len(p)
