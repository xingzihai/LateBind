from pathlib import Path as P
import sys,hashlib,json
HERE=P(__file__).resolve().parent
OLD=HERE.parent/'V3.6'
SRC=OLD/'src/LateBind-Coder-V3'
sys.path.insert(0,str(SRC))
def sha(p):return hashlib.sha256(P(p).read_bytes()).hexdigest()
def read(p):return json.loads(P(p).read_text())
def rows(p):
    with P(p).open() as f:
        for line in f:yield json.loads(line)
def dump(p,obj):P(p).write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')
def write(p,items):
    with P(p).open('w') as f:
        for r in items:print(json.dumps(r,separators=(',',':')),file=f)
def corpus(d):
    manifest=read(d/'manifest.json')
    assert sha(d/'manifest.json')==read(OLD/'protocol.json')['hashes']['M']
    for name,h in manifest['hashes'].items():assert sha(d/name)==h
    for name in ['parent.jsonl','more.jsonl']:yield from rows(d/name)
