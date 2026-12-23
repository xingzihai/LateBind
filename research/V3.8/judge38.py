"""Run under python3 -ISB using the archived namespace and resource limits."""
import sys
from pathlib import Path as P
V=P(__file__).resolve().parent
sys.path.insert(0,str(V.parent/'V3.7'))
from judge import isolated,grade
from common import read,rows,dump,sha,write
from binding32 import codec

def verify():
    cmd=isolated()
    out={}
    for split in ['train','dev','confirm']:
        path=P('sets')/(split+'.jsonl')
        assert sha(path)==read(V/'splits38.json')[split]['sha256']
        jobs=[]
        for i,r in enumerate(rows(path)):
            if i%8==0:pair=[]
            if i%8>=2:continue
            pair.append((r['sig']+'\n'+r['body'],r['tests']))
            if len(pair)==2:
                for j in range(2):
                    jobs.extend((pair[j][0],pair[j^flip][1]) for flip in range(2))
        for j,((tag,n),(_,tests)) in enumerate(zip(grade(cmd,jobs),jobs,strict=True)):
            assert (tag=='wrong' and n<len(tests)) if j%2 else (tag=='pass' and n==len(tests)),(split,j,tag,n)
        out[split]=dict(references=len(jobs)//2,opposite_fails=len(jobs)//2)
        print(split,out[split],flush=True)
    dump('verified38.json',out)
if __name__=='__main__' and sys.argv[1]=='verify':verify()

def questions(label):
    if label=='novel34':return list(rows(V.parent/'V3.5/received/M/novel34.jsonl'))
    if label=='old':
        f=P('sets37/confirm.jsonl')
        assert sha(f)==read(V.parent/'V3.7/splits.json')['confirm']['sha256']
    else:
        name='train' if label=='narrow' else label
        f=P('sets')/(name+'.jsonl')
        assert sha(f)==read(V/'splits38.json')[name]['sha256']
    result=list(rows(f))
    if label=='narrow':result=[r for i,r in enumerate(result[:256]) if i%8<2]
    return result

def assess(cmd,tasks,predictions):
    c=codec('data')
    jobs=[]
    for q,r in zip(tasks,predictions,strict=True):
        t=r['tokens']
        assert q['id']==r['id'] and (t[-1]==4)==r['eos'] and len(t)<=128 and 4 not in t[:-1]
        assert r['code']==q['sig']+'\n'+c.decode(t[:-1] if r['eos'] else t,q['sig'])
        jobs.append((r['code'],q['tests']))
    results=grade(cmd,jobs)
    for q,r,(tag,n) in zip(tasks,predictions,results,strict=True):
        r.update(reason=tag,passed=n,cases=len(q['tests']),ok=tag=='pass' and n==len(q['tests']))
    return predictions

def score(folder,kind):
    cmd=isolated()
    target=folder/'scored'
    target.mkdir(exist_ok=True)
    files=folder.glob('*/gen-*.jsonl') if kind=='pilot' else folder.glob('*.jsonl')
    cache={}
    for path in sorted(files):
        if path.name.endswith('-forced.jsonl'):continue
        label='narrow' if kind=='pilot' else path.stem.split('-')[0]
        if label not in cache:cache[label]=questions(label)
        dest=target/((path.parent.name+'-' if kind=='pilot' else '')+path.name)
        if dest.exists():continue
        out=assess(cmd,cache[label],list(rows(path)))
        write(dest.with_suffix('.part'),out)
        dest.with_suffix('.part').rename(dest)
        print(dest.name,sum(r['ok'] for r in out),len(out),flush=True)
if __name__=='__main__' and sys.argv[1]=='score':score(P(sys.argv[2]),sys.argv[3])
