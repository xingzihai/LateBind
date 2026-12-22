"""Inspect local Phase II archives without altering them or publishing storage IDs."""
from pathlib import Path
import hashlib,zipfile,tempfile,os,json,subprocess,sys
from common import ROOT,write,digest
P=ROOT/'phase3'
def check(root):
    old=ROOT/'phase2'
    result={}
    for line in (old/'SHA256SUMS').read_text().splitlines():
        expected,name=line.split()
        p=root/name
        item=result[name]=dict(sha256=digest(p),bytes=p.stat().st_size,versioned=all(k in os.listxattr(p) for k in ('user.library-file-id','user.library-file-version')))
        assert item['sha256']==expected
        with zipfile.ZipFile(p) as z:
            meta=json.loads(z.read('manifest.json'))
            for k,v in meta['sha256'].items(): assert hashlib.sha256(z.read(k)).hexdigest()==v
            item['verified_members']=len(meta['sha256'])
    with tempfile.TemporaryDirectory(dir=root) as d,zipfile.ZipFile(root/'LateBind-Next-II-Address.zip') as z:
        for f in ('multi-11-next-227.npz','vocab.json'): z.extract(f,d)
        subprocess.run([sys.executable,str(Path(__file__).resolve()),'regress'],cwd=d,check=True,env=dict(os.environ,LATEBIND_RUN=d))
        regression=json.loads((Path(d)/'regression.json').read_text())
    write(P/'reports'/'assets.json',dict(archives=result,regression=regression))
    print(regression)
def regress():
    from binding import story,calc
    from address import prepare,inputs,objective,extract
    from decode import load
    c=prepare('char')
    rows=list(story())
    w=load(Path('multi-11-next-227.npz'))
    answers=[]
    for i in range(0,len(rows),32):
        b=[(r[3],r[4]) for r in rows[i:i+32]]
        hits=objective(w,'multi',inputs(c,b))
        answers.extend(extract(t,x,y) for (t,_),(x,y) in zip(b,hits))
    d=calc(rows,answers)
    assert d==json.loads((ROOT/'phase2/reports/binding.json').read_text())['results']['multi-11']
    pair=('昨天小明在北京，今天小明在广州。','小明今天在哪？')
    ans=extract(pair[0],*objective(w,'multi',inputs(c,[pair]))[0])
    assert ans=='广州'
    write(Path('regression.json'),dict(model='multi-11',n=len(rows),expected_cli_output=ans,old_aggregates_exact=True,
        scores=d,ordered_answers_sha256=hashlib.sha256(json.dumps(answers,ensure_ascii=False).encode()).hexdigest()))
if __name__=='__main__':
    if sys.argv[1]=='regress': regress()
    else: check(Path(sys.argv[1]).resolve())
