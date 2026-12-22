"""Portable synthetic data. No external corpus examples, IDs or answer logs."""
from shortcuts import OUT,REPORT
from common import RUN,digest,write,dump,read
from composition import natural
from segmentation import prepare
from pathlib import Path
import tempfile,json,zipfile,hashlib,argparse

def build(path):
    expected=json.loads((REPORT/'composition.json').read_text())
    files={'vocab.json':(RUN/'vocab.json').read_bytes()}
    data={}
    for name in ['train','dev','confirm']:
        f=OUT/(name+'.jsonl')
        assert digest(f)==expected[name]['sha256']
        rows=list(read(f))
        synth=[r for r in rows if r['kind']!='cmrc']
        assert synth==rows[:len(synth)] and all(r['group'].startswith(name+'-') for r in synth)
        assert all(set(r)=={'group','kind','text','q','a','pool','novel','side','depth'} for r in synth)
        files[name+'.synthetic.jsonl']=''.join(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n' for r in synth).encode()
        data[name]=dict(synthetic=len(synth),cmrc_to_reconstruct=len(rows)-len(synth),sha256=digest(f))
    cfg=dict(release='LateBind-Next 7M Phase II',splits=data,
        guide='https://github.com/xingzihai/LateBind/blob/research/latebind-next/experiments/latebind-next/phase2/BACKENDS.md',
        sha256={k:hashlib.sha256(v).hexdigest() for k,v in files.items()})
    with zipfile.ZipFile(path,'x',compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('manifest.json',json.dumps(cfg,indent=2))
        for n,p in files.items(): z.writestr(n,p)
    print(path,path.stat().st_size,digest(path))

def unpack(path,dest):
    dest.mkdir(parents=True,exist_ok=False)
    expected=json.loads((REPORT/'composition.json').read_text())
    c=prepare('char')
    with zipfile.ZipFile(path) as z:
        manifest=json.loads(z.read('manifest.json'))
        assert digest(RUN/'vocab.json')==hashlib.sha256(z.read('vocab.json')).hexdigest()
        for name,source,count in [('train','train',2048),('dev','tune',256),('confirm',None,0)]:
            k=name+'.synthetic.jsonl'
            raw=z.read(k)
            assert hashlib.sha256(raw).hexdigest()==manifest['sha256'][k]
            rows=[json.loads(s) for s in raw.decode().splitlines()]
            if count: rows+=list(natural(c,source))[:count]
            out=dest/(name+'.jsonl')
            dump(out,rows)
            assert digest(out)==expected[name]['sha256']
            print(name,len(rows),digest(out))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('task',choices=['build','restore','check'])
    p.add_argument('file',type=Path)
    p.add_argument('--dest',type=Path)
    args=p.parse_args()
    if args.task=='build': build(args.file)
    elif args.task=='restore':
        if args.dest is None: p.error('--dest must point to a new directory')
        unpack(args.file,args.dest)
    else:
        with tempfile.TemporaryDirectory(dir=OUT) as d: unpack(args.file,Path(d)/'test')
