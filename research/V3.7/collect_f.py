"""Fetch supplemental replication only after its queue has finished."""
import os,subprocess as sp,sys,shutil
from common import *
from package37 import package
root=P(sys.argv[1]).resolve()
host=os.environ['LB_HOST']+':LateBind/study37/supplement/'
def pull(name,path):
    sp.run(['rsync','-a','--timeout=240',host+name,str(path)],check=True)
def main():
    base=root/'extra';base.mkdir(exist_ok=True)
    target=P('supplement');target.mkdir(exist_ok=True)
    pull('queue.jsonl',target)
    assert sum(r.get('rc')==0 for r in rows(target/'queue.jsonl'))==3
    pull('raw',base)
    (base/'pred').mkdir(exist_ok=True)
    for p in (base/'raw').glob('P1-*'):
        dest=(base/'pred' if p.suffix=='.jsonl' else P('selection'))/p.name.replace('P1-','F1-')
        shutil.copyfile(p,dest)
    for s in range(3711,3714):
        job=f'P1-{s}'
        pull('runs/'+job,base)
        assert read(base/job/'settings.json')['pack']==read(OLD/'protocol.json')['hashes']['F']
        package(base/job,base/'packages',target/job)
        meta=read(base/'packages'/(job+'.json'))
        old=base/'packages'/meta['name']
        meta['job']=f'F1-{s}'
        meta['name']=f'V37-F1-{s}.zip'
        dest=root/'packages'/meta['name']
        if not dest.exists():os.link(old,dest)
        assert sha(dest)==meta['sha256']
        dump(root/'packages'/f'F1-{s}.json',meta)
    dump('assets_manifest.json',[read(p) for p in sorted((root/'packages').glob('*.json'))])
if __name__=='__main__':main()
