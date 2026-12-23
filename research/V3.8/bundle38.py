"""Publish only model-generated or synthetic evidence and numerical logs.
Never follow symlinks into the corpus, SSH configuration or private checkpoints.
"""
from pathlib import Path as P
import gzip,shutil,sys,json,hashlib
from results38 import *
from mechanism38 import measure

def copy(src,dest):
    assert src.is_file() and not src.is_symlink() and src.suffix in ('.csv','.json','.jsonl')
    dest.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(src,dest)

def ziptext(src,dest):
    assert src.suffix in ('.jsonl','.csv','.json') and src.is_file() and not src.is_symlink()
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_bytes(gzip.compress(src.read_bytes(),compresslevel=6,mtime=0))

def compile_data(root,dest):
    dest.mkdir(exist_ok=True,parents=True)
    for f in ['gate38.json','gate8.json','decision.json','seal38.json','validation-cuda.json',
              'controls-cuda.json','product-cuda.json','replay-cuda.json','pilotstats.csv','monitor.jsonl']:
        if (root/f).exists():copy(root/f,dest/f)
    if (root/'parity-T.json').exists():copy(root/'parity-T.json',dest/'default-parity-T.json')
    for f in root.glob('restored-*.json'):copy(f,dest/f.name)
    for f in (root/'graph-test').glob('*.json'):copy(f,dest/'graph-test'/f.name)
    for f in root.glob('calibration-*.json'):copy(f,dest/'calibration'/f.name)
    for group in ['gpu-pilot','jobs']:
        for job in sorted((root/group).iterdir()):
            out=dest/group/job.name
            if job.name=='scored':
                for f in job.glob('*.jsonl'):ziptext(f,out/(f.name+'.gz'))
                continue
            if not job.is_dir():continue
            for f in job.glob('*.json'):copy(f,out/f.name)
            for f in job.glob('*.jsonl'):
                if not f.name.startswith(('log-','steps-')):continue
                ziptext(f,out/(f.name+'.gz'))
    for group in ['outputs','probes']:
        for f in sorted((root/group).glob('*/scored/*.jsonl')):
            ziptext(f,dest/(str(f.relative_to(root))+'.gz'))
        if group=='probes':
            for f in (root/group).glob('*/dev-forced.jsonl'):ziptext(f,dest/(str(f.relative_to(root))+'.gz'))
    for folder in root.glob('perf[0-9]*'):
        for f in folder.iterdir():
            if f.suffix=='.csv':copy(f,dest/folder.name/f.name)
            elif f.suffix in ('.json','.jsonl'):ziptext(f,dest/folder.name/(f.name+'.gz'))

def tables(root,dest):
    training(root,dest)
    suites(root,dest)
    confirm(root/'outputs',dest)
    interventions(root,dest)
    measure(root,dest)
    speed(root,dest)
    p=dest/'steps.csv'
    ziptext(p,dest/'steps.csv.gz')
    # The uncompressed table is only scratch data; keep it in the working run.
    shutil.move(str(p),str(root/'step-table.csv'))

def expand(src,work):
    for f in src.rglob('*'):
        if not f.is_file():continue
        rel=f.relative_to(src)
        if len(rel.parts)<2:continue
        target=work/rel
        target.parent.mkdir(exist_ok=True,parents=True)
        if f.suffix=='.gz':
            with gzip.open(f,'rb') as fh,target.with_suffix('').open('xb') as out:shutil.copyfileobj(fh,out)
        else:copy(f,target)

if __name__=='__main__':
    mode,root,dest=sys.argv[1:]
    if mode=='bundle':compile_data(P(root),P(dest))
    elif mode=='tables':tables(P(root),P(dest))
    elif mode=='expand':expand(P(root),P(dest))
    else:raise ValueError(mode)
