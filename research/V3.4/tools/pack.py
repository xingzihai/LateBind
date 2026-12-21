"""Run at a completed training workspace root. Create new files outside the training tree."""
import sys,json,zipfile,shutil,hashlib,re,pickletools
from pathlib import Path

def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def check(file):
    with zipfile.ZipFile(file) as z:
        data=z.read(next(i for i in z.namelist() if i.endswith('/data.pkl')))
        for op,arg,_ in pickletools.genops(data):
            if 'UNICODE' in op.name and re.search(r'/|@|password|secret|key=|ssh|github_|ghp_|10\.10\.',arg,re.I):
                raise ValueError(file)
    s=file.parent/'summary.json'
    if s.exists():
        expected=json.loads(s.read_text()).get('sha256',{}).get(file.name)
        if expected:assert digest(file)==expected,file

def build(folder):
    out=Path(folder)
    out.mkdir(parents=True,exist_ok=True)
    v2=Path('LateBind-Coder-V2/s4000')
    z=v2/'weights.zip'  # run s4000/restore.py first
    assert digest(z)==json.loads((v2/'weights/manifest.json').read_text())['sha256']
    shutil.copyfile(z,out/'V2-S4000-weights.zip')
    v=Path('runs')
    d=v/'formal-s2702-5m'
    earlier=[d/k for k in ['candidate','control','span']]
    pilot=[v/'v100-pilot'/k for k in ['candidate','control']]
    charts=[v/('v%d-100m'%i) for i in (32,33,34)]
    def pack(name,files):
        target=out/(name+'.zip')
        paths=sorted(set(files))
        assert paths
        for p in paths:
            if p.suffix=='.pt':check(p)
        with zipfile.ZipFile(target.with_suffix('.partial'),'x',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            for p in paths:
                assert not p.is_symlink() and p.is_file()
                z.write(p,p)
        target.with_suffix('.partial').rename(target)
        print(target.name,target.stat().st_size,flush=True)
    for i,folder in enumerate(charts[1:],33):
        p=folder/f'LateBind-Coder-V{i}-inference.zip'
        with zipfile.ZipFile(p) as z:
            for k in z.namelist():
                if k.endswith('.pt'):
                    check(Path(k))
                    assert hashlib.sha256(z.read(k)).hexdigest()==digest(Path(k))
                else:
                    assert k=='README.txt' or z.read(k)==Path(k).read_bytes(),k
                    assert not re.search(rb'/home/|10\.10\.|password|ghp_|github_pat_|BEGIN PRIVATE KEY',z.read(k),re.I)
        shutil.copyfile(p,out/p.name)
        print(p.name,flush=True)
    def mainweights(folders):
        return [p for f in folders for p in f.glob('*.pt') if p.stem in ('late','transformer','noloss','base')]
    pack('V32-weights',mainweights([charts[0]/'long'])+[charts[0]/'data/vocab.json'])
    pack('V30-V31-weights',mainweights(earlier)+[v/'r1-v1/candidate/vocab.json'])
    pack('R0-pilot-weights',mainweights(pilot+[v/'v100-r0/stability/full']))
    for base in charts[::-1]:
        prefix=base.name.split('-')[0].upper()
        seeds=sorted(base.glob('seed-*'))
        seeds=[f for f in seeds if f.is_dir()]
        pack(prefix+'-seeds',mainweights(seeds))
        pack(prefix+'-joint',[base/'long/pair.pt'])
    for f in earlier+pilot:
        pack(('V30-' if f in earlier else 'pilot-')+('V31-span' if f.name=='span' else f.name)+'-joint',[f/'pair.pt'])
    for base in charts[::-1]+earlier:
        islong=base in charts
        root=base/'long' if islong else base
        prefix=base.name.split('-')[0].upper() if islong else 'formal-'+base.name
        pts=sorted(root.glob('snapshot-*.pt'),key=lambda p:int(p.stem.split('-')[1]))
        pack(prefix+'-trajectory',pts[:-1])
    for base in charts[::-1]:
        for f in sorted(base.glob('seed-*/pair.pt')):
            pack(base.name[:3].upper()+'-'+f.parent.name+'-joint',[f])

if __name__=='__main__':build(sys.argv[1])
