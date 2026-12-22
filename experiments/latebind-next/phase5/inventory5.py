"""Validate all private packages, or combine verified shipping manifests. No model selection."""
from data5 import *
from zipfile import ZipFile
from argparse import ArgumentParser
def labels():
    return ['Data','Restart','Diagnostic']+NAMES+['Stages-'+n for n in NAMES[6:]]+['Eval-'+n for n in NAMES]
def inventory(folder,shipped):
    members=[];sums=[];stats=[];seen={}
    for label in labels():
        fname='LB5-'+label+'.zip'
        path=folder/fname
        if shipped:
            d=readj(folder/(label+'.json'))
            h=d['sha'];files=d['members'];zsize=d['size']
            assert d['archive']==fname
            assert readj(folder/(label+'.ok'))==dict(sha=h,installed=len(files))
            receipt=readj(folder/(fname+'.receipt'))
            assert receipt['hash']==h and receipt['size']==zsize
        else:
            h=digest(path);zsize=path.stat().st_size
            with ZipFile(path) as z:
                files=json.loads(z.read('manifest.json'))
                assert set(z.namelist())==set(files)|{'manifest.json'}
                for f,v in files.items():assert hashlib.sha256(z.read(f)).hexdigest()==v
        sums.append(f'{h}  {fname}\n')
        for f,v in sorted(files.items()):
            assert seen.setdefault(f,v)==v
            members.append(dict(archive=fname,member=f,sha256=v))
        stats.append(dict(name=fname,bytes=zsize,members=len(files)))
    for split in ['dev','confirm']:
        costs=list(csv.DictReader((REP/(split+'-cost.csv')).open()))
        for r in costs:
            k='/'.join([r['model'],split,r['step'],r['panel']+'.npz'])
            assert seen['cache/'+k]==r['sha'] and seen['run/'+k]==r['rawsmall']
    checks=''.join(sums)
    print(dict(packages=len(sums),members=len(members),unique=len(seen),bytes=sum(x['bytes'] for x in stats)))
    folderout=folder.resolve()/'verify'
    if shipped:
        folderout.mkdir(exist_ok=True)
        (folderout/'SHA256SUMS').write_text(checks)
        table(folderout/'archives.csv',stats)
        for i in range(0,len(members),650):table(folderout/('members-%d.csv'%(1+i//650)),members[i:i+650])
    else:
        assert (folderout/'SHA256SUMS').read_text()==checks
        listed=[row for p in sorted(folderout.glob('members-*.csv')) for row in csv.DictReader(p.open())]
        assert members==listed
if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('folder',type=Path)
    ap.add_argument('--shipped',action='store_true')
    a=ap.parse_args()
    inventory(a.folder,a.shipped)
