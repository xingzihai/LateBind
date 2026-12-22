"""End-to-end integrity and paired-data audit. No inference on confirmation data."""
from analyze4 import *
from private4 import install,mid,sha
from zipfile import ZipFile
import tempfile
def check_all(src):
    frozen=json.loads((REP/'freeze.json').read_text())
    assert all(digest(DIR/p)==h for p,h in frozen['files'].items())
    catalog={}
    found=set()
    with tempfile.TemporaryDirectory(dir=OUT) as clean:
        d=Path(clean)
        for path in sorted(src.glob('LB4-*.zip')):
            catalog[path.name]=digest(path)
            install(path,d)
            with ZipFile(path) as z:
                files=json.loads(z.read('manifest.json'))
                assert set(z.namelist())==set(files)|{'manifest.json'}
                found.update(files)
        ns=[p.parent.name for p in d.glob('*/model.npz')]
        assert set(frozen['models']).issubset(ns)
        assert digest(d/'vocab.json')==json.loads((REP/'data.json').read_text())['vocab']
        for n in ns:
            r=json.loads((d/n/'done.json').read_text())
            assert r['sha']==digest(d/n/'model.npz')
            if '-gate' in n or n.endswith('query'):
                from head4 import rebuild
                w=rebuild(n,d/n/'model.npz')
            else:w=restore(n,d/n/'model.npz')
            assert fingerprint(w)==r['full']
            if n.endswith('tiny'):continue
            assert r['full']==frozen['models'][n]
            for split in ['dev','confirm']:
                folder=d/n/split
                log=json.loads((folder/'index.json').read_text())
                assert set(log)==set(panels(n))
                for p,rec in log.items():assert digest(folder/(p+'.npz'))==rec['sha']
        for f in ('train.jsonl','dev.jsonl','confirm.jsonl',mid):assert digest(d/f)==digest(OUT/f)
        for p in (OUT/'rules').rglob('*.npz'):assert digest(p)==digest(d/p.relative_to(OUT))
        for split in ('dev','confirm'):
            for n in CORE[:6]:assert (d/n/split/'probe.json').exists()
        write(REP/'audit.json',dict(archives=catalog,members=len(found),models=sorted(ns),frozen_models=len(frozen['models']),panels_per_split=sum(len(panels(n)) for n in frozen['models']),full_fingerprints=True))
        print('verified',len(catalog),'packages',len(ns),'models',len(found),'members')
if __name__=='__main__':check_all(Path(sys.argv[1]))
