"""Move selected verified read-only files from ephemeral cache to local disk."""
from archive6 import *
def move(n):
    d=CACHE/n
    assert (OUT/n/'done.json').exists()
    assert (OUT/n/'installed').exists() or (OUT/n/'reclaimed').exists()
    f=d/('resume.npz' if n.endswith('-P') else 'model.npz')
    target=OUT/'kept'/n/f.name
    if f.is_symlink():
        assert f.resolve()==target and target.is_file()
        return
    assert shutil.disk_usage(OUT).free>f.stat().st_size+640*2**20
    target.parent.mkdir(exist_ok=True,parents=True)
    if not target.exists():
        tmp=target.with_suffix('.tmp')
        shutil.copyfile(f,tmp)
        assert digest(f)==digest(tmp)
        os.replace(tmp,target)
    assert digest(target)==digest(f)
    ln=f.with_suffix('.link')
    if not ln.is_symlink():ln.symlink_to(target)
    assert ln.resolve()==target
    os.replace(ln,f)
    print(n,flush=True)
if __name__=='__main__':
    for n in sys.argv[1:]:move(Path(n).name)
