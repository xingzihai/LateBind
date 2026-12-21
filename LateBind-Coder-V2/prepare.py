"""Restore the four published inputs without downloading anything or replacing local edits."""
from pathlib import Path
import zipfile, hashlib, tempfile, os
root=Path(__file__).resolve().parent
def verify(data,sha):
    return hashlib.sha256(data).hexdigest()==sha
def prepare():
    sums={name:sha for sha,name in (s.split() for s in (root/'data.sha256').read_text().splitlines())}
    if set(sums)!={'train.jsonl','dev.jsonl','test.jsonl','vocab.json'}:
        raise ValueError('Unexpected input manifest')
    with zipfile.ZipFile(root/'inputs.zip') as ar:
        for name,sha in sums.items():
            path=root/name
            if path.exists():
                if not verify(path.read_bytes(),sha):
                    raise RuntimeError(f'{name} differs from the release. Please use a clean checkout.')
                continue
            if ar.getinfo(name).file_size>30_000_000:raise ValueError(name)
            buf=ar.read(name)
            if not verify(buf,sha):raise ValueError(name)
            with tempfile.NamedTemporaryFile(dir=root,delete=False) as f:
                f.write(buf)
            try:
                os.link(f.name,path)
            finally:
                os.unlink(f.name)
if __name__=='__main__':prepare()
