"""Rebuild the original AutoDL weights.zip without a network or PyTorch."""
from pathlib import Path
from hashlib import sha256
import json, os, tempfile, zipfile

ROOT = Path(__file__).resolve().parent
def digest(path):
    h = sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def check(path, expect):
    if not path.is_file() or digest(path) != expect:
        raise SystemExit(f'Missing or incorrect SHA-256: {path.name}')

def main():
    spec = json.loads((ROOT/'weights'/'manifest.json').read_text(encoding='utf-8'))
    dest = ROOT/'weights.zip'
    if dest.exists():
        check(dest, spec['sha256'])
        print('Verified existing', dest)
        return
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=ROOT, delete=False) as out:
            tmp = Path(out.name)
            for idx, part in enumerate(spec['parts']):
                name = f'weights.zip.part{idx:02d}'
                if part['file'] != name:
                    raise SystemExit('Unexpected part order')
                src = ROOT/'weights'/name
                check(src, part['sha256'])
                with src.open('rb') as f:
                    for buf in iter(lambda: f.read(1024 * 1024), b''):
                        out.write(buf)
        check(tmp, spec['sha256'])
        with zipfile.ZipFile(tmp) as z:
            if z.testzip() is not None:
                raise SystemExit('ZIP integrity check failed')
            for filename, expected in spec['models'].items():
                if sha256(z.read(filename)).hexdigest() != expected:
                    raise SystemExit(f'Model check failed: {filename}')
        os.link(tmp, dest)
        print('Verified both models and restored',dest)
        print('SHA-256',spec['sha256'])
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
if __name__ == '__main__':
    main()
