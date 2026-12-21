"""Reassemble the original CPU checkpoints locally. Requires only Python."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'checkpoints'
TARGET = ROOT / 'LateBind-Poetry-V4'


def restore(name, spec):
    dest = TARGET / name
    if dest.exists():
        with dest.open('rb') as stream:
            if (dest.stat().st_size == spec['bytes'] and
                    hashlib.file_digest(stream, 'sha256').hexdigest() == spec['sha256']):
                print('OK', name)
                return
        raise FileExistsError(f'{name} differs from the published checkpoint. Move it aside to restore.')
    digest = hashlib.sha256()
    with NamedTemporaryFile(dir=TARGET, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        with tmp.open('wb') as stream:
            for part in spec['parts']:
                with (SOURCE / part).open('rb') as chunk:
                    while block := chunk.read(1024 * 1024):
                        digest.update(block)
                        stream.write(block)
        if tmp.stat().st_size != spec['bytes'] or digest.hexdigest() != spec['sha256']:
            raise ValueError(f'{name} failed verification. Check the files in checkpoints/.')
        tmp.replace(dest)
        print('Restored and verified', name)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inference-only', action='store_true', help='Restore only V3 and V4 inference weights.')
    args = parser.parse_args()
    files = json.loads((SOURCE / 'manifest.json').read_text(encoding='utf-8'))
    for name, spec in files.items():
        if args.inference_only and name not in ('v3.pt', 'v4.pt'):
            continue
        restore(name, spec)


if __name__ == '__main__':
    main()
