"""Download at immutable revisions (or verify a manually populated cache)."""
import argparse, json, urllib.request, hashlib
from common import RAW, ROOT, atomic, digest

def fetch(offline=False):
    for row in json.loads((ROOT/'modern/sources.json').read_text()):
        path = RAW / row['file']
        if not path.exists() and not offline:
            url = 'https://raw.githubusercontent.com/{repo}/{rev}/{path}'.format(**row)
            with urllib.request.urlopen(url, timeout=120) as response:
                b = response.read(25_000_001)
            if len(b)>25_000_000 or hashlib.sha256(b).hexdigest()!=row['sha256']:
                raise ValueError('unverified data at '+url)
            atomic(path,b)
        if not path.exists() or digest(path)!=row['sha256']:
            raise ValueError('missing or changed source '+str(path))
        print('verified',path.name)

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--offline',action='store_true')
    fetch(p.parse_args().offline)
