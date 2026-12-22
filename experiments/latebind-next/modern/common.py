"""Local-only artefacts live outside the tracked source tree."""
from pathlib import Path
import hashlib, json, os, tempfile
ROOT = Path(__file__).resolve().parents[1]
RUN = Path(os.environ.get("LATEBIND_RUN", ROOT / "runs/modern")).resolve()
RAW = RUN / "raw"
REPORT = ROOT / "modern/reports"

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def key(s):
    return hashlib.sha256(s.encode()).hexdigest()

def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
    os.replace(f.name, path)

def write(path, obj):
    atomic(path, (json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True)+"\n").encode())

def dump(path, rows):
    atomic(path, "".join(json.dumps(x, ensure_ascii=False, sort_keys=True)+"\n" for x in rows).encode())

def read(path):
    with path.open(encoding="utf8") as f:
        for line in f:
            yield json.loads(line)
