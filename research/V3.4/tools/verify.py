"""Verify the archive offline. Optionally check one or more downloaded ZIPs without loading torch."""
from pathlib import Path
import argparse
import hashlib
import json
import zipfile

D = Path(__file__).resolve().parents[1]
ROOT = D.parents[1]


def digest(f):
    return hashlib.file_digest(f, "sha256").hexdigest()


def check(ok, name):
    if not ok:
        raise ValueError(str(name))


def verify_sources():
    files = {}
    for line in (D / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        p = ROOT / name
        check(p.resolve().is_relative_to(ROOT), p)
        with p.open("rb") as f:
            check(digest(f) == expected, p)
        files[name] = expected
    print("Verified source and research files", len(files))
    hashes = set(files.values())
    runs = json.loads((D / "configs/training_runs.json").read_bytes())
    for run, cfg in runs.items():
        for name, key in cfg.get("code", {}).items():
            check(key in hashes, (run, name, key))
    print("All recorded trainer source hashes found")


def verify_archive(p, records):
    spec = records[p.name]
    check(p.stat().st_size == spec["bytes"], p)
    with p.open("rb") as f:
        check(digest(f) == spec["sha256"], p)
    with zipfile.ZipFile(p) as z:
        items = [i for i in z.infolist() if not i.is_dir()]
        check(len(items) == len(spec["members"]), p)
        details = {x["path"]: x for x in spec["members"]}
        check(len(details) == len(items) == len(set(i.filename for i in items)), p)
        for item in items:
            name = item.filename
            check(not Path(name).is_absolute() and ".." not in Path(name).parts, name)
            check(item.file_size == details[name]["bytes"], name)
            with z.open(item) as f:
                check(digest(f) == details[name]["sha256"], name)
    print("Verified ZIP and all members", p.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="*", type=Path)
    args = parser.parse_args()
    verify_sources()
    records = {i["name"]: i for i in json.loads((D / "assets_manifest.json").read_bytes())["release"]}
    for archive in args.archives:
        verify_archive(archive, records)
