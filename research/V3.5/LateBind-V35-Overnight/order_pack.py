#!/usr/bin/env python3
"""Order controls for 97fca09. Only writes new files. No GPU, network, or training.
python order_pack.py CHECKOUT --check
python order_pack.py CHECKOUT --data /.../v34-100m/data --new /.../order-packs
"""
from collections import Counter
from pathlib import Path
import argparse, hashlib, json, sys

PACK = "b01ea16eb5d0ee602dba6d4d894cbc95acfdc61de8413f630dc37463e9a4ddc8"
VOCAB = "8add83bc60dd0005ff014d2ca72d0a7d90620f78618efeef18579fdf92a2388e"
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def check(v, why):
    if not v:
        raise ValueError(why)

def design(c):
    from phrases34 import make
    from labels34 import labels
    seen=set()
    lookup={}
    for r in make(True):
        if r['style']!=10:
            continue
        # Exact same vocabulary, punctuation, length, signature, body and class supervision in F vs M.
        pre,s=r["task"].split(". For each ")
        cond,expr=s.split(", compute ")
        cases=[pre+": for each "+cond+", compute "+expr,
               pre+": compute "+expr[:-1]+", for each "+cond+"."]
        orig,n=c.pair(r)
        lab=tuple(labels(r['sig']+'\n'+r['body']))
        v=[]
        for text in cases:
            q,k=c.pair(dict(r,task=text))
            check(k==n and len(q)==len(orig) and q[n:]==orig[n:],"unaligned answer")
            check(text not in seen,"duplicate intervention")
            seen.add(text)
            v.append(q)
        check(Counter(v[0])==Counter(v[1]) and v[0]!=v[1],"unmatched tokens")
        key=(n,tuple(orig),lab)
        check(key not in lookup,"duplicate source")
        lookup[key]=v
    check(len(lookup)==4168,"recipe drift")
    return lookup

def transform(src,dst,changes):
    left=set(changes)
    ct=Counter()
    with (dst/"F"/"more.jsonl").open("xb") as f, (dst/"M"/"more.jsonl").open("xb") as m:
        with src.open("rb") as data:
            for line in data:
                group,p,seq,lab=json.loads(line)
                key=(p,tuple(seq),tuple(lab))
                ct[group]+=1
                if group=="phrases" and key in changes:
                    check(key in left,"duplicate row")
                    left.remove(key)
                    for handle,new in zip((f,m),changes[key],strict=True):
                        handle.write((json.dumps([group,p,new,lab],separators=(',',':'))+'\n').encode())
                else:
                    f.write(line)
                    m.write(line)
    check(not left,"missing style-10 rows")
    return ct

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("--check",action="store_true")
    ap.add_argument("--data",type=Path)
    ap.add_argument("--new",type=Path)
    args=ap.parse_args()
    root=args.root.resolve()
    sys.path.insert(0,str(root/"LateBind-Coder-V3"))
    from binding32 import codec
    if not args.check and (not args.data or not args.new):
        ap.error("provide --data and --new")
    source=(root/"research/V3.4/raw/v34-100m/data") if args.check else args.data.resolve()
    check(sha(source/"vocab.json")==VOCAB,"vocabulary")
    controls=design(codec(source))
    print("Design checks passed:",len(controls),"rows, original answer positions and identical F/M token multisets")
    if args.check:
        return
    check(sha(source/"manifest.json")==PACK,"wrong source pack")
    meta=json.loads((source/"manifest.json").read_text())
    check(set(meta["hashes"])=={"parent.jsonl","more.jsonl","vocab.json"},"manifest")
    for name,h in meta['hashes'].items():
        check(sha(source/name)==h,name)
    dst=args.new.resolve()
    dst.mkdir(parents=True,exist_ok=False)
    for name in ("F","M"):
        d=dst/name
        d.mkdir()
        for entry in ("parent.jsonl","vocab.json"):
            (d/entry).symlink_to(source/entry)
    counts=transform(source/"more.jsonl",dst,controls)
    check(counts==Counter({g:meta['stats'][g]['rows'] for g in ("phrases","compose","external34")}),"group counts")
    for name in ("F","M"):
        d=dst/name
        settings=json.loads((source/"manifest.json").read_text())
        settings["hashes"]["more.jsonl"]=sha(d/"more.jsonl")
        settings["experiment"]=dict(kind="paired_order",order=name,replaced=len(controls),
            original_manifest=PACK,script=sha(Path(__file__)),note="Same inputs per row in count, altered surface text only in phrases style 10.")
        out=d/"manifest.json"
        out.write_text(json.dumps(settings,sort_keys=True,indent=2)+"\n")
        print(name,sha(out))
    (dst/"READY").write_text("Source and label checks passed. Use matching evaluation adapters, not gate34.\n")
if __name__=="__main__":
    main()
