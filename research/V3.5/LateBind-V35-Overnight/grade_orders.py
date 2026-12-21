#!/usr/bin/env python3
"""Score frozen V3.4 suites for four-arm A/F/M endpoints, never arbitrary code on the host.
python3 -I -S -B grade_orders.py CHECKOUT ROOT F FROZEN_MANIFEST_DIGEST 2711 novel34 dev32
The runner verifies actual training files and all checkpoints separately with verify34.py.
A grading-only copy needs the manifest, vocabulary, settings, validation result, prompts
and raw output files. No training rows or weights are required on that machine.
"""
import argparse, hashlib, json, re, sys
from pathlib import Path

ARMS=["late","transformer","base","noloss"]
ORIGIN="b01ea16eb5d0ee602dba6d4d894cbc95acfdc61de8413f630dc37463e9a4ddc8"
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def check(test,msg):
    if not test:
        raise ValueError(msg)
def load(path):
    return json.loads(path.read_text())
def verify(repo,root,group,expected,seed):
    orig=repo/"research/V3.4/raw/v34-100m/data/manifest.json"
    pack=root/"data/manifest.json"
    check(digest(orig)==ORIGIN and digest(pack)==expected,"unexpected manifest digest")
    cfg=load(root/f"seed-{seed}/settings.json")
    check(cfg["pack"]==expected and cfg["seed"]==seed and cfg["arms"]==ARMS,"training label mismatch")
    check(cfg["tokens"]==100000000 and cfg["params"]==7137920 and cfg["pilot"],"training protocol")
    report=load(root/f"seed-{seed}-verified.json")
    check(report["seen"]>=cfg["tokens"] and report["answers"]>0,"incomplete run")
    old,meta=load(orig),load(pack)
    check(digest(root/"data/vocab.json")==old["hashes"]["vocab.json"],"vocabulary mismatch")
    if group=="A":
        check(expected==ORIGIN,"original expected")
    else:
        patch=meta.pop("experiment")
        check(patch["original_manifest"]==ORIGIN and patch["kind"]=="paired_order"
              and patch["order"]==group and patch["replaced"]==4168
              and patch["script"]==digest(Path(__file__).with_name("order_pack.py")),"recipe")
        h=meta["hashes"]["more.jsonl"]
        check(re.fullmatch("[0-9a-f]{64}",h) and h!=old["hashes"]["more.jsonl"],"changed file")
        meta["hashes"]["more.jsonl"]=old["hashes"]["more.jsonl"]
        check(meta==old,"unexpected manifest differences")
    return dict(group=group,seed=seed,arms=ARMS,pack=expected,source=ORIGIN,
                verified=digest(root/f"seed-{seed}-verified.json"),settings=digest(root/f"seed-{seed}/settings.json"))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("repo",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("group",choices=["A","F","M"])
    p.add_argument("expected",help="SHA-256 frozen before training")
    p.add_argument("seed",type=int)
    p.add_argument("suites",nargs="+",choices=["dev32","novel34","new33","extra33","reg32","legacy32"])
    a=p.parse_args()
    if not __debug__:
        p.error("require assertions")
    repo,d=a.repo.resolve(),a.root.resolve()
    meta=verify(repo,d,a.group,a.expected,a.seed)
    sys.path.insert(0,str(repo/"LateBind-Coder-V3"))
    import grade34 as g
    check(g.P["train_manifest"]==ORIGIN,"changed protocol")
    tag=f"seed-{a.seed}"
    out=d/"scores"
    out.mkdir(exist_ok=True)
    c=g.codec(d/"data")
    cmd=g.sandbox()
    for name in a.suites:
        base=tag+"-"+name
        if any((out/(base+suffix)).exists() for suffix in (".json",".jsonl",".provenance.json")):
            raise FileExistsError(base)
        tasks=g.suite(d,name)
        g.references(cmd,tasks)
        g.score(cmd,d,name,tag,tasks,c,out)
        with (out/(base+".provenance.json")).open("x") as f:
            json.dump(dict(meta,adapter=digest(Path(__file__)),graded=digest(out/(base+".jsonl"))),f,indent=2)
if __name__=="__main__":
    main()
