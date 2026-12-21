#!/usr/bin/env python3
"""V3.4-style outputs only. No fallback if the original offline grader is unavailable.
python panel_score.py CHECKOUT --refs
python panel_score.py CHECKOUT --raw PREDICTIONS.jsonl --out NEW_DIRECTORY --arms late transformer base noloss
"""
import argparse, hashlib, json, sys
from pathlib import Path
from collections import defaultdict

HERE=Path(__file__).resolve().parent
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def inputs():
    path=HERE/"diagnostics"/"judge.jsonl"
    if sha(path)!="631e00677034522f8950523e1b9245e6bdbe73a490ce4f26cbcbca63b25304fc":
        raise ValueError("Changed panel")
    return list(map(json.loads,path.read_text().splitlines()))

def summary(ts,rs,arms):
    by=defaultdict(list)
    for t,r in zip(ts,rs,strict=True):
        for k in ("id","sig","task","split"):
            if t[k]!=r[k]:
                raise ValueError("Unaligned "+k)
        by[t["family"]].append((t,r))
    result={}
    for family,items in by.items():
        rows=result[family]={}
        for arm in arms:
            groups=defaultdict(list)
            for t,r in items:
                for g in ("all",t["split"]):
                    groups[g].append(r[arm])
            item=rows[arm]={}
            for label,part in groups.items():
                item[label]=dict(n=len(part),ok=sum(p["ok"] for p in part),
                    passed=sum(p["passed"] for p in part),cases=sum(p["cases"] for p in part))
            for field in ("rule","cluster"):
                grp=defaultdict(list)
                for t,r in items:
                    grp[t[field]].append(r[arm]["ok"])
                item[field+"_all"]=dict(ok=sum(all(v) for v in grp.values()),n=len(grp))
            pairs=defaultdict(dict)
            for t,r in items:
                pairs[t["rule"],t["mode"]][t["order"]]=r[arm]["ok"]
            item["order_pairs"]={"filter_only":sum(v["filter"] and not v["action"] for v in pairs.values()),
                "action_only":sum(v["action"] and not v["filter"] for v in pairs.values()),
                "both":sum(v["action"] and v["filter"] for v in pairs.values()),"n":len(pairs)}
            if family in ("swap","scope"):
                contrast=defaultdict(list)
                for t,r in items:
                    key=(t["cluster"],t["mode"],t["order"],t["ge"])
                    contrast[key].append(r[arm]["ok"])
                if any(len(part)!=2 for part in contrast.values()):
                    raise ValueError("Expected paired change in semantics")
                item["semantic_pairs"]=dict(both=sum(all(v) for v in contrast.values()),
                    neither=sum(not any(v) for v in contrast.values()),n=len(contrast))
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("repo",type=Path)
    p.add_argument("--raw",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--refs",action="store_true")
    p.add_argument("--arms",nargs="+",default=["late","transformer","base","noloss"])
    a=p.parse_args()
    root=a.repo.resolve()
    if not __debug__:
        p.error("Do not disable assertions")
    if not a.refs and (not a.raw or not a.out or a.out.exists()):
        p.error("Set --raw and a NEW --out")
    if len(a.arms)!=len(set(a.arms)):
        p.error("duplicate arm")
    sys.path.insert(0,str(root/"LateBind-Coder-V3"))
    from grade import sandbox,grade
    from grade32 import describe,check_output,references
    from binding32 import codec
    ts=inputs()
    croot=root/"research/V3.4/raw/v34-100m/data"
    if sha(croot/"vocab.json")!="8add83bc60dd0005ff014d2ca72d0a7d90620f78618efeef18579fdf92a2388e":
        raise ValueError("vocab")
    c=codec(croot)
    cmd=sandbox()
    if a.refs:
        references(cmd,ts)
        return
    rs=list(map(json.loads,a.raw.read_text().splitlines()))
    jobs=[]
    for t,r in zip(ts,rs,strict=True):
        if not all(t[k]==r[k] for k in ("id","task","sig","split")):
            raise ValueError("changed prompt")
        for arm in a.arms:
            check_output(c,r[arm],t["sig"])
            jobs.append((r[arm]["code"],t["tests"]))
    for i,((_,tests),res) in enumerate(zip(jobs,grade(cmd,jobs),strict=True)):
        j,k=divmod(i,len(a.arms))
        describe(rs[j][a.arms[k]],ts[j]["sig"],len(tests),res)
    info=dict(source_sha256=sha(a.raw),arms=a.arms,metrics=summary(ts,rs,a.arms))
    a.out.mkdir(parents=True,exist_ok=False)
    with (a.out/"scored.jsonl").open("x") as f:
        for r in rs:
            print(json.dumps(r),file=f)
    (a.out/"summary.json").write_text(json.dumps(info,indent=2)+"\n")
    print(a.out)
if __name__=="__main__":
    main()
