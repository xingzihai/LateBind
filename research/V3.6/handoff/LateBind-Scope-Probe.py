"""Read-only audit and prompt controls for LateBind coder-v3.5 (1e10e96).
Use python3 -I -S -B LateBind-Scope-Probe.py --help. No training, no weight loading.
Only --grade/--refs invokes the repo's existing Bubblewrap worker.
"""
import argparse, ast, collections, csv, hashlib, json, re, sys, warnings
from pathlib import Path

PANEL="631e00677034522f8950523e1b9245e6bdbe73a490ce4f26cbcbca63b25304fc"
VOCAB="8add83bc60dd0005ff014d2ca72d0a7d90620f78618efeef18579fdf92a2388e"
KEYS=("id","split","sig","task")
NAMES=("xy","xz","uy","uz","inline")
ARMS=("late","transformer","base","noloss")

def check(ok,reason):
    if not ok:
        raise ValueError(reason)

def hashed(path,digest):
    b=path.read_bytes()
    check(hashlib.sha256(b).hexdigest()==digest,str(path))
    return b

def calls(code):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",SyntaxWarning)
        try:
            tree=ast.parse(code)
            compile(tree,"<syntax>","exec")
        except (ValueError, SyntaxError, RecursionError):
            return False,False,False
    z=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=="zip"]
    sliced=any(len(n.args)==2 and ast.unparse(n.args[0])=="nums" and ast.unparse(n.args[1]).startswith("nums[") for n in z)
    return True,bool(z),sliced

def summarize(ts,records,arms):
    out={}
    for arm in arms:
        counts=collections.defaultdict(collections.Counter)
        groups=collections.defaultdict(list)
        for t,r in zip(ts,records,strict=True):
            check(all(t[k]==r[k] for k in KEYS),"misaligned ID, split, task or signature")
            label=t.get("variant",t["family"])
            a=r[arm]
            valid,has,sliced=calls(a["code"])
            counts[label].update(dict(n=1,correct=int(a["ok"]),eos=int(a["eos"]),valid=int(valid),
                zip_text=int(bool(re.search(r"\bzip\s*\(",a["code"]))),zip_ast=int(has),nums_slice=int(sliced)))
            if t["family"]=="scope":
                groups[(label,t["cluster"],t["order"])].append(a)
        for (label,_,_),pair in groups.items():
            check(len(pair)==2,"bad pair")
            counts[label].update(dict(pairs=1,both=int(all(x["ok"] for x in pair)),
                                 unchanged=int(pair[0]["code"]==pair[1]["code"])))
        out[arm]=dict(counts)
    return out

def variants(ts,c):
    for t in ts:
        if t["family"]!="scope":
            continue
        orig=c.prompt(t)
        for name in NAMES:
            if name!="inline":
                text=re.sub(r"\b[xy]\b",lambda m:dict(zip("xy",name))[m[0]],t["task"])
            else:
                expr=f"x {t['op']} {t['amount']}"
                var="x" if t["rule"].endswith("-before") else f"({expr})"
                test=f"{var} {'>=' if t['ge'] else '>'} {t['bound']}"
                if t["divisor"]:
                    test+=f" and {var} % {t['divisor']} != 0"
                filt=f"Keep x if {test}."
                act=f"For each kept x, compute {expr}."
                output="a list in input order" if t["reduce"]=="list" else "the sum"
                text="Use the original elements x of nums. "+" ".join([filt,act] if t["order"]=="filter" else [act,filt])+f" Return {output} of the results."
            item=dict(t,task=text,id=name+"-"+t["id"],split=name+"-"+t["split"],variant=name)
            ids=c.prompt(item)
            if name!="inline":
                check(len(ids)==len(orig),"length drift")
                allowed={(c.encode(" "+x,[])[0],c.encode(" "+y,[])[0]) for x,y in zip("xy",name)}
                check(all(x==y or (x,y) in allowed for x,y in zip(orig,ids,strict=True)),"unexpected change")
            check(len(ids)+128<=2048,"length")
            yield item

def save(path,items):
    with path.open("x",encoding="utf8") as f:
        for r in items:
            print(json.dumps(r,ensure_ascii=False,separators=(",",":")),file=f)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("repo",type=Path,help="full trusted coder-v3.5 checkout, pinned to 1e10e96")
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--audit",action="store_true",help="recalculate A/F/M counters from saved predictions")
    g.add_argument("--make",type=Path,help="write a NEW prompt-only suite for evaluate34.py")
    g.add_argument("--refs",action="store_true",help="validate original 64 references in isolated grader")
    g.add_argument("--grade",type=Path,help="grade a fresh evaluate34.py JSONL through grade.sandbox")
    p.add_argument("--out",type=Path,help="new directory for graded output")
    p.add_argument("--arms",nargs="+",default=list(ARMS))
    a=p.parse_args()
    check(__debug__,"assertions required")
    repo=a.repo.resolve()
    root=repo/"research/V3.5"
    ts=list(map(json.loads,hashed(root/"LateBind-V35-Overnight/diagnostics/judge.jsonl",PANEL).splitlines()))
    if a.audit:
        manifest={p:h for h,p in (x.split("  ",1) for x in (root/"SHA256SUMS").read_text().splitlines())}
        results={}
        totals={k:collections.defaultdict(collections.Counter) for k in ARMS}
        for group in "AFM":
            for seed in range(2711,2716):
                path=f"received/{group}/panel-scores/seed-{seed}/scored.jsonl"
                raw=list(map(json.loads,hashed(root/path,manifest[path]).splitlines()))
                r=summarize(ts,raw,ARMS)
                for arm in ARMS:
                    for key,val in r[arm].items():
                        totals[arm][key].update(val)
                results[group+str(seed)]=r
        print(json.dumps(dict(total=totals,per_run=results),indent=2))
        return
    sys.path.insert(0,str(repo/"LateBind-Coder-V3"))
    from binding32 import codec
    vocab=root/"received/A/data"
    hashed(vocab/"vocab.json",VOCAB)
    c=codec(vocab)
    controls=list(variants(ts,c))
    check(len(controls)==len({r["id"] for r in controls})==len({r["task"] for r in controls})==320,"bad panel")
    if a.make:
        save(a.make,({k:t[k] for k in KEYS} for t in controls))
        print(a.make,hashlib.sha256(a.make.read_bytes()).hexdigest())
        return
    from grade import sandbox,grade
    from grade32 import references,check_output,describe
    cmd=sandbox()
    references(cmd,[t for t in ts if t["family"]=="scope"])
    if a.refs:
        return
    check(a.out and not a.out.exists() and len(set(a.arms))==len(a.arms),"new --out and unique arms required")
    records=list(map(json.loads,a.grade.read_bytes().splitlines()))
    jobs=[]
    for t,r in zip(controls,records,strict=True):
        check(all(t[k]==r[k] for k in KEYS),"wrong prompt")
        for arm in a.arms:
            check_output(c,r[arm],t["sig"])
            jobs.append((r[arm]["code"],t["tests"]))
    for i,(score,(_,tests)) in enumerate(zip(grade(cmd,jobs),jobs,strict=True)):
        j,k=divmod(i,len(a.arms))
        describe(records[j][a.arms[k]],controls[j]["sig"],len(tests),score)
    summary=summarize(controls,records,a.arms)
    a.out.mkdir(parents=True,exist_ok=False)
    save(a.out/"scored.jsonl",records)
    (a.out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(a.out)
if __name__=="__main__":
    main()
