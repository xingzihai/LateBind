#!/usr/bin/env python3
"""Generate the fixed V3.5 diagnostic panel from a trusted V3.4 checkout.
No training, model outputs, network access, or execution of generated code.
Usage: python make_panel.py ROOT NEW_DIRECTORY
"""
from pathlib import Path
import ast, argparse, hashlib, itertools, json, random, sys
from collections import Counter

def check(b, why):
    if not b:
        raise ValueError(why)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def examples(a,b,d,op):
    # 24 distinct cases including boundaries and repeated elements.
    cases=[[],[b-1],[b],[b+1],[0],[-1],[b,b],[b-1,b,b+1],[b+2,b+3,b+4],
           list(range(-1,110)),[b,2*b,b+1,b-1,b+9,0,-2],[1,4,7,10,13]]
    rng=random.Random(465563+1000*a+10*b+d+(op=="*" and 80000))
    while len(cases)<24:
        lo,hi=rng.choice([(-11,129),(max(1,b-9),b+14)])
        c=[rng.randint(lo,hi) for _ in range(12)]
        if c not in cases:
            cases.append(c)
    check(len({tuple(v) for v in cases})==24,"duplicate tests")
    return cases

def rule(group,a,b,d,op,ge,reduce,name="nums",scope=False):
    symbol=">=" if ge else ">"
    code=f"x {op} {a}"
    condvar=f"({code})" if scope else "x"
    predicate=f"{condvar} {symbol} {b}"+(f" and {condvar} % {d} != 0" if d else "")
    inside=f"{code} for x in {name} if {predicate}"
    body="    return "+(f"sum({inside})" if reduce=="sum" else f"[{inside}]")
    tests=[]
    cases=examples(a,b,d,op)
    if group.startswith("swap-"):
        lo,hi=sorted((a,b))
        cases=examples(lo,hi,d,op)
        cases[12:15]=[[lo-1],[lo],[lo+1]]
    for xs in cases:
        ys=[]
        for x in xs:
            y=x*a if op=="*" else x+a
            z=y if scope else x
            if (z>b or (ge and z==b)) and not (d and z%d==0):
                ys.append(y)
        tests.append([repr((xs,)),repr(sum(ys) if reduce=="sum" else ys)])
    output="a list in input order" if reduce=="list" else "the sum"
    comp="at least" if ge else "greater than"
    change=f"add {a} to x" if op=="+" else f"multiply x by {a}"
    plain=f"x is {comp} {b}"+(f" and x is not divisible by {d}" if d else "")
    return dict(cluster=group,sig=f"def solve({name}):",body=body,tests=tests,
                amount=a,bound=b,divisor=d,op=op,ge=ge,reduce=reduce,
                detail=(name,output,code,predicate,plain,change))

def render(family,uid,r):
    name,output,code,predicate,plain,change=r.pop("detail")
    for mode,filtering,action in [
        ("words",f"Keep x if {plain}.",f"For each kept x, {change}."),
        ("symbols",f"Keep x if {predicate}.",f"For each kept x, compute {code}.")]:
        for order,sequence in (("filter",(filtering,action)),("action",(action,filtering))):
            text=f"Use the original elements x of {name}. "+" ".join(sequence)+f" Return {output} of the results."
            yield dict(r,family=family,rule=uid,id=f"{uid}-{mode}-{order}",split=f"{family}-{mode}-{order}",
                       mode=mode,order=order,task=text)

def build(repo):
    source=repo/"research/V3.4/raw/v34-100m/novel34.jsonl"
    check(sha(source)=="136136e4dd370b7c9536976899553170918b9636e9452ae57e0b8b68c4584ba7","novel34")
    for r in map(json.loads,source.read_text().splitlines()):
        if r["split"]!="ask34":
            continue
        _,red,operation,a,b,e,d=r["id"].split("-")
        item=rule(r["id"].replace("-ge-","-gt-"),int(a),int(b),int(d),
                  "+" if operation=="plus" else "*",e=="ge",red,r["name"])
        check(item["body"]==r["body"] and r["sig"]==item["sig"],"bridge ref")
        yield from render("bridge",r["id"],item)
    # Each amount/threshold pair can be reversed. Neither bound is divisible by d.
    # Both roles draw from the same small numbers. This is an OOD diagnostic.
    rng=random.Random(80254)
    used=set()
    for j,(d,op,red) in enumerate(itertools.product((2,3),("+","*"),("list","sum"))):
        bank=[(a,b) for a,b in itertools.combinations(range(4,17),2)
              if a%d and b%d and b-a>=3 and (a,b) not in used]
        for i,(a,b) in enumerate(rng.sample(bank,2)):
            used.add((a,b))
            group=f"swap-{2*j+i:02}"
            for reverse,(u,v) in enumerate([(a,b),(b,a)]):
                for ge in (False,True):
                    yield from render("swap",f"{group}-{reverse}-{int(ge)}",rule(group,u,v,d,op,ge,red))
    # Explicitly contrast filtering x vs filtering the transformed value y.
    for i in range(16):
        g=f"scope-{i:02}"
        a=3+i%5
        b=19+4*i
        op="+" if i%2==0 else "*"
        ge=bool((i//2)%2)
        red="sum" if (i//4)%2 else "list"
        d=0 if i<8 else next(k for k in (2,3,5) if a%k)
        for scope in (False,True):
            item=rule(g,a,b,d,op,ge,red,scope=scope)
            name,out,expr,_,_,_=item.pop("detail")
            var="y" if scope else "x"
            pred=f"{var} {'>=' if ge else '>'} {b}"+(f" and {var} % {d} != 0" if d else "")
            uid=f"{g}-{'after' if scope else 'before'}"
            optext=f"Define y = {expr}."
            condtext=f"Keep y if {pred}."
            for order,seq in (("filter",(condtext,optext)),("action",(optext,condtext))):
                task=f"For every x in nums, use these rules. "+" ".join(seq)+f" Return {out} of the kept y values."
                yield dict(item,family="scope",rule=uid,id=f"{uid}-{order}",mode="symbols",order=order,
                           split=f"scope-{'after' if scope else 'before'}-{order}",task=task)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path);p.add_argument("new",type=Path)
    args=p.parse_args()
    sys.path.insert(0,str((args.root/"LateBind-Coder-V3").resolve()))
    from binding32 import codec
    vocab=args.root/"research/V3.4/raw/v34-100m/data"
    check(sha(vocab/"vocab.json")=="8add83bc60dd0005ff014d2ca72d0a7d90620f78618efeef18579fdf92a2388e","vocabulary")
    c=codec(vocab)
    rows=list(build(args.root))
    check(len({r['id'] for r in rows})==len(rows)==448,"size")
    pairs={}
    for r in rows:
        ast.parse(r["sig"]+"\n"+r["body"])
        check(len({x for x,y in r['tests']})==24 and len({y for x,y in r['tests']})>=3,"weak cases")
        seq,n=c.pair(r)
        check(len(seq)-n<=128 and len(seq)<=320 and c.decode(seq[n:-1],r["sig"])==r["body"],"codec")
        key=(r["rule"],r["mode"])
        if key in pairs:
            orig=pairs.pop(key)
            check(Counter(c.prompt(orig))==Counter(c.prompt(r)) and orig["tests"]==r["tests"],"unmatched")
        else:
            pairs[key]=r
    check(not pairs,"missing prompt")
    args.new.mkdir(parents=True,exist_ok=False)
    for name,keys in [("prompts",("id","sig","task","split")),("judge",None)]:
        with (args.new/(name+".jsonl")).open("x",encoding="utf-8",newline="\n") as f:
            for r in rows:
                line={k:r[k] for k in keys} if keys else r
                print(json.dumps(line,separators=(",",":"),ensure_ascii=False),file=f)
    print(Counter(r["family"] for r in rows),len(rows)*24,"cases")
    for f in sorted(args.new.glob("*.jsonl")):
        print(sha(f),f)
if __name__=="__main__":
    main()
