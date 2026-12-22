# 在 research/V3.6 目录运行。仅生成并解析语法树，不运行任何被测程序。
import json, re, sys
from pathlib import Path
sys.path.insert(0, "src/LateBind-Coder-V3")
from labels34 import labels, explain
items = {r["id"]:r["task"] for r in map(json.loads, filter(str.strip,
         Path("scopeprobe.jsonl").read_text().splitlines()))}
same = witness = 0
for i in range(16):
    key = f"xy-scope-{i:02d}-"
    before = items[key+"before-filter"]
    cmp, n, mod, op, k = re.search(
        r"Keep y if x (>=?) (\d+)(?: and x % (\d+) != 0)?\. Define y = x ([+*]) (\d+)\.",
        before).groups()
    pred = f"x {cmp} {n}" + (f" and x % {mod} != 0" if mod else "")
    assert before.replace(pred, pred.replace("x","y")) == items[key+"after-filter"]
    def reference(z):
        ret = "sum(out)" if "the sum" in before else "out"
        return (f"def solve(nums):\n    out = []\n    for x in nums:\n"
                f"        y = x {op} {k}\n        if {pred.replace('x', z)}:\n"
                f"            out.append(y)\n    return {ret}\n")
    def keep(v):
        return (v > int(n) if cmp == ">" else v >= int(n)) and (not mod or v % int(mod) != 0)
    def transform(v):
        return v + int(k) if op == "+" else v * int(k)
    hits = [x for x in range(1,150) if keep(x) != keep(transform(x))]
    same += labels(reference("x")) == labels(reference("y"))
    witness += bool(hits)
    print(i, hits[:1], explain(labels(reference("x"))))
print("Same labels:",same,"Distinct outputs on singleton inputs:",witness)
