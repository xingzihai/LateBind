"""Extract TinyPython candidates statically. No execution of the supplied functions.

Run from the repository root. All expected values come from the rules below.
The separate grading step must reject candidates that fail any of their tests.
"""
import ast
from collections import Counter
from functools import lru_cache
from itertools import zip_longest
import json
from math import prod
from pathlib import Path
import re

from binding32 import codec, names
from curate32 import parse
from curate33 import exclusions
from dataset import canonical
from prepare32 import rows, sha
from prepare33 import generated
from prepare_r1 import normalize, structure
from tiny33 import INTEGER, TEXT, STR, NUM

BASE = Path("runs/v33-100m")
TARGET = Path("runs/v34-extra/tiny-candidates.jsonl")
SOURCE_SHA = "7793c3288a95d128614dff8bdfcfecc431ffffe245a7a8f51331ac0bedb46e80"

WORDS = [
    [], [""], ["Ab"], ["a", "a", "B", ""], ["ab", "a", "ba", "ab", "a"],
    ["123", "a2", "B7", "a a", " "], ["z", "aa", "BA", "ab", "aB", "za"],
    [" x", " a", "ab", "ABC", "a "], ["AB", "AB", "A", "ab", "ab", "a"],
    ["9", "2", "12", ""], ["b\tc", "bab", "a", "a0", "Zb", "a1", "abc"],
    ["x", "xy", "xyz", "xy", "zy", "1234"], ["b", "A", "a", "AB", "ba"],
]
MAPS = [
    {}, {"a": 0}, {"ab": 2, "b": -3, "aa": 2}, {"z": -1, "ab": 0, "a": 1},
    {"abc": 4, "b": 2, "cab": 3, "": -1}, {"xy": -3, "y": -2, "x": -4},
    {"b": 5, "A": 3, "ba": 5, "a": 4}, {"bb": 2, "ba": -2, "axb": -1},
    {"a": -2, "b": -2, "c": -5, "d": 3}, {"xy": 5, "xx": 4, "z": 7},
    {"xa": 0, "ax": 0, "xx": 0}, {"b": 0, "za": 5, "az": -5, "bz": 2},
]
PAIRS = [
    ([], []), ([1], []), ([], [2]), ([1], [1]), ([2, -1], [-1, 2]),
    ([1, 3, 3, 0], [1, 3, -2]), ([2, 2, 6, 8, -2], [2, -4, 2, 0, 8]),
    ([-1, -2, -2], [0, -2, 4, 2, 2]), ([8, 3, 1, 4, 0], [2, 2]),
    ([5, 1, 5], [5, 5, 1]), ([1, 2, 3], [4, 5, 6]), ([0, 4], [0, 4, 6]),
]
TEST_STR = ["a", "b", "A", "a", "a", "2", "a", " ", "ab", "1", "b", "xy", "a"]
BOUNDS = [(-1, 2), (-3, -2), (0, 0), (1, 2), (0, 3), (-2, 1),
          (-4, 4), (1, 1), (-5, 0), (1, 4), (-2, 6), (-1, 3), (0, 1)]


def word_cases(op, cond):
    for i, words in enumerate(WORDS):
        n, t = (i % 3) + 1, TEST_STR[i]
        rules = {
            "empty": ((), lambda w: not w), "nonempty": ((), bool),
            "is entirely lowercase": ((), str.islower),
            "is entirely uppercase": ((), str.isupper),
            "contains no whitespace": ((), lambda w: not any(c.isspace() for c in w)),
            "contains at least one digit": ((), lambda w: any(c.isdigit() for c in w)),
            "contains only alphabetic characters": ((), str.isalpha),
            "has length equal to a limit parameter": ((n,), lambda w: len(w) == n),
            "has length greater than a limit parameter": ((n,), lambda w: len(w) > n),
            "starts with a prefix parameter": ((t,), lambda w: w.startswith(t)),
            "ends with a suffix parameter": ((t,), lambda w: w.endswith(t)),
            "contains a substring parameter": ((t,), lambda w: t in w),
            "equals a target string ignoring case": ((t,), lambda w: w.lower() == t.lower()),
        }
        params, match = rules[cond]
        hit = list(filter(match, words))
        result = {
            "check whether all strings match": len(hit) == len(words),
            "count matching strings": len(hit),
            "filter matching strings": hit,
            "find the first matching string": next(iter(hit), None),
            "find the last matching string": next(reversed(hit), None),
            "find the longest matching string": max(hit, key=len, default=None),
            "find the shortest matching string": min(hit, key=len, default=None),
            "build a frequency dictionary": dict(Counter(hit)),
            "remove duplicate strings": list(dict.fromkeys(hit)),
            "group strings by their first character": {
                w[0]: [v for v in hit if v.startswith(w[0])] for w in hit if w
            },
        }
        if op in result:
            yield (words, *params), result[op]


def map_cases(op, cond):
    for i, mapping in enumerate(MAPS):
        p, t = TEST_STR[i], i % 5 - 1
        lo, hi = BOUNDS[i]
        rules = {
            "key starts with a prefix parameter": ((p,), lambda k, v: k.startswith(p)),
            "key ends with a suffix parameter": ((p,), lambda k, v: k.endswith(p)),
            "key contains a substring parameter": ((p,), lambda k, v: p in k),
            "value greater than a threshold parameter": ((t,), lambda k, v: v > t),
            "value less than a threshold parameter": ((t,), lambda k, v: v < t),
            "value inside an inclusive lower and upper bound": ((lo, hi), lambda k, v: lo <= v <= hi),
        }
        if cond in rules:
            params, match = rules[cond]
        else:
            params = ()
            def match(k, v):
                return NUM[cond.removesuffix(" value")](0, v)
        hit = {k: v for k, v in mapping.items() if match(k, v)}
        result = {
            "select matching entries": hit, "check whether any entry matches": bool(hit),
            "count matching entries": len(hit), "sum matching values": sum(hit.values()),
            "find the key with the smallest matching value": min(hit, key=hit.get, default=None),
            "find the key with the largest matching value": max(hit, key=hit.get, default=None),
            "return keys ordered by their values": sorted(hit, key=hit.get),
            "return values ordered by their keys": [hit[k] for k in sorted(hit)],
            "invert the mapping into grouped keys": {
                v: [k for k in hit if hit[k] == v] for v in hit.values()
            },
        }
        if op in result:
            yield (mapping, *params), result[op]


def pair_cases(op, cond):
    for x, y in PAIRS:
        if cond in ("continue until both lists are exhausted", "preserve order of first appearance"):
            if op == "interleave their elements":
                yield (x, y), [v for pair in zip_longest(x, y) for v in pair if v is not None]
            elif op == "combine them without duplicates":
                yield (x, y), list(dict.fromkeys(x + y))
            elif op == "return values appearing in both":
                yield (x, y), [v for v in dict.fromkeys(x) if v in y]
            elif op == "return values unique to either list":
                yield (x, y), [v for v in dict.fromkeys(x + y) if (v in x) != (v in y)]
            continue
        rules = {
            "process only positions available in both lists": lambda a, b: True,
            "keep pairs where both values are even": lambda a, b: a % 2 == b % 2 == 0,
            "keep pairs where the first value is greater": lambda a, b: a > b,
        }
        if cond not in rules:
            return
        pairs = [(a, b) for a, b in zip(x, y) if rules[cond](a, b)]
        result = {
            "compute elementwise products": [a * b for a, b in pairs],
            "compute elementwise sums": [a + b for a, b in pairs],
            "compute pairwise differences": [a - b for a, b in pairs],
            "compare corresponding elements": [a == b for a, b in pairs],
            "return indexes where corresponding elements match": [
                i for i, (a, b) in enumerate(zip(x, y)) if rules[cond](a, b) and a == b],
            "interleave their elements": [v for pair in pairs for v in pair],
        }
        if op in result:
            yield (x, y), result[op]


def bound_cases(op, cond):
    if not cond.endswith("inclusive lower and upper bound"):
        return
    for xs, (lo, hi) in zip(INTEGER, BOUNDS):
        mask = [(lo <= x <= hi) == cond.startswith("inside") for x in xs]
        hit = [x for x, keep in zip(xs, mask) if keep]
        result = {
            "count matching elements": len(hit), "filter matching elements": hit,
            "sum matching elements": sum(hit), "check whether any element matches": bool(hit),
            "check whether every element matches": all(mask),
            "compute the product of matching elements": prod(hit),
            "find the first matching element": next(iter(hit), None),
            "find the last matching element": next(reversed(hit), None),
            "find the index of the first matching element": mask.index(True) if hit else None,
            "compute the minimum matching element": min(hit, default=None),
            "compute the maximum matching element": max(hit, default=None),
            "return both count and sum for matching elements": (len(hit), sum(hit)),
            "partition elements into two groups": (hit, [x for x in xs if x not in hit]),
            "clamp matching elements to a lower and upper bound": [min(hi, max(x, lo)) for x in xs],
        }
        if op in result:
            yield (xs, lo, hi), result[op]


def char_cases(op, cond):
    for i, text in enumerate(TEXT + ["ababC", "aA a", "12012", "abAAba"]):
        t, n = "aA1bZ"[i % 5], i % 5
        rules = {
            "equals a target character": ((t,), lambda ch: ch == t),
            "occurs more than once": ((), lambda ch: text.count(ch) > 1),
            **{key: ((), val) for key, val in STR.items()},
        }
        if cond == "appears before a limit index":
            args, indexes = (n,), list(range(min(len(text), n)))
        elif cond in rules:
            args, match = rules[cond]
            indexes = [j for j, ch in enumerate(text) if match(ch)]
        else:
            return
        hit = "".join(text[j] for j in indexes)
        result = {
            "build a character frequency dictionary": dict(Counter(hit)),
            "count matching characters": len(hit), "filter characters": hit,
            "find the first matching character": next(iter(hit), None),
            "find the last matching character": next(reversed(hit), None),
            "return the indexes of matching characters": indexes,
            "check whether the string matches": bool(hit),
            "remove repeated adjacent characters": "".join(
                c for j, c in enumerate(text) if j not in indexes or not j or text[j-1] != c),
        }
        if op in result:
            yield (text, *args), result[op]


ORACLES = {
    "a list of strings": word_cases, "two lists of integers": pair_cases,
    "a dictionary from strings to integers": map_cases, "a list of integers": bound_cases,
    "a string": char_cases,
}


@lru_cache(None)
def cases(key):
    kind, op, cond = key
    values = list(ORACLES[kind](op, cond))
    if len(values) < 8 or len({repr(y) for _, y in values}) < 2:
        return []
    return values


def prior():
    tasks, bodies, blocked = exclusions()
    for suite in ("h2", "extra33", "new33"):
        for r in rows(BASE / (suite + ".jsonl")):
            tasks.add(normalize(r["task"]))
            blocked.add(structure(r["body"]))
    for r in generated():
        tasks.add(normalize(r["task"]))
    seeds = set()
    for filename in ("approved", "tiny-verified", "parts"):
        for r in rows(BASE / "data" / (filename + ".jsonl")):
            tasks.add(normalize(r["task"]))
            bodies.add(canonical(r["body"]))
            if r["group"] == "tiny":
                seeds.add(r["origin"])
    return tasks, bodies, blocked, seeds


def select():
    source = BASE / "tiny.jsonl"
    assert sha(source) == SOURCE_SHA
    c = codec(BASE / "data")
    tasks, bodies, blocked, seeds = prior()
    used = Counter()
    seen = set()
    with source.open() as inp:
        for i, line in enumerate(inp):
            item = json.loads(line)
            seed = item["seed"]
            key = tuple(seed[k] for k in ("input_kind", "operation", "condition"))
            if seed["seed_id"] in seeds or used[key] >= 10 or not cases(key):
                continue
            task = item["task_description"]
            if normalize(task) in tasks or re.search(r"\b(?:ignore empty|case.insensitive sorting|descending)\b", task, re.I):
                continue
            code = item["code"]
            tests = cases(key)
            try:
                f, = ast.parse(code).body
                if not isinstance(f, ast.FunctionDef) or len(f.args.args) != len(tests[0][0]):
                    continue
                if "__" in code or any(isinstance(n, (ast.Import, ast.ImportFrom, ast.ClassDef,
                    ast.With, ast.While, ast.Try, ast.Global, ast.Nonlocal, ast.AsyncFunctionDef))
                    or isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                    and n.func.id not in {"len", "enumerate", "min", "max", "sorted", "zip", "list",
                        "str", "dict", "next", "sum", "tuple", "set", "bool", "reversed",
                        "range", "any", "all", "abs", "int", "iter", "map", "filter"}
                    for n in ast.walk(f)):
                    continue
                body = "\n".join("    " + l for l in ast.unparse(f.body).splitlines())
                shape = structure(body)
                if shape in seen or shape in blocked or canonical(body) in bodies:
                    continue
                checks = [f"assert {f.name}(" + ", ".join(map(repr, xs)) + ") == " + repr(y)
                          for xs, y in tests]
                row = parse(dict(seq_id=i, instruction=task, code=code, entry_point=f.name,
                                 testcase=checks), c)
                if not row or len(row["tests"]) != len(tests) or normalize(row["task"]) in tasks:
                    continue
                assert row["body"] == body
                if not all(any(isinstance(n, ast.Name) and n.id == a and isinstance(n.ctx, ast.Load)
                               for n in ast.walk(f)) for a in names(row["sig"])):
                    continue
            except (IndexError, ValueError, SyntaxError, AttributeError, TypeError, RecursionError):
                continue
            row.update(group="tiny34", id=f"tiny34-{i}", origin=seed["seed_id"], spec=key)
            seen.add(shape)
            tasks.add(normalize(row["task"]))
            seeds.add(seed["seed_id"])
            used[key] += 1
            yield row


if __name__ == "__main__":
    records = list(select())
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    with TARGET.open("x") as out:
        for row in records:
            print(json.dumps(row), file=out)
    print(len(records), Counter(r["spec"][0] for r in records),
          len({r["spec"] for r in records}), sha(TARGET))
