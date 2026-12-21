"""Supplementary timing with unequal-length prompts. Regrade every timed completion."""
from pathlib import Path
from statistics import median
import json,math,sys
from binding32 import codec
from grade34 import rows,suite,digest,grade,check_output,references,describe,sandbox,KINDS


def measure(d):
    ts=suite(d,'novel34')
    original=rows(d/'long-novel34.jsonl')
    c=codec(d/'data')
    cmd=sandbox()
    references(cmd,ts)
    src=d/'speed32/mixed.json'
    records=json.loads(src.read_text())
    assert len(records)==12
    for rec in records:
        k=rec['name']
        assert rec['prompt_ids']==[t['id'] for t in ts] and rec['n']==128
        pairs=[]
        matches=0
        for ans,r,t in zip(rec['answers'],original,ts,strict=True):
            check_output(c,ans,t['sig'])
            pairs.append((ans['code'],t['tests']))
            matches+=int(r[k]['tokens']==ans['tokens'] and r[k]['eos']==ans['eos'])
        for out,result,t in zip(rec['answers'],grade(cmd,pairs),ts,strict=True):
            describe(out,t['sig'],len(t['tests']),result)
        rec.update(ok=sum(r['ok'] for r in rec['answers']),matched=matches)
    lengths=list(map(lambda t:len(c.prompt(t)),ts))
    summary=dict(lengths=[min(lengths),max(lengths),len(set(lengths))],sha256=digest(src))
    for k in KINDS:
        trials=[r for r in records if r['name']==k]
        assert [r['rep'] for r in trials]==list(range(6))
        lat=sorted(t for r in trials for t in r['latencies'])
        summary[k]=dict(ok=[r['ok'] for r in trials],matched=sum(r['matched'] for r in trials),
                    eos=sum(r['eos'] for r in trials),p95=lat[math.ceil(.95*len(lat))-1],
                    p50=median(lat),ttft=median(r['ttft_ms'] for r in trials),
                    avg_tokens=sum(r['tokens'] for r in trials)/len(lat),
                    request_s=median(r['request_s'] for r in trials),
                    correct_per_s=median(r['ok']/r['seconds'] for r in trials))
    with (d/'scores/mixed.json').open('x') as f:
        json.dump(records,f)
    with (d/'scores/mixed-summary.json').open('x') as f:
        json.dump(summary,f,indent=2)
    print(summary)


if __name__=='__main__':
    measure(Path(sys.argv[1]))
