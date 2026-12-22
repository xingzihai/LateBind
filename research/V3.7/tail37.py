import math,statistics as st
from common import *
def pct(x,p):return sorted(x)[math.ceil(len(x)*p/100)-1]
def original():
    source=OLD/'perf/2713-Taux.jsonl'
    result=[]
    for r in rows(source):
        if r['kind']!='continuous' or r['batch']!=128:continue
        a=sorted(r['answers'],key=lambda x:x['arrival']+x['ms']/1000)
        assert len(a)==256 and sorted(x['index'] for x in a[-2:])==[112,240]
        assert all(len(x['tokens'])==112 and x['eos'] for x in a[-2:])
        result.append(dict(rep=r['rep'],p99=pct([len(x['tokens']) for x in a],99),
            t254=a[-3]['arrival']+a[-3]['ms']/1000,seconds=r['seconds'],
            last=[x['index'] for x in a[-2:]]))
    assert len(result)==6
    val=1-sum(r['t254'] for r in result)/sum(r['seconds'] for r in result)
    dump('tail.json',dict(hash=sha(source),rounds=result,share=val))
    print(val)
if __name__=='__main__':original()
