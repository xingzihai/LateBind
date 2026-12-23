"""Exploratory CPU repeat after other local research jobs exit. No endpoint selection."""
from bench38 import *
from probe38 import load
import csv
def main():
    req=suite('novel34')
    c=codec('data')
    prompts=[s[:18]+s[-8:] for s in map(c.prompt,req)]
    data=[]
    for k in ['CR','C2','C0','CJ','T','L','G']:
        m=load(P('micro')/k,'cpu')
        g=gain(k,1.) if k.startswith('C') else 0.
        for b in [1,32]:
            for _ in range(2):fixed(m,prompts[:b],g)
            result=[fixed(m,prompts[:b],g) for _ in range(6)]
            entry=dict(arm=k,batch=b,threads=torch.get_num_threads(),state=result[0]['state_bytes'],
                tps=median(r['tps'] for r in result),prefill_ms=median(r['prefill_ms'] for r in result),
                **dict(zip(('p50_ms','p95_ms','p99_ms','max_ms'),quantiles([t for r in result for t in r['step_ms']]))))
            data.append(entry)
            print(entry,flush=True)
            dump(f'repeat/{k}-{b}.json',result)
    with open('repeat.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(data)
if __name__=='__main__':main()
