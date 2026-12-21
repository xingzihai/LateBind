"""Analytic dense forward MAC only. No hardware estimate."""
from pathlib import Path
import csv
d,f,v=320,1344,2444
out=[]
for t in (64,128,320,1024,2048):
    for name in ('V2/V30/V31/V32','V33','V34','Transformer'):
        late=name!='Transformer'
        k=17 if name=='V34' else 9
        row=dict(ff_and_vocab=t*(10*d*f+d*v),block_projections=(17 if late else 20)*t*d*d,
            bind=((2*t+9)*d*d+2*t*k*d) if late else 0,attention=(4 if late else 10)*t*t*d,
            recurrence=3*t*t*d if late else 0,plan=((t+24)*d*d+16*t*d+16*112*d) if name=='V34' else
            ((t+16)*d*d+16*t*d if name=='V33' else 0))
        out.append(dict(model=name,positions=t,unit='MAC',**row,total=sum(row.values())))
with open(Path(__file__).resolve().parents[1]/'metrics/theory.csv','w') as stream:
    writer=csv.DictWriter(stream,fieldnames=out[0],lineterminator='\n')
    writer.writeheader()
    writer.writerows(out)
