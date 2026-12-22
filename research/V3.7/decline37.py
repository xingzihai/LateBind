"""Static free differences and teacher-forced reference/foil token margins."""
import csv,re
from predict import *
def alternatives(r):
    body=r['body']
    n=int(r['id'].split('-')[4])
    yield 'number',re.sub(r'(?<=> )\d+|(?<=>= )\d+',str(n+1),body)
    yield 'boundary',body.replace('>=','>') if '>=' in body else body.replace('>','>=')
    if '%' in body:yield 'mod',re.sub(r' and x % [0-9]+ != 0','',body)

def audit(d,dest):
    c=codec(d/'data')
    tasks=list(rows(d/'novel34.jsonl'))
    with dest.open('w') as f:
        w=None
        for s in range(2711,2716):
            folder=d/f'seed-{s}'
            for at in (40,100):
                pred=list(rows(next((OLD/'scores'/f'A{s}').glob('snapshot-40*-novel34.jsonl')) if at==40 else d/f'scores/seed-{s}-novel34.jsonl'))
                m=load(folder,'late','cpu',next(folder.glob(f'snapshot-{at}*.pt')))
                for i in range(0,128,16):
                    part=tasks[i:i+16]
                    ids=[c.pair(t) for t in part]
                    x=pad_sequence([torch.tensor(v) for v,_ in ids],batch_first=True)
                    logits=m(x)
                    for j,(r,(seq,p)) in enumerate(zip(part,ids)):
                        assert pred[i+j]['task']==r['task']
                        raw=pred[i+j]['late']
                        z=raw['tokens']+([4] if raw['eos'] else [])
                        free=next((l for l,(u,v) in enumerate(zip(seq[p:],z)) if u!=v),-1)
                        for kind,foil in alternatives(r):
                            b=c.encode(foil,names(r['sig']))+[4]
                            k=next(l for l,(u,v) in enumerate(zip(seq[p:],b)) if u!=v)
                            y=logits[j,p+k-1]
                            a,alt=seq[p+k],b[k]
                            row=dict(seed=s,at=at,id=r['id'],split=r['split'],kind=kind,pos=k,ref=a,foil=alt,
                                     margin=float(y[a]-y[alt]),top=int(y.argmax()),ok=int(raw['ok']),
                                     free=free,free_at_foil=int(free==k and z[k]==alt))
                            if w is None:w=csv.DictWriter(f,fieldnames=list(row),lineterminator="\n");w.writeheader()
                            w.writerow(row)
                print(s,at,flush=True)
if __name__=='__main__':
    torch.set_num_threads(2)
    with torch.inference_mode():audit(P(sys.argv[1]),P('decline.csv'))
