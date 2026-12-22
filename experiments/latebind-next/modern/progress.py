"""Export only measurements. No model state, texts or generated answers."""
import json, csv
from common import RUN, REPORT, write
from net import CFG

def collect():
    table={}
    rows=[]
    for job in sorted(RUN.glob('*/history.json')):
        info=json.loads(job.read_text())
        name=job.parent.name
        n=len(info)
        seconds=sum(x['train_seconds'] for x in info)
        vals=[x for x in info if 'validation' in x]
        best=min(vals,key=lambda x:x['validation']['loss']) if vals else None
        table[name]={'steps':n,'train_seconds':round(seconds,2),
            'inputs':n*CFG['batch_tokens'],'labels':sum(x['labels'] for x in info),
            'tokens_per_s':round(n*CFG['batch_tokens']/seconds,2),
            'peak_kib':max(x['peak_kib'] for x in info),
            'recent_loss':round(sum(x['loss'] for x in info[-4:])/min(n,4),6),
            'best_step':best['step'] if best else None,
            'best_loss':best['validation']['loss'] if best else None}
        for x in info:
            rows.append([name,*[x[k] for k in ['step','loss','top1','labels','lr','grad_norm','train_seconds','peak_kib']],
                         x.get('validation',{}).get('loss',''),x.get('validation',{}).get('top1','')])
    return table,rows

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--save',action='store_true')
    if p.parse_args().save:
        table,rows=collect()
        write(REPORT/'pilot.json',table)
        # One CSV per mode to simplify inspection and incremental archival.
        for model in CFG['models']:
            with (REPORT/(model+'.csv')).open('w') as f:
                w=csv.writer(f,lineterminator='\n')
                w.writerow('job step loss top1 labels lr grad_norm train_seconds peak_kib val_loss val_top1'.split())
                w.writerows(r for r in rows if r[0].startswith(model+'-'))
    print(json.dumps(collect()[0]))
