"""Aggregate counts rather than just averages. One CSV per family."""
import csv,json,sys
from shortcuts import OUT,REPORT
from panel import BASE,VAR,OTHER,job
from common import write
RULES=['q','length','position','length_position','last','related','match','grammar']
def export(group,names):
    rows=[]
    for name in names:
        data=json.loads((OUT/(name+'.scores')).read_text())
        for result in data['stats']:
            rows.append(dict(model=name,**result))
    keys=['model','split','variant']+sorted(set.union(*(set(x) for x in rows))-{'model','split','variant'})
    with (REPORT/(group+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,keys,lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
if __name__=='__main__':
    for g in sys.argv[1:]:
        if g=='rules': export(g,RULES); continue
        names=[job(*s) for s in dict(base=BASE,offset=VAR,other=OTHER)[g]]
        export(g,names)
        meta={}
        for name in names:
            file=OUT/(name+'.train')
            if file.exists(): meta[name]=json.loads(file.read_text())
        write(REPORT/(g+'-training.json'),meta)
        with (REPORT/(g+'-trace.csv')).open('w',newline='') as f:
            w=csv.writer(f,lineterminator='\n')
            w.writerow(['model','step','loss','grad_norm','inputs','seconds'])
            for name in meta:
                for x in json.loads((OUT/(name+'.history')).read_text()):
                    w.writerow([name,x['step'],round(x['loss'],7),round(x['norm'],6),x['inputs'],round(x['seconds'],4)])
