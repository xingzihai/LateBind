"""Reduce optimizer histories without external text or initialization tensors."""
from fit3 import *
import csv

def render(label,names):
    rows={}
    for name in names:
        d=OUT/name
        info=json.loads((d/'done.json').read_text())
        curve=json.loads((d/'curve.json').read_text())
        assert info['inputs']==409600 and info['labels']==16384 and len(curve)==128
        assert [h['step'] for h in curve]==list(range(1,129))
        info['positions_s']=info['inputs']/info['seconds']
        rows[name]=(info,curve)
    fields=['step','loss','lr','gn','positions','labels','seconds','peak_kib']
    with (REP/(label+'-trace.csv')).open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['name']+fields)
        for name,(info,hist) in rows.items():
            for h in hist:w.writerow([name]+[format(h[k],'.8g') for k in fields])
    with (REP/(label+'-fit.csv')).open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        keys=['own','n_own','probe','n_probe','four','inputs','labels','seconds','positions_s','peak_kib','trained_rows','sha256','full']
        meta=['parameters','initial','batch','input_hash']
        w.writerow(['name']+keys+meta)
        for name,(info,hist) in rows.items():
            w.writerow([name]+[info[k] for k in keys]+[info['meta'][k] for k in meta])
    for name,(info,hist) in rows.items():
        if '-A-' in name:
            other=rows[name.replace('-A-','-B-')][0]
            for k in ['initial','batch','parameters']:assert info['meta'][k]==other['meta'][k]

if __name__=='__main__':render(sys.argv[1],sys.argv[2:])
