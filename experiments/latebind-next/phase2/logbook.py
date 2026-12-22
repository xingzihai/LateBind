"""Merge raw local measurements. No user prompts or corpus lines in Git."""
from shortcuts import OUT,REPORT,write
from panel import BASE
import json,csv
from pathlib import Path

def combine_filter():
    out={}
    for m,s,o,r in BASE:
        name=f'{m}-{s}'
        rec=json.loads((OUT/(name+'.filter')).read_text())
        out[name]=dict(backbone=rec['backbone'],weights=rec['weights'])
    write(REPORT/'filters.json',out)
    with (REPORT/'binding-ablation.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('model split policy pool questions em both switched swapped all_four'.split())
        for name in out:
            rec=json.loads((OUT/(name+'.filter')).read_text())
            for s,heads in rec['results'].items():
                for h,cells in heads.items():
                    for p,v in cells.items():
                        w.writerow([name,s,h,p,v['questions'],v['em'],v['same_story_both'],
                            v['changed_query_changed_output'],v['swapped_both'],v['all_four']])

def combine_mix():
    rows={}
    for path in sorted(OUT.glob('mix-*-*[0-9].json')):
        z=json.loads(path.read_text())
        if 'meta' not in z: continue
        name=path.stem
        z['training_positions_s']=z['positions']/z['seconds']
        hist=json.loads(path.with_suffix('.history').read_text())
        assert len(hist)==512 and z['examples']==32730
        assert all(v['step']==i for i,v in enumerate(hist,1))
        rows[name]=z
        with (REPORT/(name+'.csv')).open('w',newline='') as f:
            w=csv.writer(f,lineterminator='\n')
            keys=['step','loss','gradient','positions','labels','examples','seconds','lr','peak_kib']
            w.writerow(keys)
            for h in hist: w.writerow([round(h[k],8) for k in keys])
    assert len(rows)==15 and len({z['meta']['order'] for z in rows.values()})==1
    write(REPORT/'mix-training.json',rows)

if __name__=='__main__':
    import sys
    for a in sys.argv[1:]: dict(filters=combine_filter,mix=combine_mix)[a]()
