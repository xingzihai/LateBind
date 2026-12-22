"""Optional small-disk producer. The operator moves verified ZIPs to authorized storage."""
from archive5 import *
def pending():
    for n in NAMES:
        if (OUT/n/'done.json').exists():yield n
    for n in NAMES[6:]:
        if (CACHE/n/'w384.npz').exists() and len(readj(OUT/n/'curve.json'))>=384:yield 'Stages-'+n
    if (REP/'confirm-main.csv').exists():
        for n in NAMES:yield 'Eval-'+n
        yield 'Diagnostic'
def watch():
    while True:
        done=[p for p in BASE.glob('*.ok')]
        if len(done)>=51:return
        if len(list(BASE.glob('LB5-*.zip')))<=2 and shutil.disk_usage(BASE).free>190*2**20:
            item=next((x for x in pending() if not (BASE/(x+'.ok')).exists()),None)
            if item:
                pack(item)
                continue
        time.sleep(10)
if __name__=='__main__':watch()
