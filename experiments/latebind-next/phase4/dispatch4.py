"""Continue from core training. No confirmation calls. Each worker owns one candidate."""
from analyze4 import *
from private4 import pack as archive
from concurrent.futures import as_completed
import threading
lock=threading.Lock()
slots=threading.Semaphore(6)
def train_one(n):
    with slots:
        run(n)
        with lock:archive(n)
def evaluate_one(n):
    batch('dev',[n],1)
def complete(n):
    folder=OUT/n/'dev'
    if not (folder/'index.json').exists():return False
    return set(json.loads((folder/'index.json').read_text()))==set(panels(n))
def wait_existing(n):
    while not complete(n):time.sleep(8)
    print('accounted',n,flush=True)
def continuation(external):
    assert all((OUT/n/'done.json').exists() for n in CORE)
    assert set(external)<=set(CORE)
    for n in CORE:
        if not (OUT/('LB4-'+n+'.zip')).exists():archive(n)
    if not (REP/'core-fit.csv').exists():train_summary(CORE,'core')
    with ThreadPoolExecutor(max_workers=8) as pool:
        primary=[pool.submit(wait_existing,n) for n in external]
        primary.extend(pool.submit(evaluate_one,n) for n in CORE if n not in external and not complete(n))
        small=[pool.submit(train_one,n) for n in underfit(CORE)]
        extra=[pool.submit(train_one,n) for n in OTHER]
        for f in as_completed(primary):f.result()
        choose()
        matched('dev',CORE,'read')
        branch0=json.loads((REP/'route.json').read_text())
        cv=COVER if branch0['coverage'] else []
        cover=[pool.submit(train_one,n) for n in cv]
        probes=[pool.submit(subprocess.run,[sys.executable,str(DIR/'probe4.py'),'dev',n],check=True) for n in CORE[:6] if not (OUT/n/'dev/probe.json').exists()]
        for f in as_completed(extra):f.result()
        train_summary(OTHER,'other')
        tiny=underfit(OTHER)
        print('underfit extra',tiny,flush=True)
        for f in as_completed(cover):f.result()
        if cv: train_summary(cv,'cover')
        cvdev=[pool.submit(evaluate_one,n) for n in cv]
        otherdev=[pool.submit(evaluate_one,n) for n in OTHER]
        small.extend(pool.submit(train_one,n) for n in tiny+underfit(cv))
        for f in as_completed(cvdev):f.result()
        branch()
        for f in as_completed(small+otherdev+probes):f.result()
        train_summary(underfit(CORE)+tiny+underfit(cv),'tiny')
    print('finished',flush=True)
if __name__=='__main__':continuation(sys.argv[1:])
