"""Rebuild the 32 missing G1 endpoints from the exact shared P. No new contrasts."""
from wave6 import job
from mix6 import *
def remaining():
    return sum(not (OUT/(unit(*x)+'-R75')/'done.json').exists() for x in grid())
def replay(i):
    # While the final R25/R75 pairs finish, consume only workers they have released.
    while remaining()>5-i:time.sleep(10)
    for x in grid()[:16][i::6]:
        u=unit(*x)
        job(u,['R0','R100'])
        assert len(audit([u]))==3
if __name__=='__main__':
    verify_lock()
    assert not (REP/'freeze.json').exists() and remaining()<=8
    assert sum(r['end']==128 for r in audit([unit(*x) for x in grid()[:16]]))==16
    with ThreadPoolExecutor(6) as ex:list(ex.map(replay,range(6)))
    check=audit([unit(*x) for x in grid()])
    assert len(check)==96
    table('restored-all.csv',check)
    print('checked',len(check),flush=True)
