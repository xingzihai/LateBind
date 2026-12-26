"""CPU scheduling only. Do not alter the registered update or evaluation path."""
from train6 import *
def job(u,arms):
    for arm in arms:
        n=u+'-'+arm
        if (OUT/n/'done.json').exists():continue
        if arm.startswith('R'):assert (CACHE/(u+'-P')/'resume.npz').is_file()
        with (OUT/(n+'.log')).open('a') as log:
            subprocess.run([sys.executable,'-u',str(DIR/'train6.py'),'one',n],check=True,stdout=log,stderr=subprocess.STDOUT)
        print(n,'done',time.time(),flush=True)
if __name__=='__main__':
    assert not (REP/'freeze.json').exists()
    arms=sys.argv[1].split(',')
    assert arms in (['P','R50'],['R50'],['R25','R75'],['R0','R100'])
    if arms==['R25','R75']:assert all((OUT/(unit(*x)+'-R50')/'done.json').exists() for x in grid())
    units=[unit(*f) for f in grid() if str(f[0])+str(f[1]) in sys.argv[3:]]
    print('begin',arms,units,time.time(),flush=True)
    with ThreadPoolExecutor(int(sys.argv[2])) as ex:list(ex.map(lambda u:job(u,arms),units))
    print('end',time.time(),flush=True)
