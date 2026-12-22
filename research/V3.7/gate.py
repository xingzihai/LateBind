from train37 import *
import subprocess as sp
def run(*args):
    sp.run([sys.executable,'-Bu',*map(str,args)],check=True)
run(SRC/'test36.py','cuda')
run(HERE/'acceptance.py')
report={}
for phase in ('P1','O','mix'):
    d=P('gate')/phase
    for name in ('full','pause'):
        path=d/name
        args=(HERE/'train37.py',phase,3794,path,420000)
        if name=='pause' and not (path/'pair.pt').exists():run(*args,23)
        if not (path/'summary.json').exists():run(*args)
    a,b=[torch.load(d/n/'pair.pt',map_location='cpu',weights_only=True) for n in ('full','pause')]
    for key in a:
        if key=='options':assert a[key]==b[key]
        elif key!='elapsed':torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
    for x,y in zip(steps(d/'full'),steps(d/'pause'),strict=True):
        for k in ['batch_id','seen','lr',*ARMS[phase]]:assert x[k]==y[k]
    print(phase,'resume exact')
    report[phase]=read(d/'full/summary.json')
    report[phase]['first_delta']=steps(d/'full')[0]['first_delta']
dump('gate.json',report)
