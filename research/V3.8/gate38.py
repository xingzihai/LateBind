"""V100 preflight, development-only calibration, freeze and run complete paired groups."""
import shutil,subprocess as sp
from run38 import *
from train38 import stream

def hardware(idle=True):
    fields='name,memory.total,memory.free,temperature.gpu,ecc.errors.uncorrected.volatile.total'
    out=sp.check_output(['nvidia-smi','--query-gpu='+fields,'--format=csv,noheader,nounits'],text=True).strip()
    name,total,free,temp,ecc=map(str.strip,out.split(','))
    assert 'V100' in name and 'SXM2' in name and int(total)>15000 and int(temp)<80
    assert ecc in ('0','[N/A]','N/A')
    if idle:
        assert not sp.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
    return dict(gpu=name,total=int(total),free=int(free),temperature=int(temp),ecc=ecc,
                free_space=shutil.disk_usage('.').free)

def calibrate(arms):
    initial=hardware()
    assert initial['free_space']>12*2**30
    torch.backends.cuda.matmul.allow_tf32=False
    get=stream(3800,'D1')
    seen=new=0
    batches=[]
    for i in range(110):
        src,x,y,_,_=get(i,seen,new)
        batches.append((x,y,seen))
        seen+=int(x.count_nonzero())
        if src=='scope':new+=int(x.count_nonzero())
    for k in arms:
        path=P('calibration-'+k+'.json')
        assert not path.exists()
        m=make(k,3800,'cuda')
        opt=optimizer(m)
        torch.cuda.reset_peak_memory_stats()
        log=[]
        for i,(x,y,before) in enumerate(batches):
            if i%25==0:hardware(False)
            if P('STOP').exists():raise RuntimeError('STOP')
            t=time.monotonic()
            g=gain(k,before/seen) if k.startswith('C') else 0.
            n=int(x.count_nonzero())
            ce,gn=update(m,opt,x.cuda(),y.cuda(),schedule(.00065,before+n,seen),g)
            log.append(dict(step=i+1,n=n,ce=ce,norm=gn,g=g,seconds=time.monotonic()-t))
            if i==0:
                assert all(p.grad is not None and p.grad.norm()>0 for p in m.parameters())
                if k.startswith('C'):assert min(m.ctrl.weight.grad.norm(dim=1).tolist())>0
        speed=sum(r['n'] for r in log[10:])/sum(r['seconds'] for r in log[10:])
        dump(path,dict(initial=initial,log=log,tps=speed,peak=torch.cuda.max_memory_allocated()))
        print(k,speed,flush=True)
        del m,opt
        torch.cuda.empty_cache()

def freeze(group,budget):
    assert not P('gate38.json').exists() and not P('seal38.json').exists()
    assert group in ('A','AB','ABC','AJ','AJC')
    assert budget in (2000000,8000000)
    assert 'V100' in read('validation-cuda.json')['gpu']
    assert read('replay-cuda.json')['identical']
    assert read('controls-cuda.json')['T']['params']==7137920
    assert read('verified38.json')==read(V/'verified38.json')
    jobs=[];evidence={}
    for d,arms in [('D1',['CR','C2','C0','T','L']),('D1',['CJ','G'] if 'B' in group else ['CJ'] if 'J' in group else []),
                   ('D0',['T','L'] if 'C' in group else [])]:
        jobs.extend([k,s,d,budget] for s in [3811,3812,3813] for k in arms)
        for k in arms:
            perf=read('calibration-'+k+'.json')
            summary=read(P('gpu-pilot')/k/'summary.json')
            assert summary['device']=='cuda' and summary['stats'][-1]['eos']==64
            grades=list(rows(P('gpu-pilot/scored')/f"{k}-gen-{summary['steps']}.jsonl"))
            assert len(grades)==64 and all(r['ok'] for r in grades)
            assert len(perf['log'])==110
            evidence[k]=dict(tps=perf['tps'],peak=perf['peak'],pilot=summary['sha256'])
    info=hardware()
    assert info['free_space']>10*2**30+(len(jobs)+2)*140*2**20
    files={p.name:sha(p) for p in [*V.glob('*.py'),V/'splits38.json']}
    dump('gate38.json',dict(approved=True,protocol=sha(V/'PROTOCOL.md'),files=files,hardware=info,
            jobs=jobs,est_training_seconds=sum(b/evidence[k]['tps'] for k,s,d,b in jobs),evidence=evidence))

def run():
    from eval38 import jobname
    for job in read('gate38.json')['jobs']:
        out=P('jobs')/jobname(job)
        if (out/'summary.json').exists():continue
        if P('STOP').exists():break
        print(job,hardware(),flush=True)
        sp.run([sys.executable,'-Bu',str(V/'train38.py'),'cuda',*map(str,job),str(out)],check=True)

if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='hardware':print(hardware())
    elif mode=='calibrate':calibrate(sys.argv[2:])
    elif mode=='freeze':freeze(sys.argv[2],int(sys.argv[3]))
    elif mode=='run':run()
    else:raise ValueError(mode)
