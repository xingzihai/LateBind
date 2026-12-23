"""V100 preflight, development-only calibration, freeze and run complete paired groups."""
import shutil,subprocess as sp,os,fcntl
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
    graph=os.environ.get('LB38_GRAPH')=='1'
    if graph:
        assert read('graph-test/replay-cuda.json')['identical']
        assert read('product-cuda.json')['double_gradcheck']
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
            if graph:
                parity=read('graph-test/parity-'+k+'.json')
                assert len(parity)==16 and all(p[key]==0 for p in parity for key in ('grad_err','norm_err','loss_err','param_err'))
                if k=='CR':assert len(set(p['g'] for p in parity[4:]))>2
                trial=read('graph-test/graph-calibration-'+k+'.json')
                assert len(trial['seconds'])==100
                evidence[k].update(graph_tps=trial['tps'],graph_peak=trial['peak'])
    info=hardware()
    assert info['free_space']>10*2**30+(len(jobs)+2)*140*2**20
    files={p.name:sha(p) for p in [*V.glob('*.py'),V/'splits38.json']}
    dump('gate38.json',dict(approved=True,graph=graph,protocol=sha(V/'PROTOCOL.md'),files=files,hardware=info,
            jobs=jobs,est_training_seconds=sum(b/evidence[k]['graph_tps' if graph else 'tps'] for k,s,d,b in jobs),evidence=evidence))

def run():
    from eval38 import jobname
    lock=P('run.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    gate=read('gate38.json')
    os.environ['LB38_GRAPH']=str(int(gate.get('graph',False)))
    for job in gate['jobs']:
        out=P('jobs')/jobname(job)
        if (out/'summary.json').exists():continue
        if P('STOP').exists():break
        print(job,hardware(),flush=True)
        child=sp.Popen([sys.executable,'-Bu',str(V/'train38.py'),'cuda',*map(str,job),str(out)])
        with P('monitor.jsonl').open('a') as log:
            while child.poll() is None:
                try:child.wait(timeout=30)
                except sp.TimeoutExpired:
                    try:
                        status=hardware(False)
                        print(json.dumps(dict(utc=time.time(),job=job,**status)),file=log,flush=True)
                        assert status['free_space']>10*2**30
                    except Exception:
                        P('STOP').touch()
                        child.wait()
                        raise
        if child.returncode:raise RuntimeError((job,child.returncode))
        if P('STOP').exists():raise RuntimeError('STOP')
        assert (out/'summary.json').exists()

if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='hardware':print(hardware())
    elif mode=='calibrate':calibrate(sys.argv[2:])
    elif mode=='freeze':freeze(sys.argv[2],int(sys.argv[3]))
    elif mode=='run':run()
    else:raise ValueError(mode)
